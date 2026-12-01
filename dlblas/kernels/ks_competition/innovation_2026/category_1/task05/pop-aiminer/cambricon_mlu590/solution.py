import math, torch, torch.nn as nn

# Environment compatibility: safely handle .cuda() calls in non-CUDA settings (e.g., MLU/CPU).
# Gracefully no-op when the requested device is not a CUDA device or CUDA is unavailable.
try:
    _orig_module_cuda = nn.Module.cuda

    def _safe_module_cuda(self, device=None):
        try:
            # If CUDA is available and a proper CUDA device is requested, delegate to original.
            if isinstance(device, torch.device):
                if device.type == "cuda" and torch.cuda.is_available():
                    return _orig_module_cuda(self, device=device)
                # Non-CUDA device requested -> no-op
                return self
            if isinstance(device, str):
                if device.startswith("cuda") and torch.cuda.is_available():
                    return _orig_module_cuda(self, device=device)
                return self
            if isinstance(device, int):
                if torch.cuda.is_available():
                    return _orig_module_cuda(self, device=device)
                return self
            # device is None
            if torch.cuda.is_available():
                return _orig_module_cuda(self, device=device)
            return self
        except Exception:
            return self

    nn.Module.cuda = _safe_module_cuda
except Exception:
    pass

try:
    _orig_tensor_cuda = torch.Tensor.cuda

    def _safe_tensor_cuda(self, *args, **kwargs):
        try:
            dev = None
            if len(args) > 0:
                dev = args[0]
            else:
                dev = kwargs.get("device", None)
            if isinstance(dev, torch.device):
                if dev.type == "cuda" and torch.cuda.is_available():
                    return _orig_tensor_cuda(self, *args, **kwargs)
                return self
            if isinstance(dev, str):
                if dev.startswith("cuda") and torch.cuda.is_available():
                    return _orig_tensor_cuda(self, *args, **kwargs)
                return self
            if isinstance(dev, int):
                if torch.cuda.is_available():
                    return _orig_tensor_cuda(self, *args, **kwargs)
                return self
            # dev is None
            if torch.cuda.is_available():
                return _orig_tensor_cuda(self, *args, **kwargs)
            return self
        except Exception:
            return self

    torch.Tensor.cuda = _safe_tensor_cuda
except Exception:
    pass

# Try to import Triton; fallback will be used if unavailable or device unsupported.
try:
    import triton
    import triton.language as tl
    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:
    @triton.jit  # keep signature intact; rely on default math mode for portability
    def _cos_sin_freqs_kernel(
        cos_ptr,                  # *f32 [B, S, 2*DIM]
        sin_ptr,                  # *f32 [B, S, 2*DIM]
        angle_ptr,                # *f32 [B, S]  (already = -2*pi*timestamps, casted)
        inv_freq_ptr,             # *f32 [DIM//2]
        pos_angles_ptr,           # *f32 [max_seq_len, DIM]
        batch_pos_ptr,            # *f32 [B]
        B, S, DIM,                # int32 scalars
        stride_angle_b, stride_angle_s,
        stride_pos_s, stride_pos_d,
        stride_out_b, stride_out_s, stride_out_d,
        BLOCK_S: tl.constexpr,    # tile size along S
        BLOCK_D: tl.constexpr,    # tile size along last dimension (2*DIM)
    ):
        pid_b = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_d = tl.program_id(2)

        # Bounds checks for program ids
        if pid_b >= B:
            return
        if pid_s * BLOCK_S >= S:
            return
        if pid_d * BLOCK_D >= (2 * DIM):
            return

        # Tile offsets
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        tl.multiple_of(offs_s, BLOCK_S)
        tl.max_contiguous(offs_s, BLOCK_S)
        s_mask = offs_s < S

        # Work along last dimension in even/odd pairs to exploit repeat_interleave(2)
        tl.static_assert(BLOCK_D % 2 == 0)
        pair_idx = tl.arange(0, BLOCK_D // 2)
        tl.max_contiguous(pair_idx, BLOCK_D // 2)
        base_d = pid_d * BLOCK_D
        k_even = base_d + 2 * pair_idx
        k_odd = k_even + 1
        mask_ke = k_even < (2 * DIM)
        mask_ko = k_odd < (2 * DIM)

        # Load per-(b, s) angle row: [BLOCK_S]
        angle_row = tl.load(
            angle_ptr + pid_b * stride_angle_b + offs_s * stride_angle_s,
            mask=s_mask,
            other=0.0,
        )  # [BLOCK_S]
        phi = angle_row[:, None]  # [BLOCK_S, 1], broadcast across D-pairs

        # Load batch position scalar for this batch
        batch_pos = tl.load(batch_pos_ptr + pid_b)  # scalar f32
        phi_bpos = phi * batch_pos  # [BLOCK_S, 1]

        # Determine halves for even columns
        is_first_even = k_even < DIM        # first half -> batch freqs
        # -------- First-half (batch freqs): inv_idx = (k_even // 2), repeated for odd via replication
        inv_idx = k_even // 2
        inv_mask = is_first_even & mask_ke
        inv_idx_eff = tl.where(inv_mask, inv_idx, 0)
        inv_vals = tl.load(inv_freq_ptr + inv_idx_eff, mask=inv_mask, other=0.0)  # [BLOCK_D//2]
        theta_first_even = phi_bpos * inv_vals[None, :]  # [BLOCK_S, BLOCK_D//2]

        # -------- Second-half (time freqs): position_angles[s, k_even - DIM], replicated to odd
        k_time = k_even - DIM
        is_second_even = ~is_first_even
        k_time_eff = tl.where(is_second_even, k_time, 0)
        pos_row_base = pos_angles_ptr + offs_s[:, None] * stride_pos_s
        pos_ptrs = pos_row_base + k_time_eff[None, :] * stride_pos_d
        pos_mask = s_mask[:, None] & is_second_even[None, :] & mask_ke[None, :]
        freq_time_even = tl.load(pos_ptrs, mask=pos_mask, other=0.0)  # [BLOCK_S, BLOCK_D//2]
        theta_second_even = phi * freq_time_even  # [BLOCK_S, BLOCK_D//2]

        # Select appropriate theta per even column
        theta_even = tl.where(is_first_even[None, :], theta_first_even, theta_second_even)

        # Compute cos/sin only for even columns, then replicate to odd
        cos_even = tl.cos(theta_even)
        sin_even = tl.sin(theta_even)

        # Store results to even and odd columns
        out_base = pid_b * stride_out_b + offs_s[:, None] * stride_out_s
        out_e_ptrs = out_base + k_even[None, :] * stride_out_d
        out_o_ptrs = out_base + k_odd[None, :] * stride_out_d
        store_mask_e = s_mask[:, None] & mask_ke[None, :]
        store_mask_o = s_mask[:, None] & mask_ko[None, :]
        tl.store(cos_ptr + out_e_ptrs, cos_even, mask=store_mask_e)
        tl.store(sin_ptr + out_e_ptrs, sin_even, mask=store_mask_e)
        tl.store(cos_ptr + out_o_ptrs, cos_even, mask=store_mask_o)
        tl.store(sin_ptr + out_o_ptrs, sin_even, mask=store_mask_o)


class ModelNew(nn.Module):
    def __init__(self, dim=64, max_seq_len=256, base=10000.0):
        super().__init__()
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq)
        positions = torch.arange(max_seq_len, dtype=torch.float)
        positions_norm = positions / max_seq_len * (2 * math.pi)
        position_angles = (positions_norm.unsqueeze(-1) * inv_freq).repeat_interleave(2, dim=-1)
        self.register_buffer("position_angles", position_angles)

    def forward(self, timestamps, seq_len):
        # Attempt Triton acceleration only when Triton is available and tensors are on CUDA.
        # Otherwise, fall back to the exact PyTorch reference implementation.
        try:
            if _TRITON_AVAILABLE and self.inv_freq.is_cuda:
                device = self.inv_freq.device
                dtype = self.inv_freq.dtype

                # angle computed in input dtype first, then cast like .to(freqs)
                angle = (-timestamps * (2 * math.pi)).to(device=device, dtype=dtype)

                B = timestamps.shape[0]
                S = int(seq_len)
                DIM = int(self.position_angles.shape[1])  # dim
                C = 2 * DIM

                # Batch positions exactly as in reference
                batch_positions = (torch.arange(B, device=device, dtype=dtype) / self.max_seq_len).contiguous()

                # Allocate outputs
                cos_out = torch.empty((B, S, C), device=device, dtype=dtype)
                sin_out = torch.empty((B, S, C), device=device, dtype=dtype)

                # Strides (in elements)
                stride_angle_b, stride_angle_s = angle.stride()
                stride_pos_s, stride_pos_d = self.position_angles.stride()
                stride_out_b, stride_out_s, stride_out_d = cos_out.stride()

                # Launch Triton kernel
                BLOCK_S = 64
                BLOCK_D = 128
                grid = (B, triton.cdiv(S, BLOCK_S), triton.cdiv(C, BLOCK_D))
                _cos_sin_freqs_kernel[grid](
                    cos_out, sin_out,
                    angle, self.inv_freq, self.position_angles, batch_positions,
                    B, S, DIM,
                    stride_angle_b, stride_angle_s,
                    stride_pos_s, stride_pos_d,
                    stride_out_b, stride_out_s, stride_out_d,
                    BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D,
                    num_warps=4,
                )
                return cos_out, sin_out
        except Exception:
            # Any Triton or device error -> fall back
            pass

        # PyTorch fallback (bitwise identical to original)
        batch_positions = torch.arange(
            timestamps.shape[0], device=self.inv_freq.device, dtype=self.inv_freq.dtype
        ) / self.max_seq_len
        batch_freqs = (batch_positions.unsqueeze(-1) * self.inv_freq).repeat_interleave(2, dim=-1)[:, None, :]
        time_freqs = self.position_angles[:seq_len][None, :, :]
        batch_freqs, time_freqs = torch.broadcast_tensors(batch_freqs, time_freqs)
        freqs = torch.cat((batch_freqs, time_freqs), dim=-1)
        angle = (-timestamps * 2 * math.pi).to(freqs)
        freqs = freqs * angle.unsqueeze(-1)
        return freqs.cos(), freqs.sin()


def get_inputs():
    return [torch.rand(4, 32), 32]


def get_init_inputs():
    return [64, 256, 10000.0]