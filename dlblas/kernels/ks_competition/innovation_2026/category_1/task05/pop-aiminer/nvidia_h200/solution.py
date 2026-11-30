import math, torch, torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _cos_sin_freqs_kernel(
    timestamps_ptr,          # *f32 [B, S]
    inv_freq_ptr,            # *f32 [D/2] where D is position_angles.shape[1]
    cos_out_ptr,             # *f32 [B, S, 2*D]
    sin_out_ptr,             # *f32 [B, S, 2*D]
    B,                       # batch size
    S,                       # seq_len (<= max_seq_len)
    D,                       # repeated dimension (position_angles.shape[1])
    K,                       # 2*D
    inv_max_seq_len,         # 1.0 / max_seq_len (f32 scalar)
    stride_ts_b, stride_ts_s,
    stride_out_b, stride_out_s, stride_out_k,
    BLOCK_M: tl.constexpr,   # tile size along (B*S)
    BLOCK_N: tl.constexpr    # tile size along K
):
    # Ensure K-tiling respects the repeat_interleave(2) structure
    tl.static_assert(BLOCK_N % 2 == 0)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Offsets along flattened M=B*S and K=2*D
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.max_contiguous(offs_m, BLOCK_M)
    tl.max_contiguous(offs_n, BLOCK_N)
    tl.multiple_of(offs_n, 2)

    M = B * S
    mask_m = offs_m < M
    mask_n = offs_n < K
    full_mask = mask_m[:, None] & mask_n[None, :]

    # Map flattened row index to (b, s)
    b_idx = offs_m // S
    s_idx = offs_m - b_idx * S

    # Load timestamps and compute gamma = -timestamps * 2*pi
    ts_ptrs = timestamps_ptr + b_idx * stride_ts_b + s_idx * stride_ts_s
    ts = tl.load(ts_ptrs, mask=mask_m, other=0.0)
    two_pi = 6.2831854820251465  # float32-friendly 2*pi
    gamma = -ts * two_pi  # [BM]

    # Precompute per-row factors
    inv_ms = inv_max_seq_len
    inv_ms_2pi = inv_ms * two_pi
    bpos = b_idx.to(tl.float32) * inv_ms               # [BM]
    pos_norm = s_idx.to(tl.float32) * inv_ms_2pi       # [BM]

    # Scale by gamma once
    gb = gamma * bpos          # [BM]
    gt = gamma * pos_norm      # [BM]

    # Determine half membership and compute inv_freq index without branches
    k_is_time = offs_n >= D                                         # [BN]
    halfD = D >> 1                                                  # D/2
    pair_idx = (offs_n >> 1) - k_is_time.to(offs_n.dtype) * halfD   # [BN] in [0, D/2)
    inv_vals = tl.load(inv_freq_ptr + pair_idx, mask=mask_n, other=0.0)  # [BN]

    # Select row scale via arithmetic to avoid per-element branching
    k_time_f = k_is_time.to(tl.float32)                             # [BN]
    row_scale = gb[:, None] * (1.0 - k_time_f[None, :]) + gt[:, None] * k_time_f[None, :]  # [BM, BN]

    # Phase
    phi = row_scale * inv_vals[None, :]  # [BM, BN]

    # Compute cos and sin
    ycos = tl.cos(phi)
    ysin = tl.sin(phi)

    # Store
    row_off = b_idx * stride_out_b + s_idx * stride_out_s
    col_off = offs_n * stride_out_k
    cos_ptrs = cos_out_ptr + row_off[:, None] + col_off[None, :]
    sin_ptrs = sin_out_ptr + row_off[:, None] + col_off[None, :]
    tl.store(cos_ptrs, ycos, mask=full_mask)
    tl.store(sin_ptrs, ysin, mask=full_mask)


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
        # Fallback to the original PyTorch path when CUDA is not available or timestamps not on CUDA
        if not torch.cuda.is_available() or not timestamps.is_cuda:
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

        # Triton-accelerated path
        B = timestamps.shape[0]
        S = seq_len
        D = self.position_angles.shape[1]  # repeated-interleave dimension
        K = 2 * D

        # Ensure inputs are contiguous for coalesced access
        ts = timestamps.contiguous()

        # Prepare device tensors
        device = ts.device
        dtype = self.inv_freq.dtype  # match original dtype
        inv_freq_dev = self.inv_freq.to(device=device)

        # Allocate outputs on CUDA
        cos_out_cuda = torch.empty((B, S, K), dtype=dtype, device=device)
        sin_out_cuda = torch.empty((B, S, K), dtype=dtype, device=device)

        # Launch kernel
        M = B * S
        # Use smaller tiles to increase parallelism for small problem sizes and improve SM occupancy
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_N))
        _cos_sin_freqs_kernel[grid](
            ts, inv_freq_dev,
            cos_out_cuda, sin_out_cuda,
            B, S, D, K,
            1.0 / float(self.max_seq_len),  # pass scalar, not tensor
            ts.stride(0), ts.stride(1),
            cos_out_cuda.stride(0), cos_out_cuda.stride(1), cos_out_cuda.stride(2),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=2
        )

        # Move outputs to the device where the reference implementation produces them (freqs' device)
        out_dev = self.inv_freq.device
        if out_dev != device:
            cos_out = cos_out_cuda.to(out_dev)
            sin_out = sin_out_cuda.to(out_dev)
        else:
            cos_out = cos_out_cuda
            sin_out = sin_out_cuda

        return cos_out, sin_out


def get_inputs():
    return [torch.rand(4, 32, device="cuda"), 32]
def get_init_inputs(): return [64, 256, 10000.0]