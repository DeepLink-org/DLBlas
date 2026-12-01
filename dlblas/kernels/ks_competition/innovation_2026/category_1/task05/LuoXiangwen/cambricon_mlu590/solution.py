import math
import torch
import torch.nn as nn

import triton
import triton.language as tl


@triton.jit
def _fused_posenc_cos_sin_kernel(
    out_cos_ptr, out_sin_ptr,
    timestamps_ptr,
    inv_freq_ptr,  # shape: [dim//2]
    pos_angles_ptr,  # shape: [max_seq_len, dim]
    B: tl.constexpr,  # batch size
    S: tl.constexpr,  # seq_len to compute
    DIM: tl.constexpr,  # dim
    DIM_HALF: tl.constexpr,  # dim//2
    STRIDE_TS_B, STRIDE_TS_S,
    STRIDE_POS_S, STRIDE_POS_K,
    STRIDE_OUT_B, STRIDE_OUT_S, STRIDE_OUT_K,
    inv_max_seq_len,  # 1.0 / max_seq_len
    angle_scale,  # -2*pi
    BLOCK_K: tl.constexpr,
):
    # program id maps to (b, s) pair
    pid = tl.program_id(axis=0)
    b = pid // S
    s = pid % S

    # Load timestamp and compute angle = (-timestamps[b,s] * 2*pi)
    ts = tl.load(timestamps_ptr + b * STRIDE_TS_B + s * STRIDE_TS_S)
    angle = ts * angle_scale

    # Indices along last dim [0 .. 2*DIM)
    off_k = tl.arange(0, BLOCK_K)
    tl.multiple_of(off_k, 16)
    TOT_K = 2 * DIM
    k_mask = off_k < TOT_K

    # Determine whether this k belongs to batch_freqs or time_freqs half
    is_batch = off_k < DIM

    # Batch half: value = (b / max_seq_len) * inv_freq[off_k // 2]
    inv_idx = off_k // 2
    inv_mask = k_mask & is_batch & (inv_idx < DIM_HALF)
    inv_vals = tl.load(inv_freq_ptr + inv_idx, mask=inv_mask, other=0.0)
    batch_factor = b * inv_max_seq_len
    batch_vals = inv_vals * batch_factor

    # Time half: value = position_angles[s, off_k - DIM]
    time_col = off_k - DIM
    time_mask = k_mask & (~is_batch) & (time_col >= 0) & (time_col < DIM)
    pos_row_ptr = pos_angles_ptr + s * STRIDE_POS_S
    pos_vals = tl.load(pos_row_ptr + time_col * STRIDE_POS_K, mask=time_mask, other=0.0)

    # Select between batch/time halves
    base_vals = tl.where(is_batch, batch_vals, pos_vals)

    # Final freqs for this (b, s, k)
    freqs = base_vals * angle

    # Compute cos and sin
    cos_vals = tl.cos(freqs)
    sin_vals = tl.sin(freqs)

    # Store to output [B, S, 2*DIM]
    out_base = b * STRIDE_OUT_B + s * STRIDE_OUT_S + off_k * STRIDE_OUT_K
    tl.store(out_cos_ptr + out_base, cos_vals, mask=k_mask)
    tl.store(out_sin_ptr + out_base, sin_vals, mask=k_mask)


class Model(nn.Module):
    def __init__(self, dim: int = 64, max_seq_len: int = 256, base: float = 10000.0):
        super().__init__()
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq)
        positions = torch.arange(max_seq_len, dtype=torch.float)
        positions_norm = positions / max_seq_len * (2 * math.pi)
        position_angles = positions_norm.unsqueeze(-1) * inv_freq
        position_angles = position_angles.repeat_interleave(2, dim=-1)
        self.register_buffer("position_angles", position_angles)

    def forward(self, timestamps: torch.Tensor, seq_len: int):
        # Ensure device/dtype semantics match reference implementation:
        # All computations happen on the buffer device/dtype (same as original .to(freqs)).
        device = self.inv_freq.device
        dtype = self.inv_freq.dtype

        B = timestamps.shape[0]
        S = seq_len
        DIM = self.position_angles.shape[1]
        assert S <= self.max_seq_len, "seq_len must be <= max_seq_len"

        # Move/cast timestamps to target device/dtype (same behavior as '.to(freqs)').
        ts = timestamps.to(device=device, dtype=dtype)

        # Allocate outputs [B, S, 2*DIM]
        K = 2 * DIM
        out_cos = torch.empty((B, S, K), device=device, dtype=dtype)
        out_sin = torch.empty((B, S, K), device=device, dtype=dtype)

        # Strides (in elements)
        ts_stride_b, ts_stride_s = ts.stride()
        pos_stride_s, pos_stride_k = self.position_angles.stride()
        out_stride_b, out_stride_s, out_stride_k = out_cos.stride()

        # Use exact BLOCK_K to avoid masked overhead
        BLOCK_K = K

        # Launch one program per (b, s)
        grid = (B * S,)

        # Heuristic tuning for better occupancy on small K
        warp_count = 2 if K <= 128 else 4

        _fused_posenc_cos_sin_kernel[grid](
            out_cos, out_sin,
            ts,
            self.inv_freq,
            self.position_angles,
            B, S, DIM, self.inv_freq.numel(),
            ts_stride_b, ts_stride_s,
            pos_stride_s, pos_stride_k,
            out_stride_b, out_stride_s, out_stride_k,
            1.0 / float(self.max_seq_len),
            -2.0 * math.pi,
            BLOCK_K=BLOCK_K,
            num_warps=warp_count,
            num_stages=2,
        )

        return out_cos, out_sin


class ModelNew(Model):
    pass


def get_inputs():
    B, SEQ = 4, 32
    timestamps = torch.rand(B, SEQ)
    return [timestamps, SEQ]


def get_init_inputs():
    return [64, 256, 10000.0]


if __name__ == "__main__":
    model = Model(*get_init_inputs())
    inputs = get_inputs()
    if torch.cuda.is_available():
        model = model.cuda()
        inputs[0] = inputs[0].cuda()
    model.eval()
    with torch.no_grad():
        cos, sin = model(*inputs)
    print(cos.shape, sin.shape)
