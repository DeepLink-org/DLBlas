import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_rotary_kernel(
    timestamps_ptr,           # *f32 [B, S]
    pos_angles_ptr,           # *f32 [max_seq_len, D]
    inv_freq_ptr,             # *f32 [D//2]
    cos_out_ptr,              # *f32 [B, S, 2*D]
    sin_out_ptr,              # *f32 [B, S, 2*D]
    B,                        # int
    S,                        # int (seq_len)
    D,                        # int (pos_angles dim)
    ts_stride_b, ts_stride_s, # strides for timestamps
    pa_stride_s, pa_stride_d, # strides for position_angles
    out_stride_b, out_stride_s, out_stride_k,  # strides for outputs
    max_seq_len,              # int
    NEG_TWO_PI: tl.constexpr, # scalar constant
    BLOCK_K: tl.constexpr,    # tile size over last dimension (2*D)
):
    pid = tl.program_id(axis=0)
    b = pid // S
    s = pid % S

    # Load timestamp and compute angle = (-timestamps * 2*pi)
    ts_ptr = timestamps_ptr + b * ts_stride_b + s * ts_stride_s
    ts = tl.load(ts_ptr, eviction_policy='evict_last')
    angle = ts * NEG_TWO_PI  # ts assumed f32; NEG_TWO_PI is constexpr float

    # Precompute batch position value (b / max_seq_len) in fp32
    bpos = b.to(tl.float32) * (1.0 / max_seq_len)

    # Base pointers
    pa_row_ptr = pos_angles_ptr + s * pa_stride_s
    cos_base_ptr = cos_out_ptr + b * out_stride_b + s * out_stride_s
    sin_base_ptr = sin_out_ptr + b * out_stride_b + s * out_stride_s

    K_TOTAL = 2 * D
    offs = tl.arange(0, BLOCK_K)
    tl.multiple_of(offs, BLOCK_K)

    # Loop over K dimension in tiles
    for k_start in range(0, K_TOTAL, BLOCK_K):
        k_idx = k_start + offs
        k_mask = k_idx < K_TOTAL

        # Determine which half (batch or time) and local index
        is_batch = k_idx < D
        j = tl.where(is_batch, k_idx, k_idx - D)  # index within [0, D)

        # For batch half: value = (b/max_seq_len) * inv_freq[j//2]
        inv_idx = j // 2
        inv_val = tl.load(inv_freq_ptr + inv_idx, mask=k_mask & is_batch, other=0.0)
        batch_val = bpos * inv_val

        # For time half: value = position_angles[s, j]
        tval = tl.load(pa_row_ptr + j * pa_stride_d, mask=k_mask & ~is_batch, other=0.0)

        # Select appropriate val depending on part
        val = tl.where(is_batch, batch_val, tval)

        # Multiply by angle and compute cos/sin
        theta = angle * val
        c = tl.cos(theta)
        si = tl.sin(theta)

        # Store results
        tl.store(cos_base_ptr + k_idx * out_stride_k, c, mask=k_mask)
        tl.store(sin_base_ptr + k_idx * out_stride_k, si, mask=k_mask)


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
        # Triton-optimized path
        B = timestamps.shape[0]
        S = seq_len
        D = self.position_angles.shape[1]  # this equals original 'dim'
        K_TOTAL = 2 * D

        # Allocate outputs
        out_dtype = self.inv_freq.dtype
        device = timestamps.device
        cos_out = torch.empty((B, S, K_TOTAL), dtype=out_dtype, device=device)
        sin_out = torch.empty((B, S, K_TOTAL), dtype=out_dtype, device=device)

        # Strides in elements
        ts_stride_b, ts_stride_s = timestamps.stride()
        pa_stride_s, pa_stride_d = self.position_angles.stride()
        out_stride_b, out_stride_s, out_stride_k = cos_out.stride()

        num_programs = B * S
        BLOCK_K = 128  # full coverage for common dims; masked for tail
        fused_rotary_kernel[(num_programs,)](
            timestamps, self.position_angles, self.inv_freq,
            cos_out, sin_out,
            B, S, D,
            ts_stride_b, ts_stride_s,
            pa_stride_s, pa_stride_d,
            out_stride_b, out_stride_s, out_stride_k,
            self.max_seq_len,
            -2.0 * math.pi,
            BLOCK_K=BLOCK_K,
            num_warps=4,     # increase parallelism for better throughput
            num_stages=2
        )
        return cos_out, sin_out


class ModelNew(Model):
    pass


def get_inputs():
    # timestamps: [batch_size, seq_len] — normalized song timestamps per time step
    B, SEQ = 4, 32
    timestamps = torch.rand(B, SEQ, device="cuda")
    return [timestamps, SEQ]


def get_init_inputs():
    return [64, 256, 10000.0]


if __name__ == "__main__":
    model = Model(*get_init_inputs()).cuda().eval()
    with torch.no_grad():
        cos, sin = model(*get_inputs())
    print(cos.shape, sin.shape)
