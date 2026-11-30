import math
import torch
import torch.nn as nn

import triton
import triton.language as tl


@triton.jit
def _rotary_kernel(
    out_cos_ptr,
    out_sin_ptr,
    timestamps_ptr,
    inv_freq_ptr,
    B: tl.constexpr,
    SEQ: tl.constexpr,
    D: tl.constexpr,  # original dim (size of position_angles last dim)
    seq_len,
    max_seq_len,
    stride_ts_b,
    stride_ts_s,
    stride_out_b,
    stride_out_s,
    stride_out_k,
    TWO_PI,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_k = tl.program_id(2)

    # K dimension spans 0 .. 2*D-1
    k_start = pid_k * BLOCK_K
    k_idx = k_start + tl.arange(0, BLOCK_K)
    k_mask = k_idx < (2 * D)
    tl.max_contiguous(k_idx, BLOCK_K)

    # Determine half and compute index into inv_freq (length D//2), accounting for repeat_interleave(2)
    is_time = k_idx >= D
    k_rel = tl.where(is_time, k_idx - D, k_idx)
    j = k_rel // 2

    # Load inv_freq[j]
    inv_j = tl.load(inv_freq_ptr + j, mask=k_mask, other=0.0)

    # Prepare scalars for current (b, s)
    max_seq_len_f = tl.cast(max_seq_len, tl.float32)
    two_pi_f = tl.cast(TWO_PI, tl.float32)
    inv_max = 1.0 / max_seq_len_f
    pos_scale = two_pi_f * inv_max
    # batch_positions[b] = b / max_seq_len
    batch_pos = tl.cast(pid_b, tl.float32) * inv_max
    # positions_norm[s] = s / max_seq_len * (2*pi)
    pos_norm = tl.cast(pid_s, tl.float32) * pos_scale

    # Load timestamp and compute angle = (-timestamps[b, s] * 2*pi)
    ts_ptr = timestamps_ptr + pid_b * stride_ts_b + pid_s * stride_ts_s
    ts = tl.load(ts_ptr, eviction_policy='evict_last')
    ts_f = tl.cast(ts, tl.float32)
    angle = -ts_f * two_pi_f

    # Precompute scalar factors to reduce vector multiplies
    angle_batch = angle * batch_pos
    angle_time = angle * pos_norm

    # Select appropriate scalar per k and multiply once with inv_j
    scalar = tl.where(is_time, angle_time, angle_batch)
    freq = inv_j * scalar

    # Compute cos and sin
    cosv = tl.cos(freq)
    sinv = tl.sin(freq)

    # Store to outputs
    base_out = pid_b * stride_out_b + pid_s * stride_out_s
    out_cos_ptrs = out_cos_ptr + base_out + k_idx * stride_out_k
    out_sin_ptrs = out_sin_ptr + base_out + k_idx * stride_out_k
    tl.store(out_cos_ptrs, cosv, mask=k_mask)
    tl.store(out_sin_ptrs, sinv, mask=k_mask)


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
        # Triton-accelerated path on GPU
        B, SEQ = timestamps.shape
        D = self.position_angles.shape[-1]  # original dim after repeat_interleave(2)
        K_total = 2 * D

        # Output tensors, dtype matches inv_freq (same as reference)
        out_cos = torch.empty((B, seq_len, K_total), device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        out_sin = torch.empty_like(out_cos)

        # Ensure timestamps are on the same device as buffers, matching .to(freqs) behavior
        ts_dev = timestamps.to(self.inv_freq.device)

        # Strides (in elements)
        stride_ts_b, stride_ts_s = ts_dev.stride(0), ts_dev.stride(1)
        stride_out_b, stride_out_s, stride_out_k = out_cos.stride(0), out_cos.stride(1), out_cos.stride(2)

        # Launch kernel: grid covers (B, seq_len, K tiles)
        BLOCK_K = 128
        grid = (B, seq_len, triton.cdiv(K_total, BLOCK_K))
        TWO_PI = 2.0 * math.pi

        _rotary_kernel[grid](
            out_cos,
            out_sin,
            ts_dev,
            self.inv_freq,
            B,
            SEQ,
            D,
            seq_len,
            self.max_seq_len,
            stride_ts_b,
            stride_ts_s,
            stride_out_b,
            stride_out_s,
            stride_out_k,
            TWO_PI,
            BLOCK_K=BLOCK_K,
            num_warps=4,
            num_stages=2,
        )

        return out_cos, out_sin


class ModelNew(Model):
    pass


def get_inputs():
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
