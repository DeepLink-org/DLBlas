import math
import torch
import torch.nn as nn

import triton
import triton.language as tl


@triton.jit
def _rotary_kernel(
    timestamps_ptr,             # *f32 [B, T_full] (we only use first T rows)
    inv_freq_ptr,               # *f32 [H] where H = D0 // 2
    out_cos_ptr,                # *f32 [B, T, 2*D0]
    out_sin_ptr,                # *f32 [B, T, 2*D0]
    B,                          # int: batch size
    T,                          # int: seq_len actually used
    D0,                         # int: length after repeat_interleave(2), i.e., 2*H
    MAX_SEQ_LEN,                # int: self.max_seq_len
    stride_ts_b, stride_ts_t,   # strides for timestamps
    stride_oc_b, stride_oc_t, stride_oc_d,  # strides for out_cos
    stride_os_b, stride_os_t, stride_os_d,  # strides for out_sin
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_d = tl.program_id(2)

    # Offsets
    t_offsets = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    d_offsets = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    # Masks
    mask_t = t_offsets < T
    total_D = 2 * D0
    mask_d = d_offsets < total_D

    # Load timestamps for this batch along T dimension
    ts_ptrs = timestamps_ptr + pid_b * stride_ts_b + t_offsets * stride_ts_t
    ts = tl.load(ts_ptrs, mask=mask_t, other=0.0).to(tl.float32)

    # angle = (-timestamps * 2 * pi)
    const_twopi = 2.0 * math.pi
    angles = -const_twopi * ts  # [BLOCK_T]

    # positions_norm[t] = (t / max_seq_len) * (2*pi) => t * (2*pi / max_seq_len)
    t_f = t_offsets.to(tl.float32)
    max_seq_f = tl.full([1], MAX_SEQ_LEN, dtype=tl.float32)
    inv_max_seq = 1.0 / max_seq_f
    pos_norm = t_f * (inv_max_seq * const_twopi)  # [BLOCK_T]

    # Prepare indices/masks for inv_freq gather
    is_first_half = d_offsets < D0
    mask1 = mask_d & is_first_half
    mask2 = mask_d & (~is_first_half)
    inv_idx_first = (d_offsets // 2)
    inv_idx_second = ((d_offsets - D0) // 2)

    # Load inv_freq for both halves (masked)
    inv_first = tl.load(inv_freq_ptr + inv_idx_first, mask=mask1, other=0.0)
    inv_second = tl.load(inv_freq_ptr + inv_idx_second, mask=mask2, other=0.0)

    # batch_positions[b] = b / max_seq_len
    b_scalar_i32 = tl.full([1], pid_b, dtype=tl.int32)
    b_ratio = b_scalar_i32.to(tl.float32) * inv_max_seq  # [1]

    # Build a single base tile to avoid computing two separate phase tiles:
    # base[t, d] = b_ratio * inv_first[d] (for d < D0) + pos_norm[t] * inv_second[d] (for d >= D0)
    base_batch_vec = inv_first * b_ratio  # [BLOCK_D], valid on first-half lanes
    base_time_vec = inv_second            # [BLOCK_D], valid on second-half lanes

    # Combine per (t, d)
    base_tile = base_batch_vec[None, :] + (pos_norm[:, None] * base_time_vec[None, :])  # [BLOCK_T, BLOCK_D]

    # Final phase
    phi = angles[:, None] * base_tile  # [BLOCK_T, BLOCK_D]

    # Compute cos and sin
    cos_tile = tl.cos(phi)
    sin_tile = tl.sin(phi)

    # Store to outputs
    outc_ptrs = (
        out_cos_ptr
        + pid_b * stride_oc_b
        + t_offsets[:, None] * stride_oc_t
        + d_offsets[None, :] * stride_oc_d
    )
    outs_ptrs = (
        out_sin_ptr
        + pid_b * stride_os_b
        + t_offsets[:, None] * stride_os_t
        + d_offsets[None, :] * stride_os_d
    )

    mask_td = mask_t[:, None] & mask_d[None, :]
    tl.store(outc_ptrs, cos_tile, mask=mask_td)
    tl.store(outs_ptrs, sin_tile, mask=mask_td)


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
        # Triton path
        B = timestamps.shape[0]
        T = int(seq_len)
        D0 = int(self.position_angles.shape[-1])
        out_dtype = self.inv_freq.dtype
        out_device = self.inv_freq.device
        total_D = 2 * D0

        ts_dev = timestamps.to(device=out_device, dtype=out_dtype)

        cos_out = torch.empty((B, T, total_D), device=out_device, dtype=out_dtype)
        sin_out = torch.empty((B, T, total_D), device=out_device, dtype=out_dtype)

        ts_b, ts_t = ts_dev.stride(0), ts_dev.stride(1)
        oc_b, oc_t, oc_d = cos_out.stride(0), cos_out.stride(1), cos_out.stride(2)
        os_b, os_t, os_d = sin_out.stride(0), sin_out.stride(1), sin_out.stride(2)

        BLOCK_T = 128
        BLOCK_D = 128
        grid = (B, triton.cdiv(T, BLOCK_T), triton.cdiv(total_D, BLOCK_D))

        _rotary_kernel[grid](
            ts_dev,
            self.inv_freq,
            cos_out,
            sin_out,
            B,
            T,
            D0,
            self.max_seq_len,
            ts_b,
            ts_t,
            oc_b,
            oc_t,
            oc_d,
            os_b,
            os_t,
            os_d,
            BLOCK_T=BLOCK_T,
            BLOCK_D=BLOCK_D,
            num_warps=8,
            num_stages=2,
        )
        return cos_out, sin_out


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
