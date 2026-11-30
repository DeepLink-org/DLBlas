import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def rotary_embed_kernel(
    timestamps_ptr,
    inv_freq_repeat_ptr,
    positions_norm_ptr,
    batch_scales_ptr,
    cos_ptr,
    sin_ptr,
    D,
    S,
    TWO_PI,
    B,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_B: tl.constexpr,
    EXACT: tl.constexpr,
):
    pid_bg = tl.program_id(0)
    pid_s = tl.program_id(1)
    s_start = pid_s * BLOCK_S

    offs_s = s_start + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)

    if EXACT:
        inv_rep = tl.load(inv_freq_repeat_ptr + offs_d)
        pos_norm_s = tl.load(positions_norm_ptr + offs_s)
    else:
        mask_s = offs_s < S
        mask_d = offs_d < D
        inv_rep = tl.load(inv_freq_repeat_ptr + offs_d, mask=mask_d, other=0.0)
        pos_norm_s = tl.load(positions_norm_ptr + offs_s, mask=mask_s, other=0.0)

    for b_off in tl.range(0, NUM_B):
        b = pid_bg * NUM_B + b_off
        if EXACT:
            ts = tl.load(timestamps_ptr + b * S + offs_s).to(tl.float32)
            b_scale = tl.load(batch_scales_ptr + b)
        else:
            ts = tl.load(
                timestamps_ptr + b * S + offs_s,
                mask=(offs_s < S) & (b < B),
                other=0.0,
            ).to(tl.float32)
            b_scale = tl.load(batch_scales_ptr + b, mask=b < B, other=0.0)

        angle = -ts * TWO_PI
        batch_freqs = b_scale * inv_rep
        angle_b = angle[:, None]
        batch_angle = angle_b * batch_freqs[None, :]
        time_angle = (angle * pos_norm_s)[:, None] * inv_rep[None, :]

        row_base = b * (S * 2 * D) + offs_s[:, None] * (2 * D)
        col = offs_d[None, :]

        if EXACT:
            tl.store(cos_ptr + row_base + col, tl.cos(batch_angle))
            tl.store(cos_ptr + row_base + D + col, tl.cos(time_angle))
            tl.store(sin_ptr + row_base + col, tl.sin(batch_angle))
            tl.store(sin_ptr + row_base + D + col, tl.sin(time_angle))
        else:
            out_mask = (offs_s < S)[:, None] & (offs_d < D)[None, :]
            tl.store(cos_ptr + row_base + col, tl.cos(batch_angle), mask=out_mask)
            tl.store(cos_ptr + row_base + D + col, tl.cos(time_angle), mask=out_mask)
            tl.store(sin_ptr + row_base + col, tl.sin(batch_angle), mask=out_mask)
            tl.store(sin_ptr + row_base + D + col, tl.sin(time_angle), mask=out_mask)


class Model(nn.Module):
    def __init__(self, dim: int = 64, max_seq_len: int = 256, base: float = 10000.0):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq)
        inv_freq_repeat = inv_freq.repeat_interleave(2, dim=-1)
        self.register_buffer("inv_freq_repeat", inv_freq_repeat)
        positions = torch.arange(max_seq_len, dtype=torch.float)
        positions_norm = positions / max_seq_len * (2 * math.pi)
        self.register_buffer("positions_norm", positions_norm)
        batch_scales = torch.arange(max_seq_len, dtype=torch.float) / max_seq_len
        self.register_buffer("batch_scales", batch_scales)

    def forward(self, timestamps: torch.Tensor, seq_len: int):
        device = timestamps.device
        B = timestamps.shape[0]
        S = seq_len
        timestamps = timestamps.to(torch.float32)
        inv_freq_repeat = self.inv_freq_repeat.to(device)
        positions_norm = self.positions_norm[:S].to(device)
        batch_scales = self.batch_scales[:B].to(device)
        D = self.dim
        cos = torch.empty((B, S, 2 * D), device=device, dtype=torch.float32)
        sin = torch.empty((B, S, 2 * D), device=device, dtype=torch.float32)
        BLOCK_D = triton.next_power_of_2(D)
        if S == 8:
            BLOCK_S = 1
        elif S == 16:
            BLOCK_S = 4
        elif S <= 32:
            BLOCK_S = 8
        else:
            BLOCK_S = 32
        NUM_B = 2 if S >= 128 else 1
        exact = (S % BLOCK_S == 0) and (B % NUM_B == 0) and (D % BLOCK_D == 0)
        grid = (triton.cdiv(B, NUM_B), triton.cdiv(S, BLOCK_S))
        rotary_embed_kernel[grid](
            timestamps,
            inv_freq_repeat,
            positions_norm,
            batch_scales,
            cos,
            sin,
            D,
            S,
            2.0 * math.pi,
            B,
            BLOCK_S=BLOCK_S,
            BLOCK_D=BLOCK_D,
            NUM_B=NUM_B,
            EXACT=exact,
        )
        return cos, sin


class ModelNew(Model):
    pass


def get_inputs():
    B, SEQ = 4, 32
    timestamps = torch.rand(B, SEQ, device="npu")
    return [timestamps, SEQ]


def get_init_inputs():
    return [64, 256, 10000.0]


if __name__ == "__main__":
    model = Model(*get_init_inputs()).npu().eval()
    with torch.no_grad():
        cos, sin = model(*get_inputs())
    print(cos.shape, sin.shape)
