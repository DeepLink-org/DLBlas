import math
import torch
import torch.nn as nn
import triton
import triton.language as tl

GCU_NUM_GRID = 24
TWO_PI = 6.283185307179586


@triton.jit
def _rope_cos_sin_kernel(
    timestamps_ptr,
    inv_freq_ptr,
    cos_ptr,
    sin_ptr,
    B, SEQ, seq_len,
    TWO_PI: tl.constexpr,
    D: tl.constexpr,
    D2: tl.constexpr,
    MAX_SEQ_LEN: tl.constexpr,
    NUM_SPC: tl.constexpr,
):
    pid = tl.program_id(0)
    TWO_D: tl.constexpr = 2 * D
    R = B * seq_len
    c = tl.arange(0, D)

    half = tl.arange(0, D2)
    inv = tl.load(inv_freq_ptr + half)
    inv = tl.reshape(inv, (D2, 1))
    inv = tl.broadcast_to(inv, (D2, 2))
    inv = tl.reshape(inv, (D,))

    for r in range(pid, R, NUM_SPC):
        b = r // seq_len
        s = r % seq_len
        angle = -tl.load(timestamps_ptr + b * SEQ + s) * TWO_PI
        base = r * TWO_D

        f_batch = ((b.to(tl.float32) / MAX_SEQ_LEN) * inv) * angle
        tl.store(cos_ptr + base + c, tl.cos(f_batch))
        tl.store(sin_ptr + base + c, tl.sin(f_batch))

        f_time = ((s.to(tl.float32) / MAX_SEQ_LEN) * TWO_PI * inv) * angle
        tl.store(cos_ptr + base + c + D, tl.cos(f_time))
        tl.store(sin_ptr + base + c + D, tl.sin(f_time))


class Model(nn.Module):
    def __init__(self, dim: int = 64, max_seq_len: int = 256, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq)
        positions = torch.arange(max_seq_len, dtype=torch.float)
        positions_norm = positions / max_seq_len * (2 * math.pi)
        position_angles = positions_norm.unsqueeze(-1) * inv_freq
        position_angles = position_angles.repeat_interleave(2, dim=-1)
        self.register_buffer("position_angles", position_angles)

    def forward(self, timestamps: torch.Tensor, seq_len: int):
        timestamps = timestamps.contiguous()
        inv_freq = self.inv_freq.contiguous()
        B, SEQ = timestamps.shape
        D = self.dim
        D2 = D // 2
        TWO_D = 2 * D
        R = B * seq_len

        cos = torch.empty((B, seq_len, TWO_D), device=timestamps.device, dtype=timestamps.dtype)
        sin = torch.empty_like(cos)

        grid = (min(R, GCU_NUM_GRID),)
        _rope_cos_sin_kernel[grid](
            timestamps, inv_freq, cos, sin,
            B, SEQ, seq_len,
            TWO_PI=TWO_PI,
            D=D,
            D2=D2,
            MAX_SEQ_LEN=self.max_seq_len,
            NUM_SPC=GCU_NUM_GRID,
            num_warps=1,
        )
        return cos, sin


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
