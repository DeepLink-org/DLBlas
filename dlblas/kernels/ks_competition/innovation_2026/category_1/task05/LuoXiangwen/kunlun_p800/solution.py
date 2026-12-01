import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rope_fused_kernel(
    timestamps_ptr,
    batch_freqs_ptr,
    pos_angles_ptr,
    cos_ptr,
    sin_ptr,
    S,
    D: tl.constexpr,
    TWO_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    offs_d = tl.arange(0, D)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)

    ts = tl.load(timestamps_ptr + pid_b * S + offs_s).to(tl.float32)
    bf = tl.load(batch_freqs_ptr + pid_b * D + offs_d).to(tl.float32)

    batch_arg = ts[:, None] * bf[None, :]

    out_base = pid_b * S * TWO_D + offs_s[:, None] * TWO_D

    tl.store(cos_ptr + out_base + offs_d[None, :], tl.cos(batch_arg))
    tl.store(sin_ptr + out_base + offs_d[None, :], tl.sin(batch_arg))

    pa = tl.load(pos_angles_ptr + offs_s[:, None] * D + offs_d[None, :]).to(tl.float32)
    angle = -ts * 6.283185307179586
    time_arg = pa * angle[:, None]

    tl.store(cos_ptr + out_base + D + offs_d[None, :], tl.cos(time_arg))
    tl.store(sin_ptr + out_base + D + offs_d[None, :], tl.sin(time_arg))


class Model(nn.Module):
    def __init__(
        self,
        dim: int = 64,
        max_seq_len: int = 256,
        base: float = 10000.0,
    ):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq)

        inv_freq_exp = inv_freq.repeat_interleave(2, dim=-1)
        self.register_buffer("inv_freq_exp", inv_freq_exp, persistent=False)
        self.register_buffer(
            "inv_freq_exp_scaled",
            inv_freq_exp * (-2.0 * math.pi),
            persistent=False,
        )

        positions = torch.arange(max_seq_len, dtype=torch.float)
        positions_norm = positions / max_seq_len * (2 * math.pi)
        position_angles = positions_norm.unsqueeze(-1) * inv_freq
        position_angles = position_angles.repeat_interleave(2, dim=-1)
        self.register_buffer("position_angles", position_angles)

    def forward(self, timestamps: torch.Tensor, seq_len: int):
        B, S = timestamps.shape
        D = self.dim
        TWO_D = 2 * D

        cos = torch.empty(B, S, TWO_D, device=timestamps.device, dtype=torch.float32)
        sin = torch.empty(B, S, TWO_D, device=timestamps.device, dtype=torch.float32)

        batch_positions = torch.arange(
            B, device=timestamps.device, dtype=torch.float32
        ) / self.max_seq_len
        batch_freqs = batch_positions[:, None] * self.inv_freq_exp_scaled

        BLOCK_S = 32
        grid = (B, triton.cdiv(S, BLOCK_S))

        _rope_fused_kernel[grid](
            timestamps,
            batch_freqs,
            self.position_angles,
            cos,
            sin,
            S,
            D=D,
            TWO_D=TWO_D,
            BLOCK_S=BLOCK_S,
            num_warps=2,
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
