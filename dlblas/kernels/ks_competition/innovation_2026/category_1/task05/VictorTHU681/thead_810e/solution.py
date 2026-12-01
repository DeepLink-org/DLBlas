import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rotary_embedding_kernel(
    timestamps_ptr,   # [B * S] float32, flattened timestamps
    inv_freq_ptr,     # [D // 2] float32
    cos_ptr,          # [B * S * 2D] float32 output (cos)
    sin_ptr,          # [B * S * 2D] float32 output (sin)
    S,                # seq_len (runtime int)
    D: tl.constexpr,  # dim (constexpr)
    inv_max_seq_len,  # 1.0 / max_seq_len (float)
    TWO_PI: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // S
    s = row % S
    ts = tl.load(timestamps_ptr + row)
    angle = -ts * TWO_PI

    d = tl.arange(0, 2 * D)
    k = tl.where(d < D, d // 2, (d - D) // 2)
    inv = tl.load(inv_freq_ptr + k)

    bf = b.to(tl.float32)
    sf = s.to(tl.float32)
    scale = tl.where(d < D, bf * inv_max_seq_len, sf * inv_max_seq_len * TWO_PI)

    freq = scale * inv * angle
    offs = row * (2 * D) + d
    tl.store(cos_ptr + offs, tl.cos(freq))
    tl.store(sin_ptr + offs, tl.sin(freq))


class ModelNew(nn.Module):
    """MusicFlamingoRotaryEmbedding: batch (song) + time positional embedding.

    Fused Triton implementation. Reproduces the reference forward (which
    returns the (cos, sin) tuple) with a single kernel over the flattened
    [B, S, 2 * dim] output instead of ~12 small PyTorch ops.
    """

    def __init__(self, dim: int = 64, max_seq_len: int = 256, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (
            torch.arange(0, dim, 2, dtype=torch.float) / dim
        ))
        self.register_buffer("inv_freq", inv_freq)

        positions = torch.arange(max_seq_len, dtype=torch.float)
        positions_norm = positions / max_seq_len * (2 * math.pi)
        position_angles = positions_norm.unsqueeze(-1) * inv_freq
        position_angles = position_angles.repeat_interleave(2, dim=-1)
        self.register_buffer("position_angles", position_angles)

    def forward(self, timestamps: torch.Tensor, seq_len: int):
        B = timestamps.shape[0]
        S = seq_len
        t = timestamps.contiguous()
        out_shape = (B, S, 2 * self.dim)
        cos = torch.empty(out_shape, device=t.device, dtype=torch.float32)
        sin = torch.empty(out_shape, device=t.device, dtype=torch.float32)

        grid = (B * S,)
        _rotary_embedding_kernel[grid](
            t, self.inv_freq, cos, sin,
            S, self.dim, 1.0 / self.max_seq_len, 2 * math.pi,
            num_warps=4,
        )
        return cos, sin


def get_inputs():
    B, SEQ = 4, 32
    timestamps = torch.rand(B, SEQ, device="cuda")
    return [timestamps, SEQ]


def get_init_inputs():
    return [64, 256, 10000.0]
