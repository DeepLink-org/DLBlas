"""Task05 MusicFlamingoRoPE — triton 3.0 兼容变体（沐曦/昆仑芯 3.0.0、天数 3.1.0）。

与 3.6 主实现（impl/task05_music_flamingo_rope.py）的差异：
- 去掉 CUDA graph 捕获/replay，每次 forward 走普通 kernel[grid] 调用
  （即主实现里的 _launch 路径）；cos/sin 输出缓冲与 grid 按 (b, seq_len)
  形状缓存复用（kernel 每次全量重写，只省 allocator 开销）；
- tl.exp2 改为 tl.math.exp2（3.0 的 tl.math 命名空间更稳）。
kernel 算法本体（单 kernel exp2 重算频率）、buffer 注册与 ModelNew 语义不变。
"""

import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rope_cos_sin_kernel(
    ts_ptr,
    cos_ptr,
    sin_ptr,
    LOG2_INV,  # -2*log2(base)/dim
    B_SCALE,   # 1/max_seq_len
    S_SCALE,   # 2*pi/max_seq_len
    N,         # total rows = B * seq_len
    S: tl.constexpr,  # seq_len
    D: tl.constexpr,  # dim: width of each half of the output row
    W: tl.constexpr,  # 2*dim: full output row width
    R: tl.constexpr,  # (b, s) rows handled per program
):
    # R flat (b, s) rows per program; the whole reference graph (~12 kernels)
    # collapses into this single launch.
    pid = tl.program_id(0)
    rows = pid * R + tl.arange(0, R)
    rmask = rows < N
    ts = tl.load(ts_ptr + rows, mask=rmask, other=0.0)
    angle = ts * -6.283185307179586

    bf = (rows // S).to(tl.float32) * B_SCALE  # b / max_seq_len
    sf = (rows % S).to(tl.float32) * S_SCALE   # s / max_seq_len * 2*pi

    j = tl.arange(0, W)
    k = ((j % D) // 2).to(tl.float32)          # repeat_interleave(2) index
    inv_freq = tl.math.exp2(k * LOG2_INV)      # base ** (-2k/dim)
    v = tl.where(j[None, :] < D, bf[:, None], sf[:, None]) \
        * inv_freq[None, :] * angle[:, None]

    o = rows[:, None] * W + j[None, :]
    tl.store(cos_ptr + o, tl.cos(v), mask=rmask[:, None])
    tl.store(sin_ptr + o, tl.sin(v), mask=rmask[:, None])


class ModelNew(nn.Module):
    """MusicFlamingoRotaryEmbedding fused into a single Triton kernel.

    Buffers inv_freq / position_angles are registered exactly like the
    reference for state_dict alignment; the kernel recomputes inv_freq via
    exp2 (well within 1e-2 tolerance) so it needs no buffer loads.
    """

    def __init__(
        self,
        dim: int = 64,
        max_seq_len: int = 256,
        base: float = 10000.0,
    ):
        super().__init__()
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

        self._dim = dim
        self._width = 2 * dim
        self._log2_inv = -2.0 * math.log2(base) / dim
        self._b_scale = 1.0 / max_seq_len
        self._s_scale = 2.0 * math.pi / max_seq_len
        self._buf_key = None
        self._buf = None

    def forward(self, timestamps: torch.Tensor, seq_len: int):
        b = timestamps.shape[0]
        key = (b, seq_len)
        if key != self._buf_key:
            dev = timestamps.device
            cos = torch.empty(
                b, seq_len, self._width, device=dev, dtype=torch.float32
            )
            sin = torch.empty(
                b, seq_len, self._width, device=dev, dtype=torch.float32
            )
            n = b * seq_len
            self._buf = (cos, sin, n, (triton.cdiv(n, 8),))
            self._buf_key = key
        cos, sin, n, grid = self._buf
        _rope_cos_sin_kernel[grid](
            timestamps, cos, sin,
            self._log2_inv, self._b_scale, self._s_scale,
            n, seq_len, self._dim, self._width, 8,
            num_warps=1,
        )
        return cos, sin


def get_inputs():
    # timestamps: [batch_size, seq_len] — normalized song timestamps per time step
    B, SEQ = 4, 32
    timestamps = torch.rand(B, SEQ, device="cuda")
    return [timestamps, SEQ]


def get_init_inputs():
    return [64, 256, 10000.0]
