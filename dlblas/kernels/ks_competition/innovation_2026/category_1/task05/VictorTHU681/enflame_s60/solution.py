"""Task05 MusicFlamingoRoPE — 燧原 S60 变体（基于 impl30，eager、无 graph、无侧流）。

与 impl30 的差异（配方来自 notes/s60_findings.md 三点五节，task02 已实证）：
- 原固定 (R=8, num_warps=1) 改为 4 配置 autotune（含 R=64/grid=2 贴
  multiprocessor_count=2 的档位），warmup 期免费选参；
- 首调收敛后冻结 best_config，稳态走 CompiledKernel.run 裸 launch
  （实测省 ~25-30μs/调用）。cos/sin 输出缓冲按 (b, seq_len) 缓存复用，
  kernel 每次全量重写。
kernel 本体纯 elementwise 无归约（nw=1 静默算错风险不适用），算法
（单 kernel exp2 重算频率）、buffer 注册与 ModelNew 语义不变。
"""

import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"R": 8}, num_warps=1),
        triton.Config({"R": 16}, num_warps=1),
        triton.Config({"R": 32}, num_warps=2),
        triton.Config({"R": 64}, num_warps=4),
    ],
    key=["N"],
)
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
        # ((b, seq_len), krun, kfun, kmeta, stream, g0, tail args, outs)
        self._fast = None

    def forward(self, timestamps: torch.Tensor, seq_len: int):
        st = self._fast
        if st is not None and st[0] == (timestamps.shape[0], seq_len):
            # Steady state: raw CompiledKernel.run of the frozen best config
            # (same Triton kernel, live timestamps input). cos/sin buffers
            # are fully rewritten by the kernel every call.
            st[1](st[5], 1, 1, st[4], st[2], st[3], None, None, None,
                  timestamps, *st[6])
            return st[7]
        return self._autotune_forward(timestamps, seq_len)

    def _autotune_forward(self, timestamps, seq_len):
        b = timestamps.shape[0]
        dev = timestamps.device
        w = self._width
        cos = torch.empty(b, seq_len, w, device=dev, dtype=torch.float32)
        sin = torch.empty(b, seq_len, w, device=dev, dtype=torch.float32)
        n = b * seq_len
        _rope_cos_sin_kernel[lambda META: (triton.cdiv(n, META["R"]),)](
            timestamps, cos, sin,
            self._log2_inv, self._b_scale, self._s_scale,
            n, seq_len, self._dim, w,
        )
        cfg = getattr(_rope_cos_sin_kernel, "best_config", None)
        if cfg is not None:
            r = cfg.kwargs["R"]
            g0 = triton.cdiv(n, r)
            # One standard dispatch with the frozen config hits the compile
            # cache and hands us the CompiledKernel for raw launching (it
            # rewrites cos/sin with identical values, harmless).
            kern = _rope_cos_sin_kernel.fn.run(
                timestamps, cos, sin,
                self._log2_inv, self._b_scale, self._s_scale,
                n, S=seq_len, D=self._dim, W=w, R=r,
                num_warps=cfg.num_warps, num_stages=cfg.num_stages,
                grid=(g0,), warmup=False,
            )
            devid = triton.runtime.driver.active.get_current_device()
            stream = triton.runtime.driver.active.get_current_stream(devid)
            tail = (cos, sin, self._log2_inv, self._b_scale, self._s_scale,
                    n, seq_len, self._dim, w, r)
            self._fast = ((b, seq_len), kern.run, kern.function,
                          kern.packed_metadata, stream, g0, tail, (cos, sin))
        return cos, sin


def get_inputs():
    # timestamps: [batch_size, seq_len] — normalized song timestamps per time step
    B, SEQ = 4, 32
    timestamps = torch.rand(B, SEQ, device="cuda")
    return [timestamps, SEQ]


def get_init_inputs():
    return [64, 256, 10000.0]
