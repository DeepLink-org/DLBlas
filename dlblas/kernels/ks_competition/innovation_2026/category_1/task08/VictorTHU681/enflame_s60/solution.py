"""Task08 hc_split_sinkhorn — 燧原 S60 变体（基于 impl30，eager、无 graph、无侧流）。

与 impl30 的差异（配方来自 notes/s60_findings.md 三点五节，task02 已实证）：
- 原固定 (num_warps=1, num_stages=1) 改为 3 档 num_warps autotune，
  warmup 期免费选参；本 kernel 含跨行归约（axis=1），nw=1 档在 S60 冒烟
  的首调校验已证正确，其余档位经真机逐配置数值审计（probe_wave2_audit.py）；
- 首调收敛后冻结 best_config，稳态走 CompiledKernel.run 裸 launch
  （实测省 ~25-30μs/调用）。输出缓冲按 (b, s) 缓存复用，kernel 每次全量重写。
kernel 算法本体（grid=(1,) 单 program、sinkhorn 全程寄存器、3D 归约）
与 ModelNew 语义不变。
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1, num_stages=1),
        triton.Config({}, num_warps=2, num_stages=1),
        triton.Config({}, num_warps=4, num_stages=1),
    ],
    key=["R"],
)
@triton.jit
def _hc_split_sinkhorn_kernel(
    x_ptr,      # mixes    [R, MIX] fp32 contiguous
    scale_ptr,  # hc_scale [3]      fp32
    base_ptr,   # hc_base  [MIX]    fp32
    pre_ptr,    # out      [R, HC]  fp32
    post_ptr,   # out      [R, HC]  fp32
    comb_ptr,   # out      [R, HC, HC] fp32
    R,
    HC: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
):
    # Whole problem (R=16 rows, 24 floats each) fits in one program's registers:
    # a single launch replaces the ~100 tiny kernels of the eager reference.
    MIX: tl.constexpr = (2 + HC) * HC
    rows = tl.arange(0, BLOCK_R)
    rmask = rows < R
    c = tl.arange(0, HC)

    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    base_a = tl.load(base_ptr + c)
    base_b = tl.load(base_ptr + HC + c)
    ij = c[:, None] * HC + c[None, :]            # [HC, HC]
    base_c = tl.load(base_ptr + 2 * HC + ij)     # [HC, HC]

    offs2 = rows[:, None] * MIX + c[None, :]
    m2 = rmask[:, None]
    xa = tl.load(x_ptr + offs2, mask=m2, other=0.0)
    xb = tl.load(x_ptr + offs2 + HC, mask=m2, other=0.0)

    ij3 = ij[None, :, :]                         # [1, HC, HC]
    offs3 = rows[:, None, None] * MIX + 2 * HC + ij3
    m3 = rmask[:, None, None]
    xc = tl.load(x_ptr + offs3, mask=m3, other=0.0)

    pre = tl.sigmoid(xa * s0 + base_a[None, :]) + EPS
    post = 2.0 * tl.sigmoid(xb * s1 + base_b[None, :])
    comb = xc * s2 + base_c[None, :, :]          # [BLOCK_R, HC, HC]

    # Sinkhorn, all in registers. Mirrors the reference exactly:
    # iteration 1 adds eps AFTER the row division, later ones put it in the
    # denominator. Division is strength-reduced to reciprocal-multiply
    # (64 rcp instead of 256 div per half-step; error ~1 ulp, tol is 1e-2).
    rmax = tl.max(comb, axis=2)
    comb = tl.exp(comb - rmax[:, :, None])
    comb = comb * (1.0 / tl.sum(comb, axis=2))[:, :, None] + EPS
    comb = comb * (1.0 / (tl.sum(comb, axis=1) + EPS))[:, None, :]
    for _ in tl.static_range(ITERS - 1):
        comb = comb * (1.0 / (tl.sum(comb, axis=2) + EPS))[:, :, None]
        comb = comb * (1.0 / (tl.sum(comb, axis=1) + EPS))[:, None, :]

    tl.store(pre_ptr + rows[:, None] * HC + c[None, :], pre, mask=m2)
    tl.store(post_ptr + rows[:, None] * HC + c[None, :], post, mask=m2)
    tl.store(comb_ptr + rows[:, None, None] * (HC * HC) + ij3, comb, mask=m3)


class ModelNew(nn.Module):
    def __init__(self, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps
        # ((b, s), krun, kfun, kmeta, stream, tail args, outs)
        self._fast = None

    def forward(
        self,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple:
        st = self._fast
        if st is not None and st[0] == mixes.shape[:2]:
            # Steady state: raw CompiledKernel.run of the frozen best config
            # (same Triton kernel, live inputs). Output buffers are fully
            # rewritten by the kernel every call.
            st[1](1, 1, 1, st[4], st[2], st[3], None, None, None,
                  mixes, hc_scale, hc_base, *st[5])
            return st[6]
        return self._autotune_forward(mixes, hc_scale, hc_base)

    def _autotune_forward(self, mixes, hc_scale, hc_base):
        b, s, _mix = mixes.shape
        hc = self.hc_mult
        dev = mixes.device
        r = b * s
        block_r = triton.next_power_of_2(r)
        pre = torch.empty((b, s, hc), device=dev, dtype=torch.float32)
        post = torch.empty((b, s, hc), device=dev, dtype=torch.float32)
        comb = torch.empty((b, s, hc, hc), device=dev, dtype=torch.float32)
        _hc_split_sinkhorn_kernel[(1,)](
            mixes, hc_scale, hc_base, pre, post, comb, r,
            HC=hc, BLOCK_R=block_r,
            ITERS=self.sinkhorn_iters, EPS=self.eps,
        )
        cfg = getattr(_hc_split_sinkhorn_kernel, "best_config", None)
        if cfg is not None:
            # One standard dispatch with the frozen config hits the compile
            # cache and hands us the CompiledKernel for raw launching (it
            # rewrites the buffers with identical values, harmless).
            kern = _hc_split_sinkhorn_kernel.fn.run(
                mixes, hc_scale, hc_base, pre, post, comb, r,
                HC=hc, BLOCK_R=block_r,
                ITERS=self.sinkhorn_iters, EPS=self.eps,
                num_warps=cfg.num_warps, num_stages=cfg.num_stages,
                grid=(1,), warmup=False,
            )
            devid = triton.runtime.driver.active.get_current_device()
            stream = triton.runtime.driver.active.get_current_stream(devid)
            tail = (pre, post, comb, r, hc, block_r,
                    self.sinkhorn_iters, self.eps)
            self._fast = ((b, s), kern.run, kern.function,
                          kern.packed_metadata, stream, tail,
                          (pre, post, comb))
        return pre, post, comb


def get_init_inputs():
    """Returns positional args for Model.__init__: (hc_mult, sinkhorn_iters, eps)."""
    return [4, 20, 1e-6]


def get_inputs():
    """Returns positional args for Model.forward: (mixes, hc_scale, hc_base)."""
    hc = 4
    mix_hc = (2 + hc) * hc
    torch.manual_seed(0)
    mixes = torch.randn(2, 8, mix_hc, dtype=torch.float32)
    hc_scale = torch.tensor([0.5, 0.25, 1.0], dtype=torch.float32)
    hc_base = torch.randn(mix_hc, dtype=torch.float32) * 0.1
    return [mixes, hc_scale, hc_base]
