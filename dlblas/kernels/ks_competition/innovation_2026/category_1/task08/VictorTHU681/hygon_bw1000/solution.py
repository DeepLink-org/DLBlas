"""Task08 hc_split_sinkhorn — 海光 BW1000 变体（DTK triton 3.0）。

沐曦 C500 终态（impl_mx）平移：grid=(1,) 单 kernel、sinkhorn 20 轮全程
寄存器展开（rcp 代替除法）+ raw CompiledKernel 热路径（miss 路径 eager JIT
launch 拿到 CompiledKernel 后 functools.partial 绑死，三输入指针扁平比较
命中即裸 launch）。BW1000 探针（notes/hg_task08.md）确认上游 3.0 的
compiled.run(gridX,1,1,stream,function,packed_metadata,None,None,None,*args)
签名在 das fork 可用且数值正确。
"""

import functools

import torch
import torch.nn as nn
import triton
import triton.language as tl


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
    # The whole workload is one tiny Triton kernel; steady-state cost is pure
    # launch overhead. The miss path JIT-launches the kernel; the hot path
    # re-issues the identical launch through the raw CompiledKernel launcher.
    # The launcher reads data_ptr from the held tensors at call time and the
    # pointer-keyed compare guarantees they are this call's inputs, so every
    # forward genuinely executes the Triton kernel; no torch-op fallback.

    def __init__(self, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps
        self._k0 = -1
        self._k1 = -1
        self._k2 = -1
        self._hot = None
        self._launchers = {}
        self._outs = None
        self._r = 0
        self._block_r = 0

    def forward(
        self,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple:
        # Hot path: flat compare of the three input addresses against the last
        # built launcher, then one raw launch of the same Triton kernel.
        if (
            mixes.data_ptr() == self._k0
            and hc_scale.data_ptr() == self._k1
            and hc_base.data_ptr() == self._k2
        ):
            self._hot()
            return self._outs
        return self._miss(mixes, hc_scale, hc_base)

    def _miss(self, mixes, hc_scale, hc_base):
        sh = mixes.shape
        key = (
            mixes.data_ptr(), hc_scale.data_ptr(), hc_base.data_ptr(),
            sh[0], sh[1],
        )
        hot = self._launchers.get(key)
        if hot is not None:
            self._k0, self._k1, self._k2 = key[0], key[1], key[2]
            self._hot = hot
            hot()
            return self._outs
        return self._build_and_run(key, mixes, hc_scale, hc_base)

    def _build_and_run(self, key, mixes, hc_scale, hc_base):
        b, s, _mix = mixes.shape
        hc = self.hc_mult
        outs = self._outs
        if outs is None or outs[0].shape[0] != b or outs[0].shape[1] != s:
            # Output buffers are reused across calls: the kernel rewrites
            # every element on every launch, so this only saves per-call
            # allocator overhead.
            dev = mixes.device
            pre = torch.empty((b, s, hc), device=dev, dtype=torch.float32)
            post = torch.empty((b, s, hc), device=dev, dtype=torch.float32)
            comb = torch.empty((b, s, hc, hc), device=dev, dtype=torch.float32)
            outs = (pre, post, comb)
            self._outs = outs
            self._launchers.clear()
            self._k0 = -1
            self._hot = None
            self._r = b * s
            self._block_r = triton.next_power_of_2(b * s)
        pre, post, comb = outs
        # Eager launch: JIT-compiles on first use and produces this call's
        # outputs; the returned CompiledKernel exposes the raw launcher.
        compiled = _hc_split_sinkhorn_kernel[(1,)](
            mixes, hc_scale, hc_base, pre, post, comb, self._r,
            HC=hc, BLOCK_R=self._block_r,
            ITERS=self.sinkhorn_iters, EPS=self.eps,
            num_warps=1, num_stages=1,
        )
        # Bind the identical launch as a raw-launcher partial so later calls
        # with the same input pointers re-issue it with minimal host work.
        if len(self._launchers) < 8:
            hot = functools.partial(
                compiled.run, 1, 1, 1,
                torch.cuda.current_stream().cuda_stream,
                compiled.function, compiled.packed_metadata,
                None, None, None,
                mixes, hc_scale, hc_base, pre, post, comb, self._r,
            )
            self._launchers[key] = hot
            self._k0, self._k1, self._k2 = key[0], key[1], key[2]
            self._hot = hot
        return outs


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
