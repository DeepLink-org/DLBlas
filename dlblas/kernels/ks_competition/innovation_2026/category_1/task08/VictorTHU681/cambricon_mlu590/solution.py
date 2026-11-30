import torch
import torch.nn as nn
import triton
import triton.language as tl

_F32 = torch.float32
_empty = torch.empty


@triton.jit
def _sinkhorn_fused_kernel(
    mixes_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    HC: tl.constexpr,
    BLOCK_HC: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
    EPS: tl.constexpr,
):
    """
    Fully-fused per-row kernel: one program instance handles one (b, s) row.

    Computes entirely in registers:
      * pre  = sigmoid(x[:hc] * s0 + base[:hc]) + eps
      * post = 2 * sigmoid(x[hc:2hc] * s1 + base[hc:2hc])
      * comb = sinkhorn_normalize(reshape(x[2hc:] * s2 + base[2hc:]))

    When HC is a power of two (BLOCK_HC == HC) the hc x hc tile is exact, so
    every padding mask/select is compiled away via the constexpr branch below.
    This substantially shortens the sequential Sinkhorn iteration chain while
    keeping the exact same operation order (and thus numerics) as the
    reference. The hc x hc matrix stays resident in registers across all
    iterations (no global traffic inside the loop).
    """
    pid = tl.program_id(0)
    row = pid.to(tl.int64)

    mix_hc: tl.constexpr = (2 + HC) * HC

    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    h = tl.arange(0, BLOCK_HC)
    xrow = mixes_ptr + row * mix_hc

    if BLOCK_HC == HC:
        # ---------- exact-tile fast path: no padding => no masks/selects ----------
        # pre gates: sigmoid(x[:hc] * s0 + base[:hc]) + eps
        x0 = tl.load(xrow + h)
        b0 = tl.load(base_ptr + h)
        z0 = x0 * s0 + b0
        pre = 1.0 / (1.0 + tl.exp(-z0)) + EPS
        tl.store(pre_ptr + row * HC + h, pre)

        # post gates: 2 * sigmoid(x[hc:2hc] * s1 + base[hc:2hc])
        x1 = tl.load(xrow + HC + h)
        b1 = tl.load(base_ptr + HC + h)
        z1 = x1 * s1 + b1
        post = 2.0 / (1.0 + tl.exp(-z1))
        tl.store(post_ptr + row * HC + h, post)

        # combination logits (hc x hc tile, row-major == .view(-1, hc, hc))
        off2 = h[:, None] * HC + h[None, :]
        raw = tl.load(xrow + 2 * HC + off2)
        bcb = tl.load(base_ptr + 2 * HC + off2)
        comb = raw * s2 + bcb

        # numerically-stable row softmax (matches reference op order exactly)
        rmax = tl.max(comb, axis=1)
        comb = tl.exp(comb - rmax[:, None])
        rsum = tl.sum(comb, axis=1)
        comb = comb / rsum[:, None] + EPS
        csum = tl.sum(comb, axis=0)
        comb = comb / (csum[None, :] + EPS)

        # remaining Sinkhorn iterations (register-only, eps inside division)
        for _ in range(SINKHORN_ITERS - 1):
            rsum = tl.sum(comb, axis=1)
            comb = comb / (rsum[:, None] + EPS)
            csum = tl.sum(comb, axis=0)
            comb = comb / (csum[None, :] + EPS)

        tl.store(comb_ptr + row * (HC * HC) + off2, comb)
    else:
        # ---------- padded-tile fallback for non power-of-two hc ----------
        hmask = h < HC

        x0 = tl.load(xrow + h, mask=hmask, other=0.0)
        b0 = tl.load(base_ptr + h, mask=hmask, other=0.0)
        z0 = x0 * s0 + b0
        pre = 1.0 / (1.0 + tl.exp(-z0)) + EPS
        tl.store(pre_ptr + row * HC + h, pre, mask=hmask)

        x1 = tl.load(xrow + HC + h, mask=hmask, other=0.0)
        b1 = tl.load(base_ptr + HC + h, mask=hmask, other=0.0)
        z1 = x1 * s1 + b1
        post = 2.0 / (1.0 + tl.exp(-z1))
        tl.store(post_ptr + row * HC + h, post, mask=hmask)

        m2 = hmask[:, None] & hmask[None, :]
        raw = tl.load(xrow + 2 * HC + h[:, None] * HC + h[None, :], mask=m2, other=0.0)
        bcb = tl.load(base_ptr + 2 * HC + h[:, None] * HC + h[None, :], mask=m2, other=0.0)
        comb = raw * s2 + bcb

        rmax = tl.max(tl.where(m2, comb, float("-inf")), axis=1)
        comb = tl.where(m2, tl.exp(comb - rmax[:, None]), 0.0)
        rsum = tl.sum(comb, axis=1)
        comb = tl.where(m2, comb / rsum[:, None] + EPS, 0.0)
        csum = tl.sum(comb, axis=0)
        comb = tl.where(m2, comb / (csum[None, :] + EPS), 0.0)

        # comb is exactly 0.0 on padded lanes here, so plain reductions are safe.
        for _ in range(SINKHORN_ITERS - 1):
            rsum = tl.sum(comb, axis=1)
            comb = tl.where(m2, comb / (rsum[:, None] + EPS), 0.0)
            csum = tl.sum(comb, axis=0)
            comb = tl.where(m2, comb / (csum[None, :] + EPS), 0.0)

        tl.store(comb_ptr + row * (HC * HC) + h[:, None] * HC + h[None, :], comb, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps
        # Pre-compute all launch-time constants once (kept out of forward()).
        hc = int(hc_mult)
        self._hc = hc
        self._mix_hc = (2 + hc) * hc
        self._block_hc = triton.next_power_of_2(max(1, hc))
        self._iters = max(1, int(sinkhorn_iters))
        self._num_warps = 1 if hc <= 8 else 4
        self._eps = float(eps)
        # Zero-dispatch launch cache: n_rows -> direct CompiledKernel runner.
        # Values: callable = ready to use, False = unsupported (build failed).
        self._runners = {}
        self._fast_disabled = False

    def _build_runner(self, n_rows, x, scale, base, pre, post, comb):
        """
        Pre-compile the kernel and capture a direct launch handle that bypasses
        the JIT dispatch layer (arg binding + specialization lookup) on every
        call. Returns None if the backend does not support this; the caller
        then permanently falls back to the standard dispatch path.
        """
        try:
            compiled = _sinkhorn_fused_kernel.warmup(
                x, scale, base, pre, post, comb,
                HC=self._hc,
                BLOCK_HC=self._block_hc,
                SINKHORN_ITERS=self._iters,
                EPS=self._eps,
                grid=(1,),
                num_warps=self._num_warps,
            )
            return compiled[(n_rows, 1, 1)]
        except Exception:
            return None

    def forward(
        self,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, mix_hc = mixes.shape
        if mix_hc != self._mix_hc:
            raise ValueError(f"expected mix dim {self._mix_hc}, got {mix_hc}")

        # The kernel indexes flat contiguous rows of length mix_hc, so any
        # contiguous fp32 tensor works directly (no reshape/copy on hot path).
        if mixes.dtype is _F32 and mixes.is_contiguous():
            x = mixes
        else:
            x = mixes.reshape(-1, mix_hc).to(dtype=_F32).contiguous()

        hc = self._hc
        # new_empty inherits dtype/device from x: no kwargs, cheaper allocation.
        pre = x.new_empty((b, s, hc))
        post = x.new_empty((b, s, hc))
        comb = x.new_empty((b, s, hc, hc))

        n_rows = b * s
        if n_rows == 0:
            return pre, post, comb

        base = hc_base if hc_base.dtype is _F32 else hc_base.to(dtype=_F32)
        if not base.is_contiguous():
            base = base.contiguous()

        scale = hc_scale if hc_scale.dtype is _F32 else hc_scale.to(dtype=_F32)
        if not scale.is_contiguous():
            scale = scale.contiguous()

        # ---- zero-dispatch fast launch (identical binary as standard path) ----
        # The cached binary was specialized for 16-byte-aligned pointers; only
        # use it when every argument pointer still satisfies that (fresh torch
        # allocations always do; odd storage-offset views do not). The OR/AND
        # form checks all six pointers with a single expression.
        if not self._fast_disabled:
            runners = self._runners
            try:
                runner = runners[n_rows]
            except KeyError:
                runner = self._build_runner(n_rows, x, scale, base, pre, post, comb)
                runners[n_rows] = runner if runner is not None else False
            if runner and (
                (
                    x.data_ptr()
                    | base.data_ptr()
                    | scale.data_ptr()
                    | pre.data_ptr()
                    | post.data_ptr()
                    | comb.data_ptr()
                )
                & 15
            ) == 0:
                try:
                    runner(x, scale, base, pre, post, comb)
                    return pre, post, comb
                except Exception:
                    # Launcher incompatible with this backend: disable forever.
                    self._fast_disabled = True
                    runners.clear()

        # ---- standard JIT dispatch (also the permanent fallback) ----
        _sinkhorn_fused_kernel[(n_rows,)](
            x,
            scale,
            base,
            pre,
            post,
            comb,
            HC=hc,
            BLOCK_HC=self._block_hc,
            SINKHORN_ITERS=self._iters,
            EPS=self._eps,
            num_warps=self._num_warps,
        )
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
