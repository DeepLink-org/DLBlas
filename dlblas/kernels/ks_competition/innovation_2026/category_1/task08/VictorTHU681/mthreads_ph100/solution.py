import torch
import torch.nn as nn
import triton
import triton.language as tl

_F32 = torch.float32


@triton.jit
def _fused_gate_sinkhorn_kernel(
    mixes_ptr,      # flat (n_rows, MIX_HC) fp32, row-major
    scale_ptr,      # (3,) fp32 -> s0, s1, s2
    base_ptr,       # (MIX_HC,) fp32
    pre_ptr,        # (n_rows, HC) fp32 out
    post_ptr,       # (n_rows, HC) fp32 out
    comb_ptr,       # (n_rows, HC*HC) fp32 out
    n_rows,
    eps: tl.constexpr,
    HC: tl.constexpr,
    MIX_HC: tl.constexpr,
    BLOCK_H: tl.constexpr,   # next_pow2(HC)
    N_EXTRA: tl.constexpr,   # sinkhorn_iters - 1 (>= 0); compile-time => tight loop
):
    # One program computes the *entire* pipeline for one (b, s) row:
    # pre/post gates + full Sinkhorn normalization, all in registers.
    row = tl.program_id(0)
    if row < n_rows:
        h = tl.arange(0, BLOCK_H)
        h_mask = h < HC

        s0 = tl.load(scale_ptr + 0)
        s1 = tl.load(scale_ptr + 1)
        s2 = tl.load(scale_ptr + 2)

        x_row = row * MIX_HC

        # ---- pre gate: sigmoid(x[:HC] * s0 + base[:HC]) + eps ----
        x0 = tl.load(mixes_ptr + x_row + h, mask=h_mask, other=0.0)
        b0 = tl.load(base_ptr + h, mask=h_mask, other=0.0)
        pre = 1.0 / (1.0 + tl.exp(-(x0 * s0 + b0))) + eps
        tl.store(pre_ptr + row * HC + h, pre, mask=h_mask)

        # ---- post gate: 2 * sigmoid(x[HC:2HC] * s1 + base[HC:2HC]) ----
        x1 = tl.load(mixes_ptr + x_row + HC + h, mask=h_mask, other=0.0)
        b1 = tl.load(base_ptr + HC + h, mask=h_mask, other=0.0)
        post = 2.0 / (1.0 + tl.exp(-(x1 * s1 + b1)))
        tl.store(post_ptr + row * HC + h, post, mask=h_mask)

        # ---- comb matrix (HC x HC) held entirely in registers ----
        r = tl.arange(0, BLOCK_H)[:, None]
        c = tl.arange(0, BLOCK_H)[None, :]
        m2 = (r < HC) & (c < HC)

        x2 = tl.load(mixes_ptr + x_row + 2 * HC + r * HC + c, mask=m2, other=0.0)
        b2 = tl.load(base_ptr + 2 * HC + r * HC + c, mask=m2, other=0.0)
        comb = tl.where(m2, x2 * s2 + b2, float("-inf"))

        # Round 1: max-subtracted row softmax, then comb/rowsum + eps
        row_max = tl.max(comb, axis=1)
        comb = tl.exp(comb - row_max[:, None])           # masked lanes -> 0
        row_sum = tl.sum(comb, axis=1)
        comb = tl.where(m2, comb / row_sum[:, None] + eps, 0.0)

        # then comb / (colsum + eps)
        col_sum = tl.sum(comb, axis=0)
        comb = comb / (col_sum[None, :] + eps)

        # Remaining Sinkhorn rounds (identical formula to reference loop);
        # constant trip count lets the backend unroll/pipeline the loop.
        for _ in range(N_EXTRA):
            rs = tl.sum(comb, axis=1)
            comb = comb / (rs[:, None] + eps)
            cs = tl.sum(comb, axis=0)
            comb = comb / (cs[None, :] + eps)

        tl.store(comb_ptr + row * HC * HC + r * HC + c, comb, mask=m2)


class ModelNew(nn.Module):
    """Fused gate + Sinkhorn pipeline in a single Triton launch.

    The workload per call is tiny (n_rows x 24 elements), so end-to-end
    latency is dominated by host-side per-call overhead. This version keeps
    the proven one-CTA-per-row kernel and minimizes Python work in forward:
    all shape/launch constants are precomputed in __init__, the fp32
    contiguous fast path needs only two cheap checks per tensor, and the
    kernel is launched with positional constexprs (no kwarg dict handling).
    """

    def __init__(self, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps
        # Launch constants are fixed per instance: precompute once.
        self._expected = (2 + hc_mult) * hc_mult
        self._block_h = triton.next_power_of_2(hc_mult)
        self._n_extra = max(sinkhorn_iters - 1, 0)

    def forward(
        self,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hc = self.hc_mult
        b, s, mix_hc = mixes.shape
        if mix_hc != self._expected:
            raise ValueError(f"expected mix dim {self._expected}, got {mix_hc}")

        # Match reference numerics (fp32 math). Fast path: fp32 contiguous
        # inputs (the common case) skip all conversion/copy ops entirely.
        if mixes.dtype is not _F32 or not mixes.is_contiguous():
            mixes = mixes.to(dtype=_F32).contiguous()
        if hc_base.dtype is not _F32 or not hc_base.is_contiguous():
            hc_base = hc_base.to(dtype=_F32).contiguous()
        if hc_scale.dtype is not _F32 or not hc_scale.is_contiguous():
            hc_scale = hc_scale.to(dtype=_F32).contiguous()

        n_rows = b * s
        dev = mixes.device
        # Allocate outputs directly in their final (b, s, ...) shapes: the
        # contiguous flat layout is identical to (n_rows, ...) row-major,
        # so no reshape/view ops are needed before returning.
        pre = torch.empty((b, s, hc), dtype=_F32, device=dev)
        post = torch.empty((b, s, hc), dtype=_F32, device=dev)
        comb = torch.empty((b, s, hc, hc), dtype=_F32, device=dev)

        if n_rows > 0:
            # Single fused launch replaces the entire PyTorch op chain.
            # eps / N_EXTRA are compile-time constants => fewer runtime args,
            # constant-folded eps, and a tight Sinkhorn loop. Constexprs are
            # passed positionally (signature order) to minimize dispatch cost.
            _fused_gate_sinkhorn_kernel[(n_rows,)](
                mixes, hc_scale, hc_base, pre, post, comb, n_rows,
                self.eps, hc, mix_hc, self._block_h, self._n_extra,
                num_warps=1,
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
