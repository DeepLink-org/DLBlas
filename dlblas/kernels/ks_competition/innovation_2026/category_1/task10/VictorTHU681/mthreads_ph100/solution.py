import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mhc_mix_bwd_kernel(
    x_ptr,        # input_mix flattened view: (n_rows, C)
    scale_ptr,    # mhc_scale: (1,)
    base_ptr,     # mhc_base: (C,)
    go_ptr,       # grad_out flattened view: (n_rows, C)
    gx_ptr,       # out: grad_input_mix flattened (n_rows, C)
    gscale_ptr,   # out: grad_mhc_scale (1,)
    gbase_ptr,    # out: grad_mhc_base (C,)
    n_rows,
    C: tl.constexpr,
    C_PAD: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    # Fused backward of z = x * scale + base -> sigmoid:
    #   gz       = go * sig * (1 - sig)
    #   gx       = gz * scale
    #   gbase[c] = sum_rows gz[:, c]
    #   gscale   = sum_all  gz * x
    #
    # Single persistent program: the per-column and scalar reductions
    # accumulate in registers, so no atomics and no extra launches are
    # needed.  Masked lanes load go == 0 (and z == base, finite), hence
    # gz == 0 there: the register reductions stay exact without tl.where.
    cols = tl.arange(0, C_PAD)
    cmask = cols < C

    scale = tl.load(scale_ptr).to(tl.float32)
    base = tl.load(base_ptr + cols, mask=cmask, other=0.0).to(tl.float32)

    acc_base = tl.zeros([C_PAD], dtype=tl.float32)  # per-column sums of gz
    acc_gzx = tl.zeros([C_PAD], dtype=tl.float32)   # per-column sums of gz*x

    for start in range(0, n_rows, BLOCK_ROWS):
        rows = start + tl.arange(0, BLOCK_ROWS)
        mask = (rows < n_rows)[:, None] & cmask[None, :]
        offs = rows[:, None] * C + cols[None, :]

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        go = tl.load(go_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        # forward recompute (fused sigmoid backward)
        z = x * scale + base
        sig = 1.0 / (1.0 + tl.exp(-z))
        gz = go * sig * (1.0 - sig)

        # grad wrt input_mix
        tl.store(gx_ptr + offs, (gz * scale).to(gx_ptr.dtype.element_ty), mask=mask)

        # accumulate reductions in registers (single program -> no atomics)
        acc_base += tl.sum(gz, axis=0)
        acc_gzx += tl.sum(gz * x, axis=0)

    tl.store(gbase_ptr + cols, acc_base.to(gbase_ptr.dtype.element_ty), mask=cmask)
    tl.store(gscale_ptr, tl.sum(acc_gzx, axis=0).to(gscale_ptr.dtype.element_ty))


# Host-side hot-path bindings: the op is launch-latency bound, so every
# per-call Python operation matters.  Bind once at module level.
_empty_like = torch.empty_like
_GRID = (1,)


class ModelNew(nn.Module):
    """
    Model that computes manual backward of mhc_head_compute_mix.

    One fused Triton launch recomputes sigmoid(z), writes grad_input_mix,
    and accumulates grad_mhc_base / grad_mhc_scale in registers (single
    CTA, no atomics), replacing ~10 separate PyTorch kernel launches.

    The op is launch-latency bound, so the host path is minimal:
      * no .contiguous() dispatches (inputs are contiguous per contract),
      * module-level bound torch.empty_like and a constant (1,) grid,
      * positional constexpr binding with BLOCK_ROWS=2048 / num_warps=16,
        covering the whole 2048-row workload in a single loop iteration,
      * __call__ bound directly to forward to skip hook dispatch.
    """

    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(
        self,
        input_mix: torch.Tensor,
        mhc_scale: torch.Tensor,
        mhc_base: torch.Tensor,
        grad_out: torch.Tensor,
    ):
        """
        Manual backward computation.

        Args:
            input_mix: (n0, n1, mhc_mult)
            mhc_scale: (1,)
            mhc_base: (mhc_mult,)
            grad_out: same shape as input_mix

        Returns:
            grad_input_mix, grad_mhc_scale, grad_mhc_base
        """
        n0, n1, C = input_mix.shape

        grad_input_mix = _empty_like(input_mix)   # (n0, n1, C)
        grad_mhc_scale = _empty_like(mhc_scale)   # (1,)
        grad_mhc_base = _empty_like(mhc_base)     # (C,)

        _mhc_mix_bwd_kernel[_GRID](
            input_mix, mhc_scale, mhc_base, grad_out,
            grad_input_mix, grad_mhc_scale, grad_mhc_base,
            n0 * n1,
            C, 1 << (C - 1).bit_length(), 2048,  # C, C_PAD, BLOCK_ROWS
            num_warps=16,
        )

        return grad_input_mix, grad_mhc_scale, grad_mhc_base

    # Functionally identical dispatch: forward is invoked directly with the
    # same arguments, skipping nn.Module hook machinery on the hot path.
    __call__ = forward


batch0 = 2
batch1 = 1024
mhc_mult = 4


def get_inputs():
    input_mix = torch.randn(batch0, batch1, mhc_mult, dtype=torch.float32)
    mhc_scale = torch.randn(1, dtype=torch.float32)
    mhc_base = torch.randn(mhc_mult, dtype=torch.float32)
    grad_out = torch.randn(batch0, batch1, mhc_mult, dtype=torch.float32)

    return [input_mix, mhc_scale, mhc_base, grad_out]


def get_init_inputs():
    return []
