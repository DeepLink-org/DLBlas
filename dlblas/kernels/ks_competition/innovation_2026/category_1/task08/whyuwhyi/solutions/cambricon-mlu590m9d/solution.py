# Cambricon MLU590-M9D evaluation reference.
import torch
import torch.nn as nn
import torch_mlu
import triton
import triton.language as tl


@triton.jit
def fused_sinkhorn_kernel(
    mixes_ptr,        # *fp32, shape [N, M] flattened as [N*M]
    base_ptr,         # *fp32, shape [M]
    pre_out_ptr,      # *fp32, shape [N, HC]
    post_out_ptr,     # *fp32, shape [N, HC]
    comb_out_ptr,     # *fp32, shape [N, HC, HC]
    N_ROWS,           # int32
    s0,               # fp32
    s1,               # fp32
    s2,               # fp32
    eps,              # fp32
    HC: tl.constexpr,         # compile-time constant hc
    ITERS: tl.constexpr       # compile-time constant sinkhorn iterations
):
    pid = tl.program_id(axis=0)
    M = (2 + HC) * HC
    row_mask_scalar = pid < N_ROWS

    # Offsets for segments
    cols = tl.arange(0, HC)
    row_base = pid * M

    # Load base segments
    base_pre = tl.load(base_ptr + cols)
    base_post = tl.load(base_ptr + HC + cols)

    # pre segment: sigmoid(x[:hc] * s0 + base[:hc]) + eps
    pre_offs = row_base + cols
    x_pre = tl.load(mixes_ptr + pre_offs, mask=row_mask_scalar, other=0.0)
    pre_vals = tl.sigmoid(x_pre * s0 + base_pre) + eps
    pre_store_offs = pid * HC + cols
    tl.store(pre_out_ptr + pre_store_offs, pre_vals, mask=row_mask_scalar)

    # post segment: 2 * sigmoid(x[hc:2hc] * s1 + base[hc:2hc])
    post_offs = row_base + HC + cols
    x_post = tl.load(mixes_ptr + post_offs, mask=row_mask_scalar, other=0.0)
    post_vals = 2.0 * tl.sigmoid(x_post * s1 + base_post)
    post_store_offs = pid * HC + cols
    tl.store(post_out_ptr + post_store_offs, post_vals, mask=row_mask_scalar)

    # comb segment: raw.view(hc, hc) * s2 + base[2hc:2hc+hc*hc].view(hc,hc)
    rows = tl.arange(0, HC)
    comb_offs = row_base + 2 * HC + rows[:, None] * HC + cols[None, :]
    base_mat_offs = 2 * HC + rows[:, None] * HC + cols[None, :]
    raw_tile = tl.load(mixes_ptr + comb_offs, mask=row_mask_scalar, other=0.0)
    base_mat = tl.load(base_ptr + base_mat_offs)
    comb = raw_tile * s2 + base_mat

    # Stabilize by subtracting row-wise max, then exponentiate
    row_max = tl.max(comb, axis=1)  # shape [HC]
    comb = tl.exp(comb - row_max[:, None])

    # Initial row normalization: comb = comb / row_sum + eps
    row_sum = tl.sum(comb, axis=1)  # shape [HC]
    comb = comb / row_sum[:, None] + eps

    # Initial column normalization: comb = comb / (col_sum + eps)
    col_sum = tl.sum(comb, axis=0)  # shape [HC]
    comb = comb / (col_sum[None, :] + eps)

    # Remaining Sinkhorn iterations
    for _ in tl.static_range(ITERS - 1):
        # Row normalization: comb = comb / (row_sum + eps)
        row_sum = tl.sum(comb, axis=1)
        comb = comb / (row_sum[:, None] + eps)
        # Column normalization: comb = comb / (col_sum + eps)
        col_sum = tl.sum(comb, axis=0)
        comb = comb / (col_sum[None, :] + eps)

    # Store comb to output [N, HC, HC]
    comb_store_offs = pid * (HC * HC) + rows[:, None] * HC + cols[None, :]
    tl.store(comb_out_ptr + comb_store_offs, comb, mask=row_mask_scalar)


class ModelNew(nn.Module):
    def __init__(
        self,
        hc_mult: int = 4,
        sinkhorn_iters: int = 20,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps

    def forward(
        self,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, mix_hc = mixes.shape
        hc = self.hc_mult
        eps = self.eps
        expected = (2 + hc) * hc
        if mix_hc != expected:
            raise ValueError(f"expected mix dim {expected}, got {mix_hc}")

        # Prepare scalars and allocate outputs
        n_rows = b * s
        device = mixes.device
        dtype = torch.float32

        # Flatten to ensure contiguous 2D layout for the kernel
        x = mixes.reshape(-1, mix_hc).to(dtype=dtype)
        base = hc_base.to(dtype=dtype)

        pre_out = torch.empty((n_rows, hc), dtype=dtype, device=device)
        post_out = torch.empty((n_rows, hc), dtype=dtype, device=device)
        comb_out = torch.empty((n_rows, hc, hc), dtype=dtype, device=device)

        # Launch fused Triton kernel
        s0 = float(hc_scale[0].item())
        s1 = float(hc_scale[1].item())
        s2 = float(hc_scale[2].item())

        grid = (n_rows,)
        fused_sinkhorn_kernel[grid](
            x, base, pre_out, post_out, comb_out,
            n_rows, s0, s1, s2, eps,
            HC=hc, ITERS=self.sinkhorn_iters,
            num_warps=1, num_stages=1
        )

        return (
            pre_out.view(b, s, hc),
            post_out.view(b, s, hc),
            comb_out.view(b, s, hc, hc),
        )


def get_init_inputs():
    return [4, 20, 1e-6]


def get_inputs():
    hc = 4
    mix_hc = (2 + hc) * hc
    torch.manual_seed(0)
    mixes = torch.randn(
        2, 8, mix_hc, dtype=torch.float32, device="mlu"
    )
    hc_scale = torch.tensor(
        [0.5, 0.25, 1.0], dtype=torch.float32, device="mlu"
    )
    hc_base = (
        torch.randn(mix_hc, dtype=torch.float32, device="mlu") * 0.1
    )
    return [mixes, hc_scale, hc_base]