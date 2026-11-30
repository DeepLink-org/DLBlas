import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit  # enable fast math for better performance
def fused_sinkhorn_kernel(
    x_ptr,            # *f32 [M, MIX_HC]
    base_ptr,         # *f32 [MIX_HC]
    scale_ptr,        # *f32 [3]
    pre_ptr,          # *f32 [M, HC]
    post_ptr,         # *f32 [M, HC]
    comb_ptr,         # *f32 [M, HC, HC]
    M,                # int
    MIX_HC,           # int
    EPS,              # f32
    SINKHORN_ITERS: tl.constexpr,
    HC: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    # Base offsets
    row_off = pid * MIX_HC
    row_x_ptr = x_ptr + row_off

    # Load scales (reuse across computations)
    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    # Offsets for HC elements
    offs_h = tl.arange(0, HC)

    # pre = sigmoid(x[:HC] * s0 + base[:HC]) + eps
    x_pre = tl.load(row_x_ptr + offs_h)
    b_pre = tl.load(base_ptr + offs_h)
    z_pre = x_pre * s0 + b_pre
    pre = 1.0 / (1.0 + tl.exp(-z_pre))
    pre = pre + EPS
    tl.store(pre_ptr + pid * HC + offs_h, pre)

    # post = 2 * sigmoid(x[HC:2HC] * s1 + base[HC:2HC])
    x_post = tl.load(row_x_ptr + HC + offs_h)
    b_post = tl.load(base_ptr + HC + offs_h)
    z_post = x_post * s1 + b_post
    post = 1.0 / (1.0 + tl.exp(-z_post))
    post = post * 2.0
    tl.store(post_ptr + pid * HC + offs_h, post)

    # comb raw = x[2HC:2HC+HC*HC] * s2 + base[...] -> shape [HC, HC]
    offs_i = tl.arange(0, HC)
    offs_j = tl.arange(0, HC)
    ij = offs_i[:, None] * HC + offs_j[None, :]
    raw_ptr = row_x_ptr + 2 * HC
    base_mat_ptr = base_ptr + 2 * HC
    x_comb = tl.load(raw_ptr + ij)
    b_comb = tl.load(base_mat_ptr + ij)
    comb = x_comb * s2 + b_comb

    # Stable row-wise exp: subtract row-wise max then exp
    row_max = tl.max(comb, axis=1)  # [HC]
    comb = tl.exp(comb - row_max[:, None])

    # Initial normalization: row then column
    row_sum = tl.sum(comb, axis=1)  # [HC]
    comb = comb * (1.0 / row_sum)[:, None]
    comb = comb + EPS
    col_sum = tl.sum(comb, axis=0)  # [HC]
    comb = comb * (1.0 / (col_sum + EPS))[None, :]

    # Further Sinkhorn iterations (unrolled at compile time)
    for _ in tl.static_range(0, SINKHORN_ITERS - 1):
        row_sum = tl.sum(comb, axis=1)
        comb = comb * (1.0 / (row_sum + EPS))[:, None]
        col_sum = tl.sum(comb, axis=0)
        comb = comb * (1.0 / (col_sum + EPS))[None, :]

    # Store comb
    tl.store(comb_ptr + pid * (HC * HC) + ij, comb)


class Model(nn.Module):
    def __init__(self, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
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

        # Prepare inputs as float32
        x = mixes.reshape(-1, mix_hc).to(dtype=torch.float32)
        base = hc_base.to(dtype=torch.float32)
        # Output tensors
        M = x.shape[0]
        pre = torch.empty((M, hc), dtype=torch.float32, device=x.device)
        post = torch.empty((M, hc), dtype=torch.float32, device=x.device)
        comb = torch.empty((M, hc, hc), dtype=torch.float32, device=x.device)

        grid = (M,)
        fused_sinkhorn_kernel[grid](
            x, base, hc_scale,
            pre, post, comb,
            M, mix_hc, eps,
            SINKHORN_ITERS=self.sinkhorn_iters,
            HC=hc,
            num_warps=1,
            num_stages=1,
        )

        return pre.view(b, s, hc), post.view(b, s, hc), comb.view(b, s, hc, hc)


class ModelNew(Model):
    pass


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
