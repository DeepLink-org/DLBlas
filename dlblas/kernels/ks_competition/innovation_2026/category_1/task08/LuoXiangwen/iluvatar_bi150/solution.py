import torch
import torch.nn as nn

import triton
import triton.language as tl


# Fused kernel: computes pre, post, and comb with Sinkhorn normalization for each sample.
@triton.jit
def fused_sinkhorn_kernel(
    x_ptr,            # *f32 [N, MIX_HC]
    base_ptr,         # *f32 [MIX_HC]
    scale_ptr,        # *f32 [3]
    pre_out_ptr,      # *f32 [N, H]
    post_out_ptr,     # *f32 [N, H]
    comb_out_ptr,     # *f32 [N, H, H]
    N,                # int32 number of samples (b*s)
    MIX_HC,           # int32 (2 + H) * H
    EPS,              # f32 eps
    H: tl.constexpr,  # int const: hc
    ITERS: tl.constexpr,  # int const: sinkhorn_iters
):
    pid = tl.program_id(0)
    # Each program handles one sample row; grid=(N,)

    # Per-sample base pointer into x
    row_off = pid * MIX_HC
    row_ptr = x_ptr + row_off

    # Load scales (s0, s1, s2)
    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    # PRE: sigmoid(x[:H] * s0 + base[:H]) + eps
    idx_h = tl.arange(0, H)
    x_pre = tl.load(row_ptr + idx_h)
    base_pre = tl.load(base_ptr + idx_h)
    z_pre = x_pre * s0 + base_pre
    pre_val = 1.0 / (1.0 + tl.exp(-z_pre)) + EPS
    tl.store(pre_out_ptr + pid * H + idx_h, pre_val)

    # POST: 2 * sigmoid(x[H:2H] * s1 + base[H:2H])
    x_post = tl.load(row_ptr + H + idx_h)
    base_post = tl.load(base_ptr + H + idx_h)
    z_post = x_post * s1 + base_post
    post_val = 2.0 * (1.0 / (1.0 + tl.exp(-z_post)))
    tl.store(post_out_ptr + pid * H + idx_h, post_val)

    # COMB init: raw.view(H, H) * s2 + base_mat
    ridx = tl.arange(0, H)[:, None]
    cidx = tl.arange(0, H)[None, :]
    offs_mat = ridx * H + cidx
    x_mat_ptr = row_ptr + 2 * H
    base_mat_ptr = base_ptr + 2 * H
    x_mat = tl.load(x_mat_ptr + offs_mat)
    base_mat = tl.load(base_mat_ptr + offs_mat)
    comb = x_mat * s2 + base_mat

    # Stable row-wise exponentiation
    row_max = tl.max(comb, axis=1)[:, None]
    comb = tl.exp(comb - row_max)

    # Initial row normalize (divide by row sum), then add eps to all elements
    row_sum = tl.sum(comb, axis=1)[:, None]
    inv_row_sum = 1.0 / row_sum
    comb = comb * inv_row_sum
    comb = comb + EPS

    # Initial column normalize: divide by (col sum + eps)
    col_sum = tl.sum(comb, axis=0)[None, :]
    inv_col_sum = 1.0 / (col_sum + EPS)
    comb = comb * inv_col_sum

    # Remaining Sinkhorn iterations: row then column normalization with eps in denominators
    for _ in range(ITERS - 1):
        row_den = tl.sum(comb, axis=1)[:, None] + EPS
        inv_row_den = 1.0 / row_den
        comb = comb * inv_row_den

        col_den = tl.sum(comb, axis=0)[None, :] + EPS
        inv_col_den = 1.0 / col_den
        comb = comb * inv_col_den

    # Store comb matrix
    out_base = comb_out_ptr + pid * (H * H)
    tl.store(out_base + offs_mat, comb)


class Model(nn.Module):
    def __init__(self, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps

    def forward(self, mixes, hc_scale, hc_base):
        b, s, mix_hc = mixes.shape
        hc = self.hc_mult
        eps = self.eps
        expected = (2 + hc) * hc
        if mix_hc != expected:
            raise ValueError(f"expected mix dim {expected}, got {mix_hc}")

        # Prepare inputs in float32
        x = mixes.reshape(-1, mix_hc).to(dtype=torch.float32)
        base = hc_base.to(dtype=torch.float32)
        n = x.shape[0]

        # Move small scale tensor to device/dtype
        scale = hc_scale.to(dtype=torch.float32, device=x.device)
        base = base.to(device=x.device)

        # Allocate outputs
        pre_out = torch.empty((n, hc), dtype=torch.float32, device=x.device)
        post_out = torch.empty((n, hc), dtype=torch.float32, device=x.device)
        comb_out = torch.empty((n, hc, hc), dtype=torch.float32, device=x.device)

        # Launch Triton kernel: one program per sample
        grid = (n,)
        fused_sinkhorn_kernel[grid](
            x, base, scale,
            pre_out, post_out, comb_out,
            n, mix_hc, eps,
            H=hc, ITERS=self.sinkhorn_iters,
            num_warps=1, num_stages=1,
        )

        return pre_out.view(b, s, hc), post_out.view(b, s, hc), comb_out.view(b, s, hc, hc)


class ModelNew(Model):
    pass


def get_init_inputs():
    return [4, 20, 1e-6]


def get_inputs():
    hc = 4
    mix_hc = (2 + hc) * hc
    torch.manual_seed(0)
    mixes = torch.randn(2, 8, mix_hc, dtype=torch.float32, device="cuda")
    hc_scale = torch.tensor([0.5, 0.25, 1.0], dtype=torch.float32, device="cuda")
    hc_base = torch.randn(mix_hc, dtype=torch.float32, device="cuda") * 0.1
    return [mixes, hc_scale, hc_base]


if __name__ == "__main__":
    torch.manual_seed(42)
    model = Model(*get_init_inputs()).eval().cuda()
    inputs = [t.cuda() if torch.is_tensor(t) else t for t in get_inputs()]
    with torch.no_grad():
        pre, post, comb = model(*inputs)
    print(pre.shape)
    print(post.shape)
    print(comb.shape)
