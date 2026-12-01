import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_pre_post_sinkhorn_kernel(
    mixes_ptr,           # *f32 [N, MIX_HC]
    hc_scale_ptr,        # *f32 [3]
    hc_base_ptr,         # *f32 [MIX_HC]
    pre_out_ptr,         # *f32 [N, HC]
    post_out_ptr,        # *f32 [N, HC]
    comb_out_ptr,        # *f32 [N, HC, HC]
    N,                   # int: number of samples (b*s)
    MIX_HC,              # int: (2 + HC) * HC
    EPS,                 # f32
    HC: tl.constexpr,    # compile-time constant
    SINK_ITERS: tl.constexpr,  # compile-time constant
):
    pid = tl.program_id(axis=0)
    if pid >= N:
        return

    # Offsets and masks
    offs_h = tl.arange(0, HC)
    mask_h = offs_h < HC

    # Load scales once per program
    s0 = tl.load(hc_scale_ptr + 0)
    s1 = tl.load(hc_scale_ptr + 1)
    s2 = tl.load(hc_scale_ptr + 2)

    # Row base pointers
    x_row_ptr = mixes_ptr + pid * MIX_HC
    pre_out_row_ptr = pre_out_ptr + pid * HC
    post_out_row_ptr = post_out_ptr + pid * HC
    comb_out_row_ptr = comb_out_ptr + pid * (HC * HC)

    # Load base vectors
    base0 = tl.load(hc_base_ptr + offs_h, mask=mask_h, other=0.0)
    base1 = tl.load(hc_base_ptr + HC + offs_h, mask=mask_h, other=0.0)

    # Compute pre = sigmoid(x0*s0 + base0) + eps
    x0 = tl.load(x_row_ptr + offs_h, mask=mask_h, other=0.0)
    z0 = x0 * s0 + base0
    pre = 1.0 / (1.0 + tl.exp(-z0))
    pre = pre + EPS
    tl.store(pre_out_row_ptr + offs_h, pre, mask=mask_h)

    # Compute post = 2 * sigmoid(x1*s1 + base1)
    x1 = tl.load(x_row_ptr + HC + offs_h, mask=mask_h, other=0.0)
    z1 = x1 * s1 + base1
    post = 1.0 / (1.0 + tl.exp(-z1))
    post = post * 2.0
    tl.store(post_out_row_ptr + offs_h, post, mask=mask_h)

    # Prepare indices for 2D [HC, HC]
    rows = tl.arange(0, HC)[:, None]
    cols = tl.arange(0, HC)[None, :]
    lin = rows * HC + cols
    mask_2d = (rows < HC) & (cols < HC)

    # Load raw and base2 for comb; compute comb = raw*s2 + base2
    raw_mat = tl.load(x_row_ptr + 2 * HC + lin, mask=mask_2d, other=0.0)
    base2_mat = tl.load(hc_base_ptr + 2 * HC + lin, mask=mask_2d, other=0.0)
    comb = raw_mat * s2 + base2_mat

    # Stable row-wise exp via subtracting row max
    row_max = tl.max(comb, axis=1)  # [HC]
    comb = tl.exp(comb - row_max[:, None])

    # Initial row normalization: comb = comb / row_sum + eps
    row_sum = tl.sum(comb, axis=1)  # [HC]
    inv_row_sum = 1.0 / row_sum
    comb = comb * inv_row_sum[:, None]
    comb = comb + EPS

    # Initial column normalization: comb = comb / (col_sum + eps)
    col_sum = tl.sum(comb, axis=0)  # [HC]
    inv_col_sum = 1.0 / (col_sum + EPS)
    comb = comb * inv_col_sum[None, :]

    # Remaining Sinkhorn iterations (unrolled at compile-time)
    for _ in tl.static_range(SINK_ITERS - 1):
        # Row normalization with eps in denominator
        row_sum = tl.sum(comb, axis=1)
        inv_row_sum = 1.0 / (row_sum + EPS)
        comb = comb * inv_row_sum[:, None]
        # Column normalization with eps in denominator
        col_sum = tl.sum(comb, axis=0)
        inv_col_sum = 1.0 / (col_sum + EPS)
        comb = comb * inv_col_sum[None, :]

    # Store comb to output
    tl.store(comb_out_row_ptr + lin, comb, mask=mask_2d)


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

        device = x.device
        N = x.shape[0]

        # Ensure contiguous memory layout
        x_c = x.contiguous()
        base_c = base.contiguous().to(device=device)
        hc_scale_c = hc_scale.to(dtype=torch.float32, device=device).contiguous()

        # Allocate outputs
        pre_out = torch.empty((N, hc), dtype=torch.float32, device=device)
        post_out = torch.empty((N, hc), dtype=torch.float32, device=device)
        comb_out = torch.empty((N, hc, hc), dtype=torch.float32, device=device)

        grid = (N,)
        fused_pre_post_sinkhorn_kernel[grid](
            x_c, hc_scale_c, base_c,
            pre_out, post_out, comb_out,
            N, mix_hc, eps,
            HC=hc, SINK_ITERS=self.sinkhorn_iters,
            num_warps=1, num_stages=1
        )

        pre = pre_out
        post = post_out
        comb = comb_out
        return pre.view(b, s, hc), post.view(b, s, hc), comb.view(b, s, hc, hc)


class ModelNew(Model):
    pass


def get_init_inputs():
    return [4, 20, 1e-6]


def get_inputs():
    hc = 4
    mix_hc = (2 + hc) * hc
    torch.manual_seed(0)
    device = "cuda"
    mixes = torch.randn(2, 8, mix_hc, dtype=torch.float32, device=device)
    hc_scale = torch.tensor([0.5, 0.25, 1.0], dtype=torch.float32, device=device)
    hc_base = torch.randn(mix_hc, dtype=torch.float32, device=device) * 0.1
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
