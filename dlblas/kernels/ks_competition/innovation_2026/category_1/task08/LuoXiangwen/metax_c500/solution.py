import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_sinkhorn_kernel(
    x_ptr,            # [N, MIX_HC]
    base_ptr,         # [MIX_HC]
    scale_ptr,        # [3]
    pre_ptr,          # [N, HC]
    post_ptr,         # [N, HC]
    comb_ptr,         # [N, HC, HC]
    N,                # number of samples = b * s
    MIX_HC,           # = (2 + HC) * HC
    eps,              # epsilon
    HC: tl.constexpr,        # head count (compile-time constant)
    ITERS: tl.constexpr      # sinkhorn_iters (compile-time constant)
):
    pid = tl.program_id(0)
    if pid >= N:
        return

    # load scales
    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    # pointers/indices
    row_x_ptr = x_ptr + pid * MIX_HC
    pre_row_ptr = pre_ptr + pid * HC
    post_row_ptr = post_ptr + pid * HC
    comb_row0_ptr = comb_ptr + pid * HC * HC

    idx = tl.arange(0, HC)

    # pre = sigmoid(x0 * s0 + base0) + eps
    x0 = tl.load(row_x_ptr + idx)
    b0 = tl.load(base_ptr + idx)
    pre_vals = tl.sigmoid(x0 * s0 + b0) + eps
    tl.store(pre_row_ptr + idx, pre_vals)

    # post = 2 * sigmoid(x1 * s1 + base1)
    x1 = tl.load(row_x_ptr + HC + idx)
    b1 = tl.load(base_ptr + HC + idx)
    post_vals = 2.0 * tl.sigmoid(x1 * s1 + b1)
    tl.store(post_row_ptr + idx, post_vals)

    # Build comb from raw: raw = x[:, 2*HC:2*HC + HC*HC]
    off2 = 2 * HC
    base_raw_ptr = base_ptr + off2
    row_raw_ptr = row_x_ptr + off2

    # First: stable exp per row, normalize rows, add eps; accumulate col sums
    col_sums = tl.zeros([HC], dtype=tl.float32)
    for r in tl.static_range(0, HC):
        raw_r = tl.load(row_raw_ptr + r * HC + idx)
        base_r = tl.load(base_raw_ptr + r * HC + idx)
        val = raw_r * s2 + base_r
        row_max = tl.max(val, axis=0)
        v = tl.exp(val - row_max)
        row_sum = tl.sum(v, axis=0)
        inv_row_sum = 1.0 / row_sum
        vn = v * inv_row_sum
        vn = vn + eps  # add eps after row-normalization (matches reference)
        col_sums += vn
        tl.store(comb_row0_ptr + r * HC + idx, vn)

    # Column normalization: divide by (col_sums + eps)
    col_inv = 1.0 / (col_sums + eps)
    for r in tl.static_range(0, HC):
        ptr = comb_row0_ptr + r * HC + idx
        vals = tl.load(ptr)
        vals = vals * col_inv
        tl.store(ptr, vals)

    # Remaining Sinkhorn iterations: alternate row/col normalization with eps in denominator
    for _ in tl.static_range(0, ITERS - 1):
        # Row normalization: comb = comb / (row_sum + eps)
        for r in tl.static_range(0, HC):
            ptr = comb_row0_ptr + r * HC + idx
            vals = tl.load(ptr)
            row_sum = tl.sum(vals, axis=0)
            inv = 1.0 / (row_sum + eps)
            vals = vals * inv
            tl.store(ptr, vals)
        # Column normalization: comb = comb / (col_sum + eps)
        col_sums2 = tl.zeros([HC], dtype=tl.float32)
        for r in tl.static_range(0, HC):
            vals = tl.load(comb_row0_ptr + r * HC + idx)
            col_sums2 += vals
        col_inv2 = 1.0 / (col_sums2 + eps)
        for r in tl.static_range(0, HC):
            ptr = comb_row0_ptr + r * HC + idx
            vals = tl.load(ptr)
            vals = vals * col_inv2
            tl.store(ptr, vals)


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

        # Prepare inputs (float32 on the same device)
        x = mixes.reshape(-1, mix_hc).to(dtype=torch.float32).contiguous()
        base = hc_base.to(dtype=torch.float32, device=x.device).contiguous()
        scale = hc_scale.to(dtype=torch.float32, device=x.device).contiguous()

        N = x.shape[0]

        # Allocate outputs
        pre = torch.empty((N, hc), dtype=torch.float32, device=x.device)
        post = torch.empty((N, hc), dtype=torch.float32, device=x.device)
        comb = torch.empty((N, hc, hc), dtype=torch.float32, device=x.device)

        # Launch fused kernel
        grid = (N,)
        fused_sinkhorn_kernel[grid](
            x, base, scale, pre, post, comb,
            N, mix_hc, eps,
            HC=hc, ITERS=self.sinkhorn_iters,
            num_warps=1
        )

        return pre.view(b, s, hc), post.view(b, s, hc), comb.view(b, s, hc, hc)


class ModelNew(Model):
    pass


def get_init_inputs():
    return [4, 20, 1e-6]


def get_inputs():
    hc = 4
    mix_hc = (2 + hc) * hc
    torch.manual_seed(0)
    mixes = torch.randn(2, 8, mix_hc, dtype=torch.float32)
    hc_scale = torch.tensor([0.5, 0.25, 1.0], dtype=torch.float32)
    hc_base = torch.randn(mix_hc, dtype=torch.float32) * 0.1
    return [mixes, hc_scale, hc_base]


if __name__ == "__main__":
    torch.manual_seed(42)
    model = Model(*get_init_inputs()).eval()
    inputs = [t.cuda() if torch.is_tensor(t) else t for t in get_inputs()] \
        if torch.cuda.is_available() else get_inputs()
    with torch.no_grad():
        pre, post, comb = model(*inputs)
    print(pre.shape)   # [2, 8, 4]
    print(post.shape)  # [2, 8, 4]
    print(comb.shape)  # [2, 8, 4, 4]
