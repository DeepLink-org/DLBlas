import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _hc_split_sinkhorn_kernel(
    mixes_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    MIX_HC: tl.constexpr,
    HC: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    mix_base = row * MIX_HC

    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    hc_idx = tl.arange(0, HC)

    x_pre = tl.load(mixes_ptr + mix_base + hc_idx)
    base_pre = tl.load(base_ptr + hc_idx)
    pre = tl.sigmoid(x_pre * s0 + base_pre) + EPS

    x_post = tl.load(mixes_ptr + mix_base + HC + hc_idx)
    base_post = tl.load(base_ptr + HC + hc_idx)
    post = 2.0 * tl.sigmoid(x_post * s1 + base_post)

    r_idx = tl.arange(0, HC)
    c_idx = tl.arange(0, HC)
    two_hc = 2 * HC
    raw_off = mix_base + two_hc + r_idx[:, None] * HC + c_idx[None, :]
    raw = tl.load(mixes_ptr + raw_off)
    base_comb_off = two_hc + r_idx[:, None] * HC + c_idx[None, :]
    base_comb = tl.load(base_ptr + base_comb_off)
    comb = raw * s2 + base_comb

    row_max = tl.max(comb, axis=1)
    comb = tl.exp(comb - row_max[:, None])

    row_sum = tl.sum(comb, axis=1)
    comb = comb / row_sum[:, None] + EPS

    col_sum = tl.sum(comb, axis=0)
    comb = comb / (col_sum[None, :] + EPS)

    for _ in tl.range(ITERS - 1):
        row_sum = tl.sum(comb, axis=1)
        comb = comb / (row_sum[:, None] + EPS)
        col_sum = tl.sum(comb, axis=0)
        comb = comb / (col_sum[None, :] + EPS)

    tl.store(pre_ptr + row * HC + hc_idx, pre)
    tl.store(post_ptr + row * HC + hc_idx, post)
    comb_out_off = row * HC * HC + r_idx[:, None] * HC + c_idx[None, :]
    tl.store(comb_ptr + comb_out_off, comb)

def hc_split_sinkhorn_triton(mixes, hc_scale, hc_base, hc, sinkhorn_iters, eps):
    b, s, mix_hc = mixes.shape
    x = mixes.reshape(-1, mix_hc).to(dtype=torch.float32).contiguous()
    scale = hc_scale.to(dtype=torch.float32).contiguous()
    base = hc_base.to(dtype=torch.float32).contiguous()

    pre = torch.empty((b * s, hc), dtype=torch.float32, device=mixes.device)
    post = torch.empty((b * s, hc), dtype=torch.float32, device=mixes.device)
    comb = torch.empty((b * s, hc, hc), dtype=torch.float32, device=mixes.device)

    grid = (b * s,)
    _hc_split_sinkhorn_kernel[grid](
        x, scale, base, pre, post, comb,
        MIX_HC=mix_hc,
        HC=hc,
        ITERS=sinkhorn_iters,
        EPS=eps,
        num_warps=4,
    )
    return pre.view(b, s, hc), post.view(b, s, hc), comb.view(b, s, hc, hc)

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
        return hc_split_sinkhorn_triton(mixes, hc_scale, hc_base, hc, self.sinkhorn_iters, eps)

class ModelNew(Model):
    pass

def get_init_inputs():
    return [4, 20, 1e-6]

def get_inputs():
    hc = 4
    mix_hc = (2 + hc) * hc
    torch.manual_seed(0)
    mixes = torch.randn(2, 8, mix_hc, dtype=torch.float32, device="npu")
    hc_scale = torch.tensor([0.5, 0.25, 1.0], dtype=torch.float32, device="npu")
    hc_base = torch.randn(mix_hc, dtype=torch.float32, device="npu") * 0.1
    return [mixes, hc_scale, hc_base]

if __name__ == "__main__":
    torch.manual_seed(42)
    model = Model(*get_init_inputs()).eval().npu()
    inputs = [t.npu() if torch.is_tensor(t) else t for t in get_inputs()]
    with torch.no_grad():
        pre, post, comb = model(*inputs)
    print(pre.shape)
    print(post.shape)
    print(comb.shape)
