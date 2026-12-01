import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sinkhorn_kernel(
    x_ptr, base_ptr, scale_ptr,
    pre_ptr, post_ptr, comb_ptr,
    HC: tl.constexpr, SINKS: tl.constexpr, EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    MIX: tl.constexpr = 2 * HC + HC * HC
    r = tl.arange(0, HC)
    c = tl.arange(0, HC)
    x_off = pid * MIX

    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    # pre = sigmoid(x[:, :HC] * s0 + base[:HC]) + eps
    base0 = tl.load(base_ptr + r)
    pre = tl.sigmoid(tl.load(x_ptr + x_off + r) * s0 + base0) + EPS

    # post = 2 * sigmoid(x[:, HC:2HC] * s1 + base[HC:2HC])
    base1 = tl.load(base_ptr + HC + r)
    post = 2.0 * tl.sigmoid(tl.load(x_ptr + x_off + HC + r) * s1 + base1)

    # comb = x[:, 2HC:].view(HC, HC) * s2 + base[2HC:].view(HC, HC)
    comb_off = 2 * HC + tl.reshape(r, (HC, 1)) * HC + tl.reshape(c, (1, HC))
    comb_bias = tl.load(base_ptr + comb_off)
    comb = tl.load(x_ptr + x_off + comb_off) * s2 + comb_bias

    # initial (stabilized) row normalization
    row_max = tl.max(comb, axis=1)
    comb = tl.exp(comb - tl.reshape(row_max, (HC, 1)))
    row_sum = tl.sum(comb, axis=1)
    comb = comb / tl.reshape(row_sum, (HC, 1)) + EPS
    # first column normalization
    col_sum = tl.sum(comb, axis=0)
    comb = comb / (tl.reshape(col_sum, (1, HC)) + EPS)

    # remaining Sinkhorn iterations (row / column alternation)
    for _ in range(SINKS - 1):
        row_sum = tl.sum(comb, axis=1)
        comb = comb / (tl.reshape(row_sum, (HC, 1)) + EPS)
        col_sum = tl.sum(comb, axis=0)
        comb = comb / (tl.reshape(col_sum, (1, HC)) + EPS)

    flat = tl.arange(0, HC * HC)
    tl.store(pre_ptr + pid * HC + r, pre)
    tl.store(post_ptr + pid * HC + r, post)
    tl.store(comb_ptr + pid * HC * HC + flat, tl.reshape(comb, (HC * HC,)))


class Model(nn.Module):
    def __init__(self, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps

    def forward(self, mixes, hc_scale, hc_base):
        b, s, mix_hc = mixes.shape
        hc = self.hc_mult

        if not mixes.is_contiguous():
            mixes = mixes.contiguous()
        base = hc_base if hc_base.dtype == torch.float32 else hc_base.float()
        scale = hc_scale if hc_scale.dtype == torch.float32 else hc_scale.float()
        dev = mixes.device

        pre = torch.empty((b, s, hc), dtype=torch.float32, device=dev)
        post = torch.empty((b, s, hc), dtype=torch.float32, device=dev)
        comb = torch.empty((b, s, hc, hc), dtype=torch.float32, device=dev)

        _sinkhorn_kernel[(b * s,)](
            mixes, base, scale, pre, post, comb,
            HC=hc, SINKS=self.sinkhorn_iters, EPS=self.eps,
            num_warps=1,
        )
        return pre, post, comb


class ModelNew(Model):
    pass


def get_init_inputs():
    """Positional args for the module __init__: (hc_mult, sinkhorn_iters, eps)."""
    return [4, 20, 1e-6]


def get_inputs():
    """Positional args for forward: (mixes, hc_scale, hc_base)."""
    hc = 4
    mix_hc = (2 + hc) * hc
    torch.manual_seed(0)
    mixes = torch.randn(2, 8, mix_hc, dtype=torch.float32, device="cuda")
    hc_scale = torch.tensor([0.5, 0.25, 1.0], dtype=torch.float32, device="cuda")
    hc_base = torch.randn(mix_hc, dtype=torch.float32, device="cuda") * 0.1
    return [mixes, hc_scale, hc_base]


if __name__ == "__main__":
    model = ModelNew(*get_init_inputs()).cuda().eval()
    with torch.no_grad():
        out = model(*get_inputs())
    print([o.shape for o in out])
