import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sinkhorn_fwd(
    mixes_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    HC: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
    EPS: tl.constexpr,
):
    MIX: tl.constexpr = 2 * HC + HC * HC
    pid = tl.program_id(0)

    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    j = tl.arange(0, HC)
    row_base = pid * MIX

    x_pre = tl.load(mixes_ptr + row_base + j)
    b_pre = tl.load(base_ptr + j)
    pre = tl.sigmoid(x_pre * s0 + b_pre) + EPS
    tl.store(pre_ptr + pid * HC + j, pre)

    x_post = tl.load(mixes_ptr + row_base + HC + j)
    b_post = tl.load(base_ptr + HC + j)
    post = 2.0 * tl.sigmoid(x_post * s1 + b_post)
    tl.store(post_ptr + pid * HC + j, post)

    r = tl.arange(0, HC)[:, None]
    c = tl.arange(0, HC)[None, :]
    raw = tl.load(mixes_ptr + row_base + 2 * HC + r * HC + c)
    b_comb = tl.load(base_ptr + 2 * HC + r * HC + c)
    comb = raw * s2 + b_comb

    row_max = tl.max(comb, axis=1)
    comb = tl.exp(comb - row_max[:, None])
    row_sum = tl.sum(comb, axis=1)
    comb = comb / row_sum[:, None] + EPS
    col_sum = tl.sum(comb, axis=0)
    comb = comb / (col_sum[None, :] + EPS)

    for _ in range(SINKHORN_ITERS - 1):
        row_sum = tl.sum(comb, axis=1)
        comb = comb / (row_sum[:, None] + EPS)
        col_sum = tl.sum(comb, axis=0)
        comb = comb / (col_sum[None, :] + EPS)

    tl.store(comb_ptr + pid * HC * HC + r * HC + c, comb)


class ModelNew(nn.Module):
    def __init__(self, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps
        self._pre = None
        self._post = None
        self._comb = None

    def forward(self, mixes, hc_scale, hc_base):
        b, s, mix_hc = mixes.shape
        hc = self.hc_mult
        eps = self.eps
        expected = (2 + hc) * hc
        if mix_hc != expected:
            raise ValueError(f"expected mix dim {expected}, got {mix_hc}")
        n = b * s

        pre = self._pre
        if pre is None or pre.numel() != n * hc or pre.device != mixes.device:
            pre = torch.empty((b, s, hc), dtype=torch.float32, device=mixes.device)
            post = torch.empty((b, s, hc), dtype=torch.float32, device=mixes.device)
            comb = torch.empty((b, s, hc, hc), dtype=torch.float32, device=mixes.device)
            self._pre, self._post, self._comb = pre, post, comb
        else:
            post, comb = self._post, self._comb

        _sinkhorn_fwd[(n,)](
            mixes, hc_scale, hc_base, pre, post, comb,
            HC=hc, SINKHORN_ITERS=self.sinkhorn_iters, EPS=eps, num_warps=1,
        )
        return pre, post, comb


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
