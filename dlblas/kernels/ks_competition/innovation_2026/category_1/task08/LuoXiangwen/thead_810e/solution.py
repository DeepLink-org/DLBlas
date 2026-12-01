import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sinkhorn_fwd(
    Mixes, Scale, Base,
    Pre, Post, Comb,
    HC: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    MIX_HC: tl.constexpr = (2 + HC) * HC

    s0 = tl.load(Scale + 0)
    s1 = tl.load(Scale + 1)
    s2 = tl.load(Scale + 2)

    r = tl.arange(0, HC)
    rr = r[:, None]
    cc = r[None, :]

    base_pre = tl.load(Base + r)
    base_post = tl.load(Base + HC + r)
    base_comb = tl.load(Base + 2 * HC + rr * HC + cc)

    x_pre = tl.load(Mixes + pid * MIX_HC + r)
    x_post = tl.load(Mixes + pid * MIX_HC + HC + r)
    x_raw = tl.load(Mixes + pid * MIX_HC + 2 * HC + rr * HC + cc)

    pre = 1.0 / (1.0 + tl.exp(-(x_pre * s0 + base_pre))) + EPS
    post = 2.0 / (1.0 + tl.exp(-(x_post * s1 + base_post)))

    comb = x_raw * s2 + base_comb
    row_max = tl.max(comb, axis=1)
    comb = tl.exp(comb - row_max[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + EPS
    comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)

    for _ in range(SINKHORN_ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + EPS)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)

    tl.store(Pre + pid * HC + r, pre)
    tl.store(Post + pid * HC + r, post)
    tl.store(Comb + pid * HC * HC + rr * HC + cc, comb)


class Model(nn.Module):
    def __init__(self, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps
        self._key = None
        self._pre = None
        self._post = None
        self._comb = None

    def forward(self, mixes, hc_scale, hc_base):
        b, s, _ = mixes.shape
        hc = self.hc_mult
        n = b * s

        key = (n, hc, mixes.device)
        pre, post, comb = self._pre, self._post, self._comb
        if key != self._key:
            pre = torch.empty((n, hc), dtype=torch.float32, device=mixes.device)
            post = torch.empty((n, hc), dtype=torch.float32, device=mixes.device)
            comb = torch.empty((n, hc, hc), dtype=torch.float32, device=mixes.device)
            self._pre, self._post, self._comb = pre, post, comb
            self._key = key

        mixes = mixes.contiguous()

        _sinkhorn_fwd[(n,)](
            mixes, hc_scale, hc_base, pre, post, comb,
            HC=hc, SINKHORN_ITERS=self.sinkhorn_iters, EPS=self.eps,
            num_warps=1,
        )
        return pre.view(b, s, hc), post.view(b, s, hc), comb.view(b, s, hc, hc)


def get_init_inputs():
    return [4, 20, 1e-6]


class ModelNew(Model):
    pass


def get_inputs():
    hc = 4
    mix_hc = (2 + hc) * hc
    torch.manual_seed(0)
    mixes = torch.randn(2, 8, mix_hc, dtype=torch.float32)
    hc_scale = torch.tensor([0.5, 0.25, 1.0], dtype=torch.float32)
    hc_base = torch.randn(mix_hc, dtype=torch.float32) * 0.1
    return [mixes, hc_scale, hc_base]


if __name__ == "__main__":
    init_inputs = get_init_inputs()
    model = Model(*init_inputs).cuda().eval()
    inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in get_inputs()]
    with torch.no_grad():
        pre, post, comb = model(*inputs)
    print(pre.shape, post.shape, comb.shape)
