import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _hc_split_sinkhorn_kernel(
    mixes_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    HC: tl.constexpr,
    M3: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs4 = tl.arange(0, HC)
    ri = offs4[:, None]
    ci = offs4[None, :]

    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    mix_base = mixes_ptr + pid * M3
    mix_pre = tl.load(mix_base + 0 + offs4)
    mix_post = tl.load(mix_base + HC + offs4)
    comb_off = 2 * HC + ri * HC + ci
    mix_comb = tl.load(mix_base + comb_off)

    base_pre = tl.load(base_ptr + 0 + offs4)
    base_post = tl.load(base_ptr + HC + offs4)
    base_comb = tl.load(base_ptr + comb_off)

    pre = tl.sigmoid(mix_pre * s0 + base_pre) + EPS
    post = tl.sigmoid(mix_post * s1 + base_post) * 2.0
    comb = mix_comb * s2 + base_comb

    mx = tl.max(comb, axis=1)
    comb = tl.exp(comb - mx[:, None])
    rs = tl.sum(comb, axis=1)
    comb = comb / rs[:, None] + EPS
    cs = tl.sum(comb, axis=0)
    comb = comb / (cs[None, :] + EPS)
    for _ in tl.static_range(ITERS - 1):
        rs = tl.sum(comb, axis=1)
        comb = comb / (rs[:, None] + EPS)
        cs = tl.sum(comb, axis=0)
        comb = comb / (cs[None, :] + EPS)

    tl.store(pre_ptr + pid * HC + offs4, pre)
    tl.store(post_ptr + pid * HC + offs4, post)
    tl.store(comb_ptr + pid * HC * HC + ri * HC + ci, comb)


class Model(nn.Module):
    def __init__(self, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps
        self._pre = None
        self._post = None
        self._comb = None

    def forward(self, mixes, hc_scale, hc_base):
        B, S, M3 = mixes.shape
        hc = self.hc_mult
        BS = B * S
        if self._pre is None or self._pre.shape != (B, S, hc):
            self._pre = torch.empty((B, S, hc), dtype=torch.float32, device=mixes.device)
            self._post = torch.empty((B, S, hc), dtype=torch.float32, device=mixes.device)
            self._comb = torch.empty((B, S, hc, hc), dtype=torch.float32, device=mixes.device)
        pre = self._pre
        post = self._post
        comb = self._comb
        _hc_split_sinkhorn_kernel[(BS,)](
            mixes,
            hc_scale,
            hc_base,
            pre,
            post,
            comb,
            HC=hc,
            M3=M3,
            ITERS=self.sinkhorn_iters,
            EPS=self.eps,
            num_warps=4,
        )
        return pre, post, comb


class ModelNew(Model):
    pass


def get_inputs():
    mixes = torch.randn(2, 8, 24, dtype=torch.float32, device='cuda')
    hc_scale = torch.randn(3, dtype=torch.float32, device='cuda')
    hc_base = torch.randn(24, dtype=torch.float32, device='cuda')
    return [mixes, hc_scale, hc_base]


def get_init_inputs():
    return [4, 20, 1e-6]
