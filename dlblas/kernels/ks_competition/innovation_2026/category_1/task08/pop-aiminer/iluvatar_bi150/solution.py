# 天数 Task08 fused1: 昇腾全融合 sinkhorn 直移（当前环境 loop+reduce 探针已通过，老 corex bug 不在）。
import torch, torch.nn as nn
import triton, triton.language as tl
from typing import Tuple

@triton.jit
def _sinkhorn_fused(x_ptr, base_ptr, scale_ptr, eps,
                    pre_ptr, post_ptr, comb_ptr,
                    nrows, HC: tl.constexpr, ITERS: tl.constexpr):
    row = tl.program_id(0)
    if row >= nrows: return
    bidx = tl.arange(0, HC)
    ROW_W = 2 * HC + HC * HC
    scale0 = tl.load(scale_ptr + 0); scale1 = tl.load(scale_ptr + 1); scale2 = tl.load(scale_ptr + 2)
    xpre = tl.load(x_ptr + row * ROW_W + 0 * HC + bidx).to(tl.float32)
    bpre = tl.load(base_ptr + 0 * HC + bidx).to(tl.float32)
    sig0 = tl.sigmoid(xpre * scale0 + bpre)
    tl.store(pre_ptr + row * HC + bidx, sig0 + eps)
    xpost = tl.load(x_ptr + row * ROW_W + 1 * HC + bidx).to(tl.float32)
    bpost = tl.load(base_ptr + 1 * HC + bidx).to(tl.float32)
    tl.store(post_ptr + row * HC + bidx, 2.0 * tl.sigmoid(xpost * scale1 + bpost))
    ri = tl.arange(0, HC); ci = tl.arange(0, HC)
    off = 2 * HC + ri[:, None] * HC + ci[None, :]
    xcomb = tl.load(x_ptr + row * ROW_W + off).to(tl.float32)
    bcomb = tl.load(base_ptr + off).to(tl.float32)
    comb = xcomb * scale2 + bcomb
    rmax = tl.max(comb, axis=1)
    comb = tl.exp(comb - rmax[:, None])
    rsum = tl.sum(comb, axis=1)
    comb = comb / (rsum[:, None] + eps)
    csum = tl.sum(comb, axis=0)
    comb = comb / (csum[None, :] + eps)
    for _ in tl.range(ITERS - 1):
        rsum = tl.sum(comb, axis=1)
        comb = comb / (rsum[:, None] + eps)
        csum = tl.sum(comb, axis=0)
        comb = comb / (csum[None, :] + eps)
    tl.store(comb_ptr + row * HC * HC + ri[:, None] * HC + ci[None, :], comb)

class ModelNew(nn.Module):
    def __init__(self, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        super().__init__(); self.hc_mult=hc_mult; self.sinkhorn_iters=sinkhorn_iters; self.eps=eps
    def forward(self, mixes, hc_scale, hc_base):
        b, s, mix_hc = mixes.shape; hc = self.hc_mult
        x = mixes.reshape(-1, mix_hc)
        nrows = x.shape[0]
        pre = torch.empty(nrows, hc, dtype=torch.float32, device=x.device)
        post = torch.empty(nrows, hc, dtype=torch.float32, device=x.device)
        comb = torch.empty(nrows, hc * hc, dtype=torch.float32, device=x.device)
        _sinkhorn_fused[(nrows,)](x, hc_base, hc_scale, self.eps, pre, post, comb, nrows, HC=hc, ITERS=self.sinkhorn_iters, num_warps=2)
        return pre.view(b, s, hc), post.view(b, s, hc), comb.view(b, s, hc, hc)
def get_init_inputs(): return [4,20,1e-6]
def get_inputs():
    hc=4; mix_hc=(2+hc)*hc; torch.manual_seed(0)
    return [torch.randn(2,8,mix_hc,dtype=torch.float32,device="cuda"), torch.tensor([0.5,0.25,1.0],dtype=torch.float32,device="cuda"),
            torch.randn(mix_hc,dtype=torch.float32,device="cuda")*0.1]
