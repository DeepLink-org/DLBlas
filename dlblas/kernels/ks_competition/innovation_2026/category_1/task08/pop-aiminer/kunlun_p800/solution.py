# 昆仑芯 Task08 v1_klx4 | grid=nrows、16/24 宽向量单 kernel：
# 列和用 (idx % 4 == j) 掩码 reduce（免 gather 免 axis=0），行除数用区间掩码 where 组装
# 已验证：grid>1 + 宽度≥16 向量 + 1D 掩码 reduce 正确
import torch, torch.nn as nn
import triton, triton.language as tl


@triton.jit
def _sinkhorn_vec(x_ptr, base_ptr, scale_ptr, eps,
                  pre_ptr, post_ptr, comb_ptr,
                  HC: tl.constexpr, ITERS: tl.constexpr):
    row = tl.program_id(0)
    ROW_W = 2 * HC + HC * HC
    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)
    tl.store(pre_ptr + row * 4 + 0, 1.0 / (1.0 + tl.exp(-(tl.load(x_ptr + row * ROW_W + 0) * s0 + tl.load(base_ptr + 0)))) + eps)
    tl.store(pre_ptr + row * 4 + 1, 1.0 / (1.0 + tl.exp(-(tl.load(x_ptr + row * ROW_W + 1) * s0 + tl.load(base_ptr + 1)))) + eps)
    tl.store(pre_ptr + row * 4 + 2, 1.0 / (1.0 + tl.exp(-(tl.load(x_ptr + row * ROW_W + 2) * s0 + tl.load(base_ptr + 2)))) + eps)
    tl.store(pre_ptr + row * 4 + 3, 1.0 / (1.0 + tl.exp(-(tl.load(x_ptr + row * ROW_W + 3) * s0 + tl.load(base_ptr + 3)))) + eps)
    tl.store(post_ptr + row * 4 + 0, 2.0 / (1.0 + tl.exp(-(tl.load(x_ptr + row * ROW_W + 4) * s1 + tl.load(base_ptr + 4)))))
    tl.store(post_ptr + row * 4 + 1, 2.0 / (1.0 + tl.exp(-(tl.load(x_ptr + row * ROW_W + 5) * s1 + tl.load(base_ptr + 5)))))
    tl.store(post_ptr + row * 4 + 2, 2.0 / (1.0 + tl.exp(-(tl.load(x_ptr + row * ROW_W + 6) * s1 + tl.load(base_ptr + 6)))))
    tl.store(post_ptr + row * 4 + 3, 2.0 / (1.0 + tl.exp(-(tl.load(x_ptr + row * ROW_W + 7) * s1 + tl.load(base_ptr + 7)))))
    # comb 向量（16 宽）
    ci = tl.arange(0, 32)
    cm = ci < 16
    y = tl.exp((tl.load(x_ptr + row * ROW_W + 8 + ci, mask=cm, other=0.0).to(tl.float32) * s2
               + tl.load(base_ptr + 8 + ci, mask=cm, other=0.0).to(tl.float32)) * cm.to(tl.float32))
    cf = ci + 0.0
    m_r0 = (cf < 4.0).to(tl.float32)
    m_r1 = ((cf >= 4.0) & (cf < 8.0)).to(tl.float32)
    m_r2 = ((cf >= 8.0) & (cf < 12.0)).to(tl.float32)
    m_r3 = ((cf >= 12.0) & (cf < 16.0)).to(tl.float32)
    m_c0 = (ci % 4 == 0).to(tl.float32)
    m_c1 = (ci % 4 == 1).to(tl.float32)
    m_c2 = (ci % 4 == 2).to(tl.float32)
    m_c3 = (ci % 4 == 3).to(tl.float32)
    # 首轮：行 y/s + eps；列 y/(c+eps)
    sr0 = tl.sum(y * m_r0, axis=0); sr1 = tl.sum(y * m_r1, axis=0)
    sr2 = tl.sum(y * m_r2, axis=0); sr3 = tl.sum(y * m_r3, axis=0)
    d = tl.where(m_r0 > 0.0, sr0, tl.where(m_r1 > 0.0, sr1, tl.where(m_r2 > 0.0, sr2, sr3)))
    y = y / d + eps
    sc0 = tl.sum(y * m_c0, axis=0); sc1 = tl.sum(y * m_c1, axis=0)
    sc2 = tl.sum(y * m_c2, axis=0); sc3 = tl.sum(y * m_c3, axis=0)
    dc = tl.where(m_c0 > 0.0, sc0, tl.where(m_c1 > 0.0, sc1, tl.where(m_c2 > 0.0, sc2, sc3)))
    y = y / (dc + eps)
    for _ in tl.static_range(ITERS - 1):
        sr0 = tl.sum(y * m_r0, axis=0) + eps; sr1 = tl.sum(y * m_r1, axis=0) + eps
        sr2 = tl.sum(y * m_r2, axis=0) + eps; sr3 = tl.sum(y * m_r3, axis=0) + eps
        d = tl.where(m_r0 > 0.0, sr0, tl.where(m_r1 > 0.0, sr1, tl.where(m_r2 > 0.0, sr2, sr3)))
        y = y / d
        sc0 = tl.sum(y * m_c0, axis=0) + eps; sc1 = tl.sum(y * m_c1, axis=0) + eps
        sc2 = tl.sum(y * m_c2, axis=0) + eps; sc3 = tl.sum(y * m_c3, axis=0) + eps
        dc = tl.where(m_c0 > 0.0, sc0, tl.where(m_c1 > 0.0, sc1, tl.where(m_c2 > 0.0, sc2, sc3)))
        y = y / dc
    tl.store(comb_ptr + row * 16 + ci, y, mask=cm)


class ModelNew(nn.Module):
    def __init__(self, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        super(ModelNew, self).__init__()
        self.hc_mult = hc_mult; self.sinkhorn_iters = sinkhorn_iters; self.eps = eps

    def forward(self, mixes, hc_scale, hc_base):
        b, s, mix_hc = mixes.shape; hc = self.hc_mult
        x = mixes.reshape(-1, mix_hc)
        nrows = x.shape[0]
        pre = torch.empty(nrows, hc, dtype=torch.float32, device=x.device)
        post = torch.empty(nrows, hc, dtype=torch.float32, device=x.device)
        comb = torch.empty(nrows, hc * hc, dtype=torch.float32, device=x.device)
        _sinkhorn_vec[(nrows,)](x, hc_base, hc_scale, self.eps, pre, post, comb,
                                HC=hc, ITERS=self.sinkhorn_iters, num_warps=1)
        return pre.view(b, s, hc), post.view(b, s, hc), comb.view(b, s, hc, hc)


def get_init_inputs():
    return [4, 20, 1e-6]


def get_inputs():
    hc = 4; mix_hc = (2 + hc) * hc; torch.manual_seed(0)
    return [torch.randn(2, 8, mix_hc, dtype=torch.float32, device="cuda"),
            torch.tensor([0.5, 0.25, 1.0], dtype=torch.float32, device="cuda"),
            torch.randn(mix_hc, dtype=torch.float32, device="cuda") * 0.1]
