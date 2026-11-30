import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sinkhorn_scalar_kernel(
    mixes_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    HC: tl.constexpr,
    MIX_HC: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    mix_base = mixes_ptr + pid * MIX_HC

    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    c00 = tl.load(mix_base + 2 * HC + 0) * s2 + tl.load(base_ptr + 2 * HC + 0)
    c01 = tl.load(mix_base + 2 * HC + 1) * s2 + tl.load(base_ptr + 2 * HC + 1)
    c02 = tl.load(mix_base + 2 * HC + 2) * s2 + tl.load(base_ptr + 2 * HC + 2)
    c03 = tl.load(mix_base + 2 * HC + 3) * s2 + tl.load(base_ptr + 2 * HC + 3)
    c10 = tl.load(mix_base + 2 * HC + 4) * s2 + tl.load(base_ptr + 2 * HC + 4)
    c11 = tl.load(mix_base + 2 * HC + 5) * s2 + tl.load(base_ptr + 2 * HC + 5)
    c12 = tl.load(mix_base + 2 * HC + 6) * s2 + tl.load(base_ptr + 2 * HC + 6)
    c13 = tl.load(mix_base + 2 * HC + 7) * s2 + tl.load(base_ptr + 2 * HC + 7)
    c20 = tl.load(mix_base + 2 * HC + 8) * s2 + tl.load(base_ptr + 2 * HC + 8)
    c21 = tl.load(mix_base + 2 * HC + 9) * s2 + tl.load(base_ptr + 2 * HC + 9)
    c22 = tl.load(mix_base + 2 * HC + 10) * s2 + tl.load(base_ptr + 2 * HC + 10)
    c23 = tl.load(mix_base + 2 * HC + 11) * s2 + tl.load(base_ptr + 2 * HC + 11)
    c30 = tl.load(mix_base + 2 * HC + 12) * s2 + tl.load(base_ptr + 2 * HC + 12)
    c31 = tl.load(mix_base + 2 * HC + 13) * s2 + tl.load(base_ptr + 2 * HC + 13)
    c32 = tl.load(mix_base + 2 * HC + 14) * s2 + tl.load(base_ptr + 2 * HC + 14)
    c33 = tl.load(mix_base + 2 * HC + 15) * s2 + tl.load(base_ptr + 2 * HC + 15)

    r0 = tl.maximum(tl.maximum(c00, c01), tl.maximum(c02, c03))
    r1 = tl.maximum(tl.maximum(c10, c11), tl.maximum(c12, c13))
    r2 = tl.maximum(tl.maximum(c20, c21), tl.maximum(c22, c23))
    r3 = tl.maximum(tl.maximum(c30, c31), tl.maximum(c32, c33))

    c00 = tl.exp(c00 - r0)
    c01 = tl.exp(c01 - r0)
    c02 = tl.exp(c02 - r0)
    c03 = tl.exp(c03 - r0)
    c10 = tl.exp(c10 - r1)
    c11 = tl.exp(c11 - r1)
    c12 = tl.exp(c12 - r1)
    c13 = tl.exp(c13 - r1)
    c20 = tl.exp(c20 - r2)
    c21 = tl.exp(c21 - r2)
    c22 = tl.exp(c22 - r2)
    c23 = tl.exp(c23 - r2)
    c30 = tl.exp(c30 - r3)
    c31 = tl.exp(c31 - r3)
    c32 = tl.exp(c32 - r3)
    c33 = tl.exp(c33 - r3)

    rs0 = 1.0 / (c00 + c01 + c02 + c03)
    rs1 = 1.0 / (c10 + c11 + c12 + c13)
    rs2 = 1.0 / (c20 + c21 + c22 + c23)
    rs3 = 1.0 / (c30 + c31 + c32 + c33)
    c00 = c00 * rs0 + EPS
    c01 = c01 * rs0 + EPS
    c02 = c02 * rs0 + EPS
    c03 = c03 * rs0 + EPS
    c10 = c10 * rs1 + EPS
    c11 = c11 * rs1 + EPS
    c12 = c12 * rs1 + EPS
    c13 = c13 * rs1 + EPS
    c20 = c20 * rs2 + EPS
    c21 = c21 * rs2 + EPS
    c22 = c22 * rs2 + EPS
    c23 = c23 * rs2 + EPS
    c30 = c30 * rs3 + EPS
    c31 = c31 * rs3 + EPS
    c32 = c32 * rs3 + EPS
    c33 = c33 * rs3 + EPS

    for _ in range(ITERS):
        cs0 = 1.0 / (c00 + c10 + c20 + c30 + EPS)
        cs1 = 1.0 / (c01 + c11 + c21 + c31 + EPS)
        cs2 = 1.0 / (c02 + c12 + c22 + c32 + EPS)
        cs3 = 1.0 / (c03 + c13 + c23 + c33 + EPS)
        c00 = c00 * cs0
        c01 = c01 * cs1
        c02 = c02 * cs2
        c03 = c03 * cs3
        c10 = c10 * cs0
        c11 = c11 * cs1
        c12 = c12 * cs2
        c13 = c13 * cs3
        c20 = c20 * cs0
        c21 = c21 * cs1
        c22 = c22 * cs2
        c23 = c23 * cs3
        c30 = c30 * cs0
        c31 = c31 * cs1
        c32 = c32 * cs2
        c33 = c33 * cs3

        rs0 = 1.0 / (c00 + c01 + c02 + c03 + EPS)
        rs1 = 1.0 / (c10 + c11 + c12 + c13 + EPS)
        rs2 = 1.0 / (c20 + c21 + c22 + c23 + EPS)
        rs3 = 1.0 / (c30 + c31 + c32 + c33 + EPS)
        c00 = c00 * rs0
        c01 = c01 * rs0
        c02 = c02 * rs0
        c03 = c03 * rs0
        c10 = c10 * rs1
        c11 = c11 * rs1
        c12 = c12 * rs1
        c13 = c13 * rs1
        c20 = c20 * rs2
        c21 = c21 * rs2
        c22 = c22 * rs2
        c23 = c23 * rs2
        c30 = c30 * rs3
        c31 = c31 * rs3
        c32 = c32 * rs3
        c33 = c33 * rs3

    p0 = 1.0 / (1.0 + tl.exp(-(tl.load(mix_base + 0) * s0 + tl.load(base_ptr + 0)))) + EPS
    p1 = 1.0 / (1.0 + tl.exp(-(tl.load(mix_base + 1) * s0 + tl.load(base_ptr + 1)))) + EPS
    p2 = 1.0 / (1.0 + tl.exp(-(tl.load(mix_base + 2) * s0 + tl.load(base_ptr + 2)))) + EPS
    p3 = 1.0 / (1.0 + tl.exp(-(tl.load(mix_base + 3) * s0 + tl.load(base_ptr + 3)))) + EPS
    q0 = 2.0 / (1.0 + tl.exp(-(tl.load(mix_base + HC + 0) * s1 + tl.load(base_ptr + HC + 0))))
    q1 = 2.0 / (1.0 + tl.exp(-(tl.load(mix_base + HC + 1) * s1 + tl.load(base_ptr + HC + 1))))
    q2 = 2.0 / (1.0 + tl.exp(-(tl.load(mix_base + HC + 2) * s1 + tl.load(base_ptr + HC + 2))))
    q3 = 2.0 / (1.0 + tl.exp(-(tl.load(mix_base + HC + 3) * s1 + tl.load(base_ptr + HC + 3))))

    out_base = pid * (HC * HC)
    tl.store(pre_ptr + pid * HC + 0, p0)
    tl.store(pre_ptr + pid * HC + 1, p1)
    tl.store(pre_ptr + pid * HC + 2, p2)
    tl.store(pre_ptr + pid * HC + 3, p3)
    tl.store(post_ptr + pid * HC + 0, q0)
    tl.store(post_ptr + pid * HC + 1, q1)
    tl.store(post_ptr + pid * HC + 2, q2)
    tl.store(post_ptr + pid * HC + 3, q3)
    tl.store(comb_ptr + out_base + 0, c00)
    tl.store(comb_ptr + out_base + 1, c01)
    tl.store(comb_ptr + out_base + 2, c02)
    tl.store(comb_ptr + out_base + 3, c03)
    tl.store(comb_ptr + out_base + 4, c10)
    tl.store(comb_ptr + out_base + 5, c11)
    tl.store(comb_ptr + out_base + 6, c12)
    tl.store(comb_ptr + out_base + 7, c13)
    tl.store(comb_ptr + out_base + 8, c20)
    tl.store(comb_ptr + out_base + 9, c21)
    tl.store(comb_ptr + out_base + 10, c22)
    tl.store(comb_ptr + out_base + 11, c23)
    tl.store(comb_ptr + out_base + 12, c30)
    tl.store(comb_ptr + out_base + 13, c31)
    tl.store(comb_ptr + out_base + 14, c32)
    tl.store(comb_ptr + out_base + 15, c33)


class Model(nn.Module):
    def __init__(self, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps

    def forward(self, mixes, hc_scale, hc_base):
        B, S, MIX_HC = mixes.shape
        hc = self.hc_mult
        BS = B * S
        mixes_c = mixes.contiguous()
        hc_scale_c = hc_scale.contiguous()
        hc_base_c = hc_base.contiguous()
        pre = torch.empty((B, S, hc), dtype=torch.float32, device=mixes.device)
        post = torch.empty((B, S, hc), dtype=torch.float32, device=mixes.device)
        comb = torch.empty((B, S, hc, hc), dtype=torch.float32, device=mixes.device)
        _sinkhorn_scalar_kernel[(BS,)](
            mixes_c,
            hc_scale_c,
            hc_base_c,
            pre,
            post,
            comb,
            HC=hc,
            MIX_HC=MIX_HC,
            ITERS=self.sinkhorn_iters - 1,
            EPS=self.eps,
            num_warps=4,
            num_stages=1,
        )
        return pre, post, comb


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
    model = ModelNew(*get_init_inputs()).cuda().eval()
    with torch.no_grad():
        pre, post, comb = model(*get_inputs())
    print(pre.shape, post.shape, comb.shape)
