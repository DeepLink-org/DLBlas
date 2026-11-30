# 昆仑芯 Task07 v1_klx2 | grid=(ab,2) BLOCK_H=1024、系数标量直载（PASS 0.07x，正确性已验证）
# 系数方向：einsum 缩约 m → t_n = Σ_m comb[m*M+n]·res[m]（按列取）
import torch, torch.nn as nn
import triton, triton.language as tl


@triton.jit
def _mhc_fused(x_ptr, res_ptr, post_ptr, comb_ptr, out_ptr,
               H, BLOCK_H: tl.constexpr, M: tl.constexpr):
    pid_ab = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    ab_i = pid_ab
    cbase = comb_ptr + ab_i * M * M
    c00 = tl.load(cbase + 0).to(tl.float32); c01 = tl.load(cbase + 4).to(tl.float32)
    c02 = tl.load(cbase + 8).to(tl.float32); c03 = tl.load(cbase + 12).to(tl.float32)
    c10 = tl.load(cbase + 1).to(tl.float32); c11 = tl.load(cbase + 5).to(tl.float32)
    c12 = tl.load(cbase + 9).to(tl.float32); c13 = tl.load(cbase + 13).to(tl.float32)
    c20 = tl.load(cbase + 2).to(tl.float32); c21 = tl.load(cbase + 6).to(tl.float32)
    c22 = tl.load(cbase + 10).to(tl.float32); c23 = tl.load(cbase + 14).to(tl.float32)
    c30 = tl.load(cbase + 3).to(tl.float32); c31 = tl.load(cbase + 7).to(tl.float32)
    c32 = tl.load(cbase + 11).to(tl.float32); c33 = tl.load(cbase + 15).to(tl.float32)
    pbase = post_ptr + ab_i * M
    p0 = tl.load(pbase + 0).to(tl.float32); p1 = tl.load(pbase + 1).to(tl.float32)
    p2 = tl.load(pbase + 2).to(tl.float32); p3 = tl.load(pbase + 3).to(tl.float32)
    xv = tl.load(x_ptr + ab_i * H + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    res0 = tl.load(res_ptr + (ab_i * M + 0) * H + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    res1 = tl.load(res_ptr + (ab_i * M + 1) * H + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    res2 = tl.load(res_ptr + (ab_i * M + 2) * H + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    res3 = tl.load(res_ptr + (ab_i * M + 3) * H + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    t0 = c00 * res0 + c01 * res1 + c02 * res2 + c03 * res3
    t1 = c10 * res0 + c11 * res1 + c12 * res2 + c13 * res3
    t2 = c20 * res0 + c21 * res1 + c22 * res2 + c23 * res3
    t3 = c30 * res0 + c31 * res1 + c32 * res2 + c33 * res3
    tl.store(out_ptr + (ab_i * M + 0) * H + offs_h, (xv * p0 + t0).to(tl.bfloat16), mask=mask_h)
    tl.store(out_ptr + (ab_i * M + 1) * H + offs_h, (xv * p1 + t1).to(tl.bfloat16), mask=mask_h)
    tl.store(out_ptr + (ab_i * M + 2) * H + offs_h, (xv * p2 + t2).to(tl.bfloat16), mask=mask_h)
    tl.store(out_ptr + (ab_i * M + 3) * H + offs_h, (xv * p3 + t3).to(tl.bfloat16), mask=mask_h)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, residual, post_layer_mix, comb_res_mix):
        a, b, h = x.shape
        m = post_layer_mix.shape[-2]
        ab = a * b
        x_flat = x.reshape(ab, h)
        res_flat = residual.reshape(ab, m, h)
        post_flat = post_layer_mix.reshape(ab, m)
        comb_flat = comb_res_mix.reshape(ab, m, m)
        out = torch.empty(ab, m, h, dtype=torch.bfloat16, device=x.device)
        BLOCK_H = 1024
        _mhc_fused[(ab, triton.cdiv(h, BLOCK_H))](
            x_flat, res_flat, post_flat, comb_flat, out, h,
            BLOCK_H=BLOCK_H, M=m, num_warps=4)
        return out.view(a, b, m, h)


def get_inputs():
    n0, n1, h, mm = 2, 4096, 1280, 4
    return [torch.randn((n0, n1, h), dtype=torch.bfloat16, device="cuda"),
            torch.randn((n0, n1, mm, h), dtype=torch.bfloat16, device="cuda"),
            torch.randn((n0, n1, mm, 1), dtype=torch.float32, device="cuda"),
            torch.randn((n0, n1, mm, mm), dtype=torch.float32, device="cuda")]


def get_init_inputs():
    return []
