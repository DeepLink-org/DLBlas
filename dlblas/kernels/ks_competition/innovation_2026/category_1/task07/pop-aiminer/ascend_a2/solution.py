import torch, torch.nn as nn
import triton, triton.language as tl
from typing import Tuple

# iter2: 去掉 custom_op wrapper（dispatch 开销 ~0.028ms），直接 forward 调 kernel
# iter2 同时扫 BLOCK_H（当前 256）。BLOCK_AB=32 保持（已知甜点）。

@triton.jit
def _mhc_fused(x_ptr, res_ptr, post_ptr, comb_ptr, out_ptr,
               ab, M: tl.constexpr, H, BLOCK_AB: tl.constexpr, BLOCK_H: tl.constexpr):
    pid_ab = tl.program_id(0)
    pid_h = tl.program_id(1)
    m_idx = tl.arange(0, M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    base_ab = pid_ab * BLOCK_AB
    offs_ab = base_ab + tl.arange(0, BLOCK_AB)
    mask_ab = offs_ab < ab
    for i in tl.range(BLOCK_AB):
        ab_i = base_ab + i
        if ab_i < ab:
            comb = tl.load(comb_ptr + ab_i * M * M + m_idx[:, None] * M + m_idx[None, :]).to(tl.float32)
            xvb = tl.load(x_ptr + ab_i * H + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            res_off = ab_i * M * H + m_idx[:, None] * H + offs_h[None, :]
            res = tl.load(res_ptr + res_off, mask=mask_h[None, :], other=0.0).to(tl.float32)
            term2 = tl.sum(comb[:, :, None] * res[:, None, :], axis=0)
            post = tl.load(post_ptr + ab_i * M + m_idx).to(tl.float32)
            out = xvb[None, :] * post[:, None] + term2
            out_off = ab_i * M * H + m_idx[:, None] * H + offs_h[None, :]
            tl.store(out_ptr + out_off, out.to(tl.bfloat16), mask=mask_h[None, :])


class ModelNew(nn.Module):
    def __init__(self): super(ModelNew, self).__init__()
    def forward(self, x, residual, post_layer_mix, comb_res_mix):
        a, b, h = x.shape
        m = post_layer_mix.shape[-2]
        ab = a * b
        x_flat = x.reshape(ab, h)
        res_flat = residual.reshape(ab, m, h)
        post_flat = post_layer_mix.reshape(ab, m)
        comb_flat = comb_res_mix.reshape(ab, m, m)
        out = torch.empty(ab, m, h, dtype=torch.bfloat16, device=x.device)
        BLOCK_H = 640
        BLOCK_AB = 64
        grid_ab = triton.cdiv(ab, BLOCK_AB)
        _mhc_fused[(grid_ab, triton.cdiv(h, BLOCK_H))](x_flat, res_flat, post_flat, comb_flat, out, ab, M=m, H=h, BLOCK_AB=BLOCK_AB, BLOCK_H=BLOCK_H)
        return out.view(a, b, m, h)

def get_inputs():
    n0,n1,h,mm=2,4096,1280,4
    return [torch.randn((n0,n1,h),dtype=torch.bfloat16,device="npu"), torch.randn((n0,n1,mm,h),dtype=torch.bfloat16,device="npu"),
            torch.randn((n0,n1,mm,1),dtype=torch.float32,device="npu"), torch.randn((n0,n1,mm,mm),dtype=torch.float32,device="npu")]
def get_init_inputs(): return []
