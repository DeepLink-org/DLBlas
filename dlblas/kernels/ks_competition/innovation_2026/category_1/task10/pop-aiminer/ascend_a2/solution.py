import torch, torch.nn as nn
import triton, triton.language as tl
# iter-atomic: BLOCK_M=128 atomic 单 kernel（micro-bench 最佳 0.0426ms ≈ torch）。
@triton.jit
def _atomic_bwd(input_ptr, grad_out_ptr, base_ptr, scale_ptr,
                gi_ptr, gmb_ptr, gms_ptr,
                T, C, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    row_off = pid*BLOCK_M + tl.arange(0, BLOCK_M)
    col_off = tl.arange(0, BLOCK_C)
    mask_r = row_off < T; mask_c = col_off < C
    offs = row_off[:,None]*C + col_off[None,:]
    m = mask_r[:,None]&mask_c[None,:]
    x = tl.load(input_ptr+offs, mask=m, other=0.0)
    go = tl.load(grad_out_ptr+offs, mask=m, other=0.0)
    s = tl.load(scale_ptr); b = tl.load(base_ptr+col_off, mask=mask_c, other=0.0)
    z = x*s + b[None,:]; sig = 1.0/(1.0+tl.exp(-z))
    gz = go*(sig - sig*sig); gi = gz*s
    tl.store(gi_ptr+offs, gi, mask=m)
    tl.atomic_add(gmb_ptr+col_off, tl.sum(gz,axis=0), mask=mask_c)
    tl.atomic_add(gms_ptr, tl.sum(gz*x,axis=None))

class ModelNew(nn.Module):
    def __init__(self): super(ModelNew, self).__init__()
    def forward(self, input_mix, mhc_scale, mhc_base, grad_out):
        n0,n1,C = input_mix.shape; T = n0*n1
        x2d = input_mix.contiguous().view(T, C); go2d = grad_out.contiguous().view(T, C)
        gi2d = torch.empty_like(x2d)
        gmb = torch.zeros(C, device=input_mix.device, dtype=torch.float32)
        gms = torch.zeros(1, device=input_mix.device, dtype=torch.float32)
        BLOCK_M = 128
        _atomic_bwd[(triton.cdiv(T, BLOCK_M),)](x2d, go2d, mhc_base.contiguous(), mhc_scale.contiguous(),
                                                 gi2d, gmb, gms, T, C, BLOCK_M=BLOCK_M, BLOCK_C=C)
        return gi2d.view(n0,n1,C), gms.view(1), gmb.view(-1)
def get_inputs():
    b0, b1, mm = 2, 1024, 4
    input_mix = torch.randn(b0, b1, mm, dtype=torch.float32, device="npu")
    mhc_scale = torch.randn(1, dtype=torch.float32, device="npu")
    mhc_base = torch.randn(mm, dtype=torch.float32, device="npu")
    grad_out = torch.randn(b0, b1, mm, dtype=torch.float32, device="npu")
    return [input_mix, mhc_scale, mhc_base, grad_out]
def get_init_inputs(): return []
