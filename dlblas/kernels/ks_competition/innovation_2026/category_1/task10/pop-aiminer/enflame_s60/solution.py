# 燧原 Task10 gcu2 | gcu1 的 .t().contiguous() + 2-kernel 有开销（0.968x）。
# 改单 program 单 kernel：BLOCK_M=T=2048，无转置无原子无第二 kernel。
import torch, torch.nn as nn
import triton, triton.language as tl


@triton.jit
def _bwd_single(input_ptr, grad_out_ptr, base_ptr, scale_ptr,
                gi_ptr, gmb_ptr, gms_ptr,
                T, C: tl.constexpr, BLOCK_M: tl.constexpr):
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < T
    offs_c = tl.arange(0, C)
    mask_mc = mask_m[:, None]
    offs2d = offs_m[:, None] * C + offs_c[None, :]
    x = tl.load(input_ptr + offs2d, mask=mask_mc, other=0.0)
    go = tl.load(grad_out_ptr + offs2d, mask=mask_mc, other=0.0)
    s = tl.load(scale_ptr)
    b = tl.load(base_ptr + offs_c)
    z = x * s + b[None, :]
    sig = 1.0 / (1.0 + tl.exp(-z))
    gz = go * (sig - sig * sig)
    gi = gz * s
    tl.store(gi_ptr + offs2d, gi, mask=mask_mc)
    gz_masked = tl.where(mask_mc, gz, 0.0)
    gmb = tl.sum(gz_masked, axis=0)               # (C,)
    tl.store(gmb_ptr + offs_c, gmb)
    gzx_masked = tl.where(mask_mc, gz * x, 0.0)
    gms = tl.sum(gzx_masked, axis=None)            # scalar
    tl.store(gms_ptr, gms)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, input_mix, mhc_scale, mhc_base, grad_out):
        n0, n1, C = input_mix.shape
        T = n0 * n1
        x2d = input_mix.view(T, C)
        go2d = grad_out.view(T, C)
        gi = torch.empty_like(x2d)
        gmb = torch.empty(C, device=input_mix.device, dtype=torch.float32)
        gms = torch.empty(1, device=input_mix.device, dtype=torch.float32)
        _bwd_single[(1,)](x2d, go2d, mhc_base, mhc_scale, gi, gmb, gms,
                          T, C=C, BLOCK_M=triton.next_power_of_2(T), num_warps=1)
        return gi.view(n0, n1, C), gms.view(1), gmb.view(-1)


def get_inputs():
    b0, b1, mm = 2, 1024, 4
    input_mix = torch.randn(b0, b1, mm, dtype=torch.float32, device="cuda")
    mhc_scale = torch.randn(1, dtype=torch.float32, device="cuda")
    mhc_base = torch.randn(mm, dtype=torch.float32, device="cuda")
    grad_out = torch.randn(b0, b1, mm, dtype=torch.float32, device="cuda")
    return [input_mix, mhc_scale, mhc_base, grad_out]


def get_init_inputs():
    return []
