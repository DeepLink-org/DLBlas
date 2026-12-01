# 海光 Task07-mhc_post cuda1 | 移植摩尔 musa2，num_warps 8→4（DCU sweep 微优 ~3%）。
# 摩尔 Task07 iter2 | L3: num_stages=1（sweep 最优 0.176ms vs 默认 0.185ms）。BLOCK_H=2048/nw8 保持。
import torch, torch.nn as nn
import triton, triton.language as tl

@triton.jit
def _mhc_kernel(x_ptr, res_ptr, post_ptr, comb_ptr, out_ptr, ab, H, M: tl.constexpr, BLOCK_H: tl.constexpr):
    pid_ab = tl.program_id(0); pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H); mask_h = offs_h < H
    mn = tl.arange(0, M)
    comb = tl.load(comb_ptr + pid_ab * M * M + mn[:, None] * M + mn[None, :]).to(tl.float32)
    res = tl.load(res_ptr + pid_ab * M * H + mn[:, None] * H + offs_h[None, :], mask=mask_h[None, :], other=0.0).to(tl.float32)
    xv = tl.load(x_ptr + pid_ab * H + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    post = tl.load(post_ptr + pid_ab * M + mn).to(tl.float32)
    term2 = tl.sum(comb[:, :, None] * res[:, None, :], axis=0)
    out = xv[None, :] * post[:, None] + term2
    tl.store(out_ptr + pid_ab * M * H + mn[:, None] * H + offs_h[None, :], out.to(tl.bfloat16), mask=mask_h[None, :])

class ModelNew(nn.Module):
    def __init__(self): super(ModelNew, self).__init__()
    def forward(self, x, residual, post_layer_mix, comb_res_mix):
        a, b, h = x.shape; m = post_layer_mix.shape[-2]; ab = a * b
        x_flat = x.reshape(ab, h); res_flat = residual.reshape(ab, m, h)
        post_flat = post_layer_mix.reshape(ab, m); comb_flat = comb_res_mix.reshape(ab, m, m)
        out = torch.empty(ab, m, h, dtype=torch.bfloat16, device=x.device)
        _mhc_kernel[(ab, triton.cdiv(h, 2048))](x_flat, res_flat, post_flat, comb_flat, out, ab, h, M=m, BLOCK_H=2048, num_warps=4, num_stages=1)
        return out.view(a, b, m, h)
def get_inputs():
    n0,n1,h,mm=2,4096,1280,4
    return [torch.randn((n0,n1,h),dtype=torch.bfloat16,device="cuda"), torch.randn((n0,n1,mm,h),dtype=torch.bfloat16,device="cuda"),
            torch.randn((n0,n1,mm,1),dtype=torch.float32,device="cuda"), torch.randn((n0,n1,mm,mm),dtype=torch.float32,device="cuda")]
def get_init_inputs(): return []
