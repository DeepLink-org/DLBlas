# 昆仑芯 Task10 v1_klx4 | 两 kernel：
# K1 纯 elementwise gi+gz（BLOCK=1024 无 reduce 快路径）
# K2 grid=1 + tl.static_range 分块累积 5 个标量（klx 已验证安全模式）
# 单 kernel 合并版会运行时 "Failed to tune buffer size"，暂不合并
import torch, torch.nn as nn
import triton, triton.language as tl


@triton.jit
def _bwd_ew(x_ptr, go_ptr, b_ptr, s_ptr, gi_ptr, gz_ptr,
            C: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    c = idx % C
    x = tl.load(x_ptr + idx)
    go = tl.load(go_ptr + idx)
    s = tl.load(s_ptr)
    b = tl.load(b_ptr + c)
    sig = 1.0 / (1.0 + tl.exp(-(x * s + b)))
    gz = go * (sig - sig * sig)
    tl.store(gz_ptr + idx, gz)
    tl.store(gi_ptr + idx, gz * s)


@triton.jit
def _bwd_reduce(x_ptr, gz_ptr, gmb_ptr, gms_ptr,
                N: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0; am = 0.0
    for i in tl.static_range(N // BLOCK):
        idx = i * BLOCK + tl.arange(0, BLOCK)
        c = idx % C
        gz = tl.load(gz_ptr + idx)
        x = tl.load(x_ptr + idx)
        a0 += tl.sum(tl.where(c == 0, gz, 0.0), axis=0)
        a1 += tl.sum(tl.where(c == 1, gz, 0.0), axis=0)
        a2 += tl.sum(tl.where(c == 2, gz, 0.0), axis=0)
        a3 += tl.sum(tl.where(c == 3, gz, 0.0), axis=0)
        am += tl.sum(gz * x, axis=0)
    tl.store(gmb_ptr + 0, a0)
    tl.store(gmb_ptr + 1, a1)
    tl.store(gmb_ptr + 2, a2)
    tl.store(gmb_ptr + 3, a3)
    tl.store(gms_ptr, am)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, input_mix, mhc_scale, mhc_base, grad_out):
        n0, n1, C = input_mix.shape
        N = n0 * n1 * C
        gi = torch.empty_like(input_mix)
        gz = torch.empty(N, dtype=torch.float32, device=input_mix.device)
        gmb = torch.empty(C, dtype=torch.float32, device=input_mix.device)
        gms = torch.empty(1, dtype=torch.float32, device=input_mix.device)
        _bwd_ew[(N // 1024,)](
            input_mix.reshape(N), grad_out.reshape(N),
            mhc_base, mhc_scale, gi.reshape(N), gz,
            C=C, BLOCK=1024, num_warps=4)
        _bwd_reduce[(1,)](input_mix.reshape(N), gz, gmb, gms,
                          N=N, C=C, BLOCK=256, num_warps=4)
        return gi, gms, gmb


def get_inputs():
    b0, b1, mm = 2, 1024, 4
    input_mix = torch.randn(b0, b1, mm, dtype=torch.float32, device="cuda")
    mhc_scale = torch.randn(1, dtype=torch.float32, device="cuda")
    mhc_base = torch.randn(mm, dtype=torch.float32, device="cuda")
    grad_out = torch.randn(b0, b1, mm, dtype=torch.float32, device="cuda")
    return [input_mix, mhc_scale, mhc_base, grad_out]


def get_init_inputs():
    return []
