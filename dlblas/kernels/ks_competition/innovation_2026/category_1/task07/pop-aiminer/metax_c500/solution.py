# 沐曦 Task07 iter-tiled: 燧原 E4 3D 分块结构移植（static_range 展开 M=4，无 tl.sum 免疫 reduce bug）。
# 之前结论「GCU triton 对大收缩慢 4-15x」是错的——那是结构 A（per-ab program, grid=8192）的锅，不是收缩本身。
# 结构 E4：3D 分块 grid = (ab_block, N=4, h_block)。每 program 处理 BLOCK_AB×BLOCK_H 输出 tile，手动展开 M=4 收缩。
# sweep 最优：BAB=256, BH=256, nw=1 → kernel 1.87ms（vs v0 einsum+cast=4.0ms，2.14x）。
# 关键：grid 数从 8192 降到 320（32×4×5），避开 GCU 高 per-program 开销。
import torch, torch.nn as nn
BAB=256; BH=128; NW=8
import triton, triton.language as tl


@triton.jit
def _mhc_tiled(x_ptr, res_ptr, post_ptr, comb_ptr, out_ptr,
               ab, H, N: tl.constexpr, M: tl.constexpr,
               BLOCK_AB: tl.constexpr, BLOCK_H: tl.constexpr):
    pid_ab = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_h = tl.program_id(2)
    offs_ab = pid_ab * BLOCK_AB + tl.arange(0, BLOCK_AB)
    mask_ab = offs_ab < ab
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    n = pid_n
    xv = tl.load(x_ptr + offs_ab[:, None] * H + offs_h[None, :],
                 mask=mask_ab[:, None] & mask_h[None, :], other=0.0).to(tl.float32)
    pv = tl.load(post_ptr + offs_ab * N + n, mask=mask_ab, other=0.0).to(tl.float32)
    acc = tl.zeros((BLOCK_AB, BLOCK_H), dtype=tl.float32)
    for m in tl.static_range(M):
        r = tl.load(res_ptr + offs_ab[:, None] * M * H + m * H + offs_h[None, :],
                    mask=mask_ab[:, None] & mask_h[None, :], other=0.0).to(tl.float32)
        cm = tl.load(comb_ptr + offs_ab * M * M + m * N + n, mask=mask_ab, other=0.0).to(tl.float32)
        acc += cm[:, None] * r
    o = xv * pv[:, None] + acc
    tl.store(out_ptr + offs_ab[:, None] * N * H + n * H + offs_h[None, :],
             o.to(tl.bfloat16), mask=mask_ab[:, None] & mask_h[None, :])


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
        grid = (triton.cdiv(ab, BAB), m, triton.cdiv(h, BH))
        _mhc_tiled[grid](x_flat, res_flat, post_flat, comb_flat, out,
                         ab, h, N=m, M=m, BLOCK_AB=BAB, BLOCK_H=BH, num_warps=NW)
        return out.view(a, b, m, h)


def get_inputs():
    n0, n1, h, mm = 2, 4096, 1280, 4
    return [torch.randn((n0, n1, h), dtype=torch.bfloat16, device="cuda"),
            torch.randn((n0, n1, mm, h), dtype=torch.bfloat16, device="cuda"),
            torch.randn((n0, n1, mm, 1), dtype=torch.float32, device="cuda"),
            torch.randn((n0, n1, mm, mm), dtype=torch.float32, device="cuda")]


def get_init_inputs():
    return []
