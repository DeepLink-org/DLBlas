# 昆仑芯 Task09 v1_klx1 | 摩尔 quat→R 思路 + 全融合单 kernel（grid=1，static_range 4 样本）：
# host 只做：center（masked mean）+ RNG（u1,u2,u3 rand、T randn，顺序与 v0 一致保证随机流对齐）
# kernel：quaternion→R → (x-center)·R + T → ×mask 一次算完（(N_ATOM,3) tile，列平面法）
import math
import torch
import torch.nn as nn
import triton, triton.language as tl
from typing import Optional


@triton.jit
def _cra_fused(x_ptr, mask_ptr, u1_ptr, u2_ptr, u3_ptr, t_ptr, ctr_ptr, out_ptr,
               NATOM: tl.constexpr, NS: tl.constexpr):
    rows = tl.arange(0, NATOM)
    cols = tl.arange(0, 3)
    m = tl.load(mask_ptr + rows)
    xc = tl.load(x_ptr + rows[:, None] * 3 + cols[None, :])
    cvec = tl.load(ctr_ptr + cols)
    xcen = xc - cvec[None, :]
    # 分量平面（NATOM,3），mask 出 xj_k = xcen 第 k 列
    xj0 = tl.where(cols[None, :] == 0, xcen, 0.0)
    xj1 = tl.where(cols[None, :] == 1, xcen, 0.0)
    xj2 = tl.where(cols[None, :] == 2, xcen, 0.0)
    PI = 3.141592653589793
    for n in tl.static_range(NS):
        u1 = tl.load(u1_ptr + n); u2 = tl.load(u2_ptr + n); u3 = tl.load(u3_ptr + n)
        sq1 = tl.sqrt(1.0 - u1); sq2 = tl.sqrt(u1)
        q1 = sq1 * tl.sin(2.0 * PI * u2); q2 = sq1 * tl.cos(2.0 * PI * u2)
        q3 = sq2 * tl.sin(2.0 * PI * u3); q4 = sq2 * tl.cos(2.0 * PI * u3)
        xx = q1 * q1; yy = q2 * q2; zz = q3 * q3
        xy = q1 * q2; xz = q1 * q3; yz = q2 * q3
        wx = q4 * q1; wy = q4 * q2; wz = q4 * q3
        r00 = 1.0 - 2.0 * (yy + zz); r01 = 2.0 * (xy - wz); r02 = 2.0 * (xz + wy)
        r10 = 2.0 * (xy + wz); r11 = 1.0 - 2.0 * (xx + zz); r12 = 2.0 * (yz - wx)
        r20 = 2.0 * (xz - wy); r21 = 2.0 * (yz + wx); r22 = 1.0 - 2.0 * (xx + yy)
        o0v = tl.sum(r00 * xj0 + r01 * xj1 + r02 * xj2, axis=1)
        o1v = tl.sum(r10 * xj0 + r11 * xj1 + r12 * xj2, axis=1)
        o2v = tl.sum(r20 * xj0 + r21 * xj1 + r22 * xj2, axis=1)
        t0 = tl.load(t_ptr + n * 3 + 0); t1 = tl.load(t_ptr + n * 3 + 1); t2 = tl.load(t_ptr + n * 3 + 2)
        tvec = tl.where(cols[None, :] == 0, t0, tl.where(cols[None, :] == 1, t1, t2))
        o = tl.where(cols[None, :] == 0, o0v[:, None],
                     tl.where(cols[None, :] == 1, o1v[:, None], o2v[:, None]))
        o = (o + tvec) * m[:, None]
        tl.store(out_ptr + (n * NATOM + rows[:, None]) * 3 + cols[None, :], o)


class ModelNew(nn.Module):
    def __init__(self, n_sample=1, s_trans=1.0, centre_only=False):
        super(ModelNew, self).__init__()
        self.n_sample = n_sample; self.s_trans = s_trans; self.centre_only = centre_only

    def forward(self, x_input_coords, mask=None):
        device = x_input_coords.device; dtype = x_input_coords.dtype
        if mask is None:
            center = x_input_coords.mean(dim=-2, keepdim=True)
        else:
            mm_ = mask.to(dtype=dtype).unsqueeze(-1)
            center = (x_input_coords * mm_).sum(dim=-2, keepdim=True) / (mm_.sum(dim=-2, keepdim=True) + 1e-12)
        if self.centre_only:
            return (x_input_coords - center).unsqueeze(0).expand(self.n_sample, -1, -1).contiguous()
        u1 = torch.rand(self.n_sample, device=device, dtype=dtype)
        u2 = torch.rand(self.n_sample, device=device, dtype=dtype)
        u3 = torch.rand(self.n_sample, device=device, dtype=dtype)
        T = self.s_trans * torch.randn(self.n_sample, 3, device=device, dtype=dtype)
        out = torch.empty(self.n_sample, x_input_coords.shape[0], 3, dtype=dtype, device=device)
        _cra_fused[(1,)](x_input_coords, mask, u1, u2, u3, T, center.reshape(3), out,
                         NATOM=x_input_coords.shape[0], NS=self.n_sample, num_warps=4)
        return out


N_ATOM = 256; N_SAMPLE = 4; S_TRANS = 1.0; CENTRE_ONLY = False


def get_inputs():
    torch.manual_seed(42)
    return [torch.randn(N_ATOM, 3, device="cuda"),
            torch.ones(N_ATOM, device="cuda", dtype=torch.float32)]


def get_init_inputs():
    return [N_SAMPLE, S_TRANS, CENTRE_ONLY]
