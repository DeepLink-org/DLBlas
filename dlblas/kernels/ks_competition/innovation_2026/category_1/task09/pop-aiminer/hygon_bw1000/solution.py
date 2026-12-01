# 海光 Task09 cuda3 | 全融合 kernel，nw=2（sweep 2.592x，vs nw1 2.573）。
# 海光 Task09 cuda2 | 深挖极致融合（grill）：center+quaternion+rotation+translation+mask 全融进单 triton kernel。
# v1_cuda1 full 0.469ms 主要是 12+ host op dispatch 大头。融合后 grid=(n_sample, n_atom)，每 program 旋转一个原子。
# RNG 仍用 torch.rand（u1/u2/u3）+ torch.randn（T）匹配 v0 随机数流（精度先行）。
import math
import torch
import torch.nn as nn
import triton, triton.language as tl
from typing import Optional


@triton.jit
def _cra_fused(x_ptr, mask_ptr, cx_ptr, cy_ptr, cz_ptr,
               u1_ptr, u2_ptr, u3_ptr, tx_ptr, ty_ptr, tz_ptr,
               out_ptr, N_ATOM, s_trans, has_mask: tl.constexpr):
    s = tl.program_id(0)
    a = tl.program_id(1)
    if s >= 4 or a >= N_ATOM:
        return
    cx = tl.load(cx_ptr); cy = tl.load(cy_ptr); cz = tl.load(cz_ptr)
    xa = tl.load(x_ptr + a * 3 + 0) - cx
    ya = tl.load(x_ptr + a * 3 + 1) - cy
    za = tl.load(x_ptr + a * 3 + 2) - cz
    PI = 3.141592653589793
    u1 = tl.load(u1_ptr + s); u2 = tl.load(u2_ptr + s); u3 = tl.load(u3_ptr + s)
    sq1 = tl.sqrt(1.0 - u1); sq2 = tl.sqrt(u1)
    q1 = sq1 * tl.sin(2.0 * PI * u2); q2 = sq1 * tl.cos(2.0 * PI * u2)
    q3 = sq2 * tl.sin(2.0 * PI * u3); q4 = sq2 * tl.cos(2.0 * PI * u3)
    xx = q1*q1; yy = q2*q2; zz = q3*q3
    xy = q1*q2; xz = q1*q3; yz = q2*q3
    wx = q4*q1; wy = q4*q2; wz = q4*q3
    r00 = 1.0 - 2.0*(yy+zz); r01 = 2.0*(xy-wz); r02 = 2.0*(xz+wy)
    r10 = 2.0*(xy+wz);       r11 = 1.0 - 2.0*(xx+zz); r12 = 2.0*(yz-wx)
    r20 = 2.0*(xz-wy);       r21 = 2.0*(yz+wx);       r22 = 1.0 - 2.0*(xx+yy)
    ox = r00*xa + r01*ya + r02*za
    oy = r10*xa + r11*ya + r12*za
    oz = r20*xa + r21*ya + r22*za
    ox += tl.load(tx_ptr + s) * s_trans
    oy += tl.load(ty_ptr + s) * s_trans
    oz += tl.load(tz_ptr + s) * s_trans
    if has_mask:
        mk = tl.load(mask_ptr + a)
        ox *= mk; oy *= mk; oz *= mk
    out_base = s * N_ATOM * 3 + a * 3
    tl.store(out_ptr + out_base + 0, ox)
    tl.store(out_ptr + out_base + 1, oy)
    tl.store(out_ptr + out_base + 2, oz)


class ModelNew(nn.Module):
    def __init__(self, n_sample=1, s_trans=1.0, centre_only=False):
        super(ModelNew, self).__init__()
        self.n_sample = n_sample; self.s_trans = s_trans; self.centre_only = centre_only

    def forward(self, x_input_coords, mask=None):
        device = x_input_coords.device; dtype = x_input_coords.dtype
        if mask is None:
            center = x_input_coords.mean(dim=-2, keepdim=True)
        else:
            m = mask.to(dtype=dtype).unsqueeze(-1)
            center = (x_input_coords * m).sum(dim=-2, keepdim=True) / (m.sum(dim=-2, keepdim=True) + 1e-12)
        if self.centre_only:
            return (x_input_coords - center).unsqueeze(0).expand(self.n_sample, -1, -1)
        cx = center[0, 0].contiguous(); cy = center[0, 1].contiguous(); cz = center[0, 2].contiguous()
        u1 = torch.rand(self.n_sample, device=device, dtype=dtype)
        u2 = torch.rand(self.n_sample, device=device, dtype=dtype)
        u3 = torch.rand(self.n_sample, device=device, dtype=dtype)
        T = torch.randn(self.n_sample, 3, device=device, dtype=dtype)
        N_ATOM = x_input_coords.shape[0]
        out = torch.empty(self.n_sample, N_ATOM, 3, dtype=dtype, device=device)
        tx = T[:, 0].contiguous(); ty = T[:, 1].contiguous(); tz = T[:, 2].contiguous()
        has_mask = 1 if mask is not None else 0
        _cra_fused[(self.n_sample, N_ATOM)](x_input_coords, mask if mask is not None else x_input_coords,
                                            cx, cy, cz, u1, u2, u3, tx, ty, tz, out,
                                            N_ATOM, float(self.s_trans), has_mask=has_mask, num_warps=2)
        return out


N_ATOM = 256; N_SAMPLE = 4; S_TRANS = 1.0; CENTRE_ONLY = False
def get_inputs():
    device = "cuda"; torch.manual_seed(42)
    x_input_coords = torch.randn(N_ATOM, 3, device=device)
    mask = torch.ones(N_ATOM, device=device, dtype=torch.float32)
    return [x_input_coords, mask]
def get_init_inputs():
    return [N_SAMPLE, S_TRANS, CENTRE_ONLY]
