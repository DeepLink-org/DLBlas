# 沐曦 Task09 iter-quat1: 四元数→R 融合 kernel 回流（昇腾/摩尔同构）——quaternion→R 融合进 triton kernel（host ~20 个小 op → 1 kernel）。
# RNG 保持 torch.rand/randn 原设备原顺序（匹配 v0 随机流）。无 custom_op wrapper（省 0.028ms dispatch）。
import math, torch, torch.nn as nn
import triton, triton.language as tl
from typing import Optional

@triton.jit
def _quat_to_rot(u1_ptr, u2_ptr, u3_ptr, R_ptr, N: tl.constexpr):
    n = tl.program_id(0)
    if n >= N: return
    u1 = tl.load(u1_ptr + n); u2 = tl.load(u2_ptr + n); u3 = tl.load(u3_ptr + n)
    PI = 3.141592653589793
    sq1 = tl.sqrt(1.0 - u1); sq2 = tl.sqrt(u1)
    q1 = sq1 * tl.sin(2.0 * PI * u2); q2 = sq1 * tl.cos(2.0 * PI * u2)
    q3 = sq2 * tl.sin(2.0 * PI * u3); q4 = sq2 * tl.cos(2.0 * PI * u3)
    xx = q1*q1; yy = q2*q2; zz = q3*q3
    xy = q1*q2; xz = q1*q3; yz = q2*q3
    wx = q4*q1; wy = q4*q2; wz = q4*q3
    base = n * 9
    tl.store(R_ptr + base + 0, 1.0 - 2.0*(yy+zz)); tl.store(R_ptr + base + 1, 2.0*(xy-wz)); tl.store(R_ptr + base + 2, 2.0*(xz+wy))
    tl.store(R_ptr + base + 3, 2.0*(xy+wz)); tl.store(R_ptr + base + 4, 1.0 - 2.0*(xx+zz)); tl.store(R_ptr + base + 5, 2.0*(yz-wx))
    tl.store(R_ptr + base + 6, 2.0*(xz-wy)); tl.store(R_ptr + base + 7, 2.0*(yz+wx)); tl.store(R_ptr + base + 8, 1.0 - 2.0*(xx+yy))

class ModelNew(nn.Module):
    def __init__(self, n_sample=1, s_trans=1.0, centre_only=False):
        super().__init__()
        self.n_sample = n_sample; self.s_trans = s_trans; self.centre_only = centre_only
    def forward(self, x_input_coords, mask=None):
        device = x_input_coords.device; dtype = x_input_coords.dtype
        if mask is None:
            center = x_input_coords.mean(dim=-2, keepdim=True)
        else:
            m = mask.to(dtype=dtype).unsqueeze(-1)
            center = (x_input_coords * m).sum(dim=-2, keepdim=True) / (m.sum(dim=-2, keepdim=True) + 1e-12)
        x = x_input_coords - center
        if self.centre_only:
            return x.unsqueeze(0).expand(self.n_sample, -1, -1)
        u1 = torch.rand(self.n_sample, device=device, dtype=dtype)
        u2 = torch.rand(self.n_sample, device=device, dtype=dtype)
        u3 = torch.rand(self.n_sample, device=device, dtype=dtype)
        R_flat = torch.empty(self.n_sample, 9, dtype=torch.float32, device=device)
        _quat_to_rot[(self.n_sample,)](u1.float(), u2.float(), u3.float(), R_flat, N=self.n_sample)
        R = R_flat.to(dtype).reshape(self.n_sample, 3, 3)
        T = self.s_trans * torch.randn(self.n_sample, 3, device=device, dtype=dtype)
        x_rot = torch.einsum("nij,nkj->nki", R, x.unsqueeze(0).expand(self.n_sample, -1, -1))
        x_out = x_rot + T[:, None, :]
        if mask is not None:
            x_out = x_out * mask.to(dtype=dtype)[None, :, None]
        return x_out

N_ATOM = 256; N_SAMPLE = 4; S_TRANS = 1.0; CENTRE_ONLY = False
def get_inputs():
    device = "npu"; torch.manual_seed(42)
    x_input_coords = torch.randn(N_ATOM, 3, device=device)
    mask = torch.ones(N_ATOM, device=device, dtype=torch.float32)
    return [x_input_coords, mask]
def get_init_inputs():
    return [N_SAMPLE, S_TRANS, CENTRE_ONLY]
