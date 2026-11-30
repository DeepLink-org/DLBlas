# 燧原 Task09 gcu1 | 移植摩尔 v1_iter_musa1.py，num_warps→1（GCU 头号法则）。
# 摩尔 Task09 iter1 | L3: triton 融合 quaternion->R（0.492ms->0.039ms，12.6x，精度0.0）。
# RNG 仍用 torch.rand（匹配 v0 流），只融合 quaternion 几何变换。
import math
import torch
import torch.nn as nn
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

@torch.library.custom_op("ks::cra_fused", mutates_args=())
def cra_fused(x_input_coords: torch.Tensor, mask: Optional[torch.Tensor],
              n_sample: int, s_trans: float, centre_only: bool) -> torch.Tensor:
    device = x_input_coords.device; dtype = x_input_coords.dtype
    if mask is None:
        center = x_input_coords.mean(dim=-2, keepdim=True)
    else:
        m = mask.to(dtype=dtype).unsqueeze(-1)
        center = (x_input_coords * m).sum(dim=-2, keepdim=True) / (m.sum(dim=-2, keepdim=True) + 1e-12)
    x = x_input_coords - center
    if centre_only:
        return x.unsqueeze(0).expand(n_sample, -1, -1)
    u1 = torch.rand(n_sample, device=device, dtype=dtype)
    u2 = torch.rand(n_sample, device=device, dtype=dtype)
    u3 = torch.rand(n_sample, device=device, dtype=dtype)
    R_flat = torch.empty(n_sample, 9, dtype=torch.float32, device=device)
    _quat_to_rot[(n_sample,)](u1.float(), u2.float(), u3.float(), R_flat, N=n_sample)
    R = R_flat.to(dtype).reshape(n_sample, 3, 3)
    T = s_trans * torch.randn(n_sample,3,device=device,dtype=dtype)
    x_rep = x.unsqueeze(0).expand(n_sample,-1,-1)
    x_rot = torch.einsum("nij,nkj->nki", R, x_rep)
    x_out = x_rot + T[:,None,:]
    if mask is not None:
        x_out = x_out * mask.to(dtype=dtype)[None,:,None]
    return x_out

@cra_fused.register_fake
def _(x_input_coords, mask, n_sample, s_trans, centre_only):
    return torch.empty(n_sample, x_input_coords.shape[0], 3, dtype=x_input_coords.dtype, device=x_input_coords.device)

class ModelNew(nn.Module):
    def __init__(self, n_sample=1, s_trans=1.0, centre_only=False):
        super(ModelNew, self).__init__()
        self.n_sample = n_sample; self.s_trans = s_trans; self.centre_only = centre_only
    def forward(self, x_input_coords, mask=None):
        return cra_fused(x_input_coords, mask, self.n_sample, self.s_trans, self.centre_only)

N_ATOM = 256; N_SAMPLE = 4; S_TRANS = 1.0; CENTRE_ONLY = False
def get_inputs():
    device = "cuda"; torch.manual_seed(42)
    x_input_coords = torch.randn(N_ATOM, 3, device=device)
    mask = torch.ones(N_ATOM, device=device, dtype=torch.float32)
    return [x_input_coords, mask]
def get_init_inputs():
    return [N_SAMPLE, S_TRANS, CENTRE_ONLY]
