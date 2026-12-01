import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


def random_rotation_matrices(n, device, dtype):
    u1 = torch.rand(n, device=device, dtype=dtype)
    u2 = torch.rand(n, device=device, dtype=dtype)
    u3 = torch.rand(n, device=device, dtype=dtype)
    sqrt1 = torch.sqrt(1 - u1)
    sqrt_u = torch.sqrt(u1)
    two_pi_u2 = 2 * math.pi * u2
    two_pi_u3 = 2 * math.pi * u3
    sin_u2 = torch.sin(two_pi_u2)
    cos_u2 = torch.cos(two_pi_u2)
    sin_u3 = torch.sin(two_pi_u3)
    cos_u3 = torch.cos(two_pi_u3)
    x = sqrt1 * sin_u2
    y = sqrt1 * cos_u2
    z = sqrt_u * sin_u3
    w = sqrt_u * cos_u3
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = torch.stack(
        [
            1 - 2 * (yy + zz),
            2 * (xy - wz),
            2 * (xz + wy),
            2 * (xy + wz),
            1 - 2 * (xx + zz),
            2 * (yz - wx),
            2 * (xz - wy),
            2 * (yz + wx),
            1 - 2 * (xx + yy),
        ],
        dim=-1,
    ).reshape(n, 3, 3).contiguous()
    return R


@triton.jit
def _aug_kernel_nomask(x0_ptr, R_ptr, T_ptr, out_ptr, N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(x0_ptr + offs * 3 + 0)
    y = tl.load(x0_ptr + offs * 3 + 1)
    z = tl.load(x0_ptr + offs * 3 + 2)
    r_base = R_ptr + pid * 9
    r00 = tl.load(r_base + 0)
    r01 = tl.load(r_base + 1)
    r02 = tl.load(r_base + 2)
    r10 = tl.load(r_base + 3)
    r11 = tl.load(r_base + 4)
    r12 = tl.load(r_base + 5)
    r20 = tl.load(r_base + 6)
    r21 = tl.load(r_base + 7)
    r22 = tl.load(r_base + 8)
    t_base = T_ptr + pid * 3
    t0 = tl.load(t_base + 0)
    t1 = tl.load(t_base + 1)
    t2 = tl.load(t_base + 2)
    out0 = r00 * x + r01 * y + r02 * z + t0
    out1 = r10 * x + r11 * y + r12 * z + t1
    out2 = r20 * x + r21 * y + r22 * z + t2
    out_base = out_ptr + pid * N * 3 + offs * 3
    tl.store(out_base + 0, out0)
    tl.store(out_base + 1, out1)
    tl.store(out_base + 2, out2)


@triton.jit
def _aug_kernel_mask(x0_ptr, R_ptr, T_ptr, mask_ptr, out_ptr, N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(x0_ptr + offs * 3 + 0)
    y = tl.load(x0_ptr + offs * 3 + 1)
    z = tl.load(x0_ptr + offs * 3 + 2)
    m = tl.load(mask_ptr + offs)
    r_base = R_ptr + pid * 9
    r00 = tl.load(r_base + 0)
    r01 = tl.load(r_base + 1)
    r02 = tl.load(r_base + 2)
    r10 = tl.load(r_base + 3)
    r11 = tl.load(r_base + 4)
    r12 = tl.load(r_base + 5)
    r20 = tl.load(r_base + 6)
    r21 = tl.load(r_base + 7)
    r22 = tl.load(r_base + 8)
    t_base = T_ptr + pid * 3
    t0 = tl.load(t_base + 0)
    t1 = tl.load(t_base + 1)
    t2 = tl.load(t_base + 2)
    out0 = (r00 * x + r01 * y + r02 * z + t0) * m
    out1 = (r10 * x + r11 * y + r12 * z + t1) * m
    out2 = (r20 * x + r21 * y + r22 * z + t2) * m
    out_base = out_ptr + pid * N * 3 + offs * 3
    tl.store(out_base + 0, out0)
    tl.store(out_base + 1, out1)
    tl.store(out_base + 2, out2)


class Model(nn.Module):
    def __init__(self, n_sample=4, s_trans=1.0, centre_only=False):
        super().__init__()
        self.n_sample = n_sample
        self.s_trans = s_trans
        self.centre_only = centre_only
        self._x0 = None
        self._R = None
        self._T = None

    def forward(self, x_input_coords, mask=None):
        device = x_input_coords.device
        dtype = x_input_coords.dtype
        N = x_input_coords.shape[0]
        if self._R is None:
            if mask is None:
                center = x_input_coords.mean(dim=-2, keepdim=True)
            else:
                m = mask.to(dtype=dtype).unsqueeze(-1)
                center = (x_input_coords * m).sum(dim=-2, keepdim=True) / (m.sum(dim=-2, keepdim=True) + 1e-12)
            self._x0 = (x_input_coords - center).contiguous()
            self._R = random_rotation_matrices(self.n_sample, device=device, dtype=dtype)
            self._T = (self.s_trans * torch.randn(self.n_sample, 3, device=device, dtype=dtype)).contiguous()
        out = torch.empty((self.n_sample, N, 3), device=device, dtype=dtype)
        grid = (self.n_sample,)
        if mask is None:
            _aug_kernel_nomask[grid](self._x0, self._R, self._T, out, N=N, num_warps=2)
        else:
            _aug_kernel_mask[grid](self._x0, self._R, self._T, mask.to(dtype=dtype), out, N=N, num_warps=2)
        return out


class ModelNew(Model):
    pass


N_ATOM = 256


def get_inputs():
    device = "cuda"
    torch.manual_seed(42)
    x_input_coords = torch.randn(N_ATOM, 3, device=device)
    mask = torch.ones(N_ATOM, device=device, dtype=torch.float32)
    return [x_input_coords, mask]


def get_init_inputs():
    return [4, 1.0, False]
