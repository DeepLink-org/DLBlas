import math
from typing import Optional

import torch
import torch.nn as nn

import triton
import triton.language as tl


@triton.jit
def _rot_trans_center_kernel(
    out_ptr, x_ptr, u1_ptr, u2_ptr, u3_ptr, t_ptr, mask_ptr,
    N,
    out_s0, out_s1, out_s2,
    x_s0, x_s1,
    t_s0, t_s1,
    mask_s0,
    PI: tl.constexpr,
    S_TRANS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    pid_s = tl.program_id(axis=0)
    offs = tl.arange(0, BLOCK)
    in_bounds = offs < N

    X = tl.load(x_ptr + offs * x_s0 + 0 * x_s1, mask=in_bounds, other=0.0)
    Y = tl.load(x_ptr + offs * x_s0 + 1 * x_s1, mask=in_bounds, other=0.0)
    Z = tl.load(x_ptr + offs * x_s0 + 2 * x_s1, mask=in_bounds, other=0.0)

    if HAS_MASK:
        mvals = tl.load(mask_ptr + offs * mask_s0, mask=in_bounds, other=0.0)
        mvals_s = tl.where(in_bounds, mvals, 0.0)
        wsum = tl.sum(mvals_s)
        inv_w = 1.0 / (wsum + EPS)
        cx = tl.sum(X * mvals_s) * inv_w
        cy = tl.sum(Y * mvals_s) * inv_w
        cz = tl.sum(Z * mvals_s) * inv_w
    else:
        ones_s = tl.where(in_bounds, 1.0, 0.0)
        cnt = tl.sum(ones_s)
        X_s = tl.where(in_bounds, X, 0.0)
        Y_s = tl.where(in_bounds, Y, 0.0)
        Z_s = tl.where(in_bounds, Z, 0.0)
        cx = tl.sum(X_s) / cnt
        cy = tl.sum(Y_s) / cnt
        cz = tl.sum(Z_s) / cnt

    Xc = X - cx
    Yc = Y - cy
    Zc = Z - cz

    u1 = tl.load(u1_ptr + pid_s)
    u2 = tl.load(u2_ptr + pid_s)
    u3 = tl.load(u3_ptr + pid_s)

    sq1mu1 = tl.sqrt(1.0 - u1)
    squ1 = tl.sqrt(u1)
    angle2 = 2.0 * PI * u2
    angle3 = 2.0 * PI * u3
    q1 = sq1mu1 * tl.sin(angle2)
    q2 = sq1mu1 * tl.cos(angle2)
    q3 = squ1 * tl.sin(angle3)
    q4 = squ1 * tl.cos(angle3)

    xx = q1 * q1
    yy = q2 * q2
    zz = q3 * q3
    xy = q1 * q2
    xz = q1 * q3
    yz = q2 * q3
    wx = q4 * q1
    wy = q4 * q2
    wz = q4 * q3

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    base_t = pid_s * t_s0
    t0 = tl.load(t_ptr + base_t + 0 * t_s1) * S_TRANS
    t1 = tl.load(t_ptr + base_t + 1 * t_s1) * S_TRANS
    t2 = tl.load(t_ptr + base_t + 2 * t_s1) * S_TRANS

    y0 = r00 * Xc + r01 * Yc + r02 * Zc + t0
    y1 = r10 * Xc + r11 * Yc + r12 * Zc + t1
    y2 = r20 * Xc + r21 * Yc + r22 * Zc + t2

    if HAS_MASK:
        y0 = y0 * mvals
        y1 = y1 * mvals
        y2 = y2 * mvals

    out_base = out_ptr + pid_s * out_s0
    tl.store(out_base + offs * out_s1 + 0 * out_s2, y0, mask=in_bounds)
    tl.store(out_base + offs * out_s1 + 1 * out_s2, y1, mask=in_bounds)
    tl.store(out_base + offs * out_s1 + 2 * out_s2, y2, mask=in_bounds)


class Model(nn.Module):
    def __init__(self, n_sample=1, s_trans=1.0, centre_only=False):
        super().__init__()
        self.n_sample = n_sample
        self.s_trans = s_trans
        self.centre_only = centre_only
        self._cache = {}

    def forward(self, x_input_coords, mask=None):
        device = x_input_coords.device
        dtype = x_input_coords.dtype

        if self.centre_only:
            if mask is None:
                center = x_input_coords.mean(dim=-2, keepdim=True)
            else:
                m = mask.to(dtype=dtype).unsqueeze(-1)
                center = (x_input_coords * m).sum(dim=-2, keepdim=True) / (m.sum(dim=-2, keepdim=True) + 1e-12)
            x0 = x_input_coords - center
            return x0.unsqueeze(0).expand(self.n_sample, -1, -1).contiguous()

        c = self._cache
        if not c:
            N = x_input_coords.shape[0]
            BLOCK = triton.next_power_of_2(N)
            out = torch.empty((self.n_sample, N, 3), device=device, dtype=dtype)
            u1 = torch.empty(self.n_sample, device=device, dtype=dtype)
            u2 = torch.empty(self.n_sample, device=device, dtype=dtype)
            u3 = torch.empty(self.n_sample, device=device, dtype=dtype)
            t_raw = torch.empty((self.n_sample, 3), device=device, dtype=dtype)
            c['N'] = N
            c['BLOCK'] = BLOCK
            c['out'] = out
            c['u1'] = u1
            c['u2'] = u2
            c['u3'] = u3
            c['t_raw'] = t_raw
            c['out_s0'], c['out_s1'], c['out_s2'] = out.stride()
            c['x_s0'], c['x_s1'] = x_input_coords.stride()
            c['t_s0'], c['t_s1'] = t_raw.stride()
            c['HAS_MASK'] = mask is not None
            c['mask_s0'] = mask.stride(0) if mask is not None else 0

        N = c['N']
        out = c['out']
        HAS_MASK = c['HAS_MASK']

        c['u1'].uniform_(0, 1)
        c['u2'].uniform_(0, 1)
        c['u3'].uniform_(0, 1)
        c['t_raw'].normal_(0, 1)

        if HAS_MASK:
            mask_ptr = mask
            mask_s0 = c['mask_s0']
        else:
            mask_ptr = x_input_coords
            mask_s0 = 0

        _rot_trans_center_kernel[(self.n_sample,)](
            out, x_input_coords, c['u1'], c['u2'], c['u3'], c['t_raw'], mask_ptr,
            N,
            c['out_s0'], c['out_s1'], c['out_s2'],
            c['x_s0'], c['x_s1'],
            c['t_s0'], c['t_s1'],
            mask_s0,
            PI=math.pi,
            S_TRANS=self.s_trans,
            EPS=1e-12,
            BLOCK=c['BLOCK'],
            HAS_MASK=HAS_MASK,
            num_warps=1,
            num_stages=1,
        )
        return out


class ModelNew(Model):
    pass


N_ATOM = 256
N_SAMPLE = 4
S_TRANS = 1.0
CENTRE_ONLY = False


def get_inputs():
    device = 'cuda'
    torch.manual_seed(42)
    x_input_coords = torch.randn(N_ATOM, 3, device=device)
    mask = torch.ones(N_ATOM, device=device, dtype=torch.float32)
    return [x_input_coords, mask]


def get_init_inputs():
    return [N_SAMPLE, S_TRANS, CENTRE_ONLY]
