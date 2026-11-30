import math
from typing import Optional

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _centre_rotate_fused_kernel(
    x_ptr, mask_ptr, u1_ptr, u2_ptr, u3_ptr, t_ptr, out_ptr,
    N, n_sample, s_trans, eps_scaled,
    HAS_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    total = n_sample * N
    valid = offs < total
    s = offs // N
    i = offs % N

    x0 = tl.load(x_ptr + i * 3 + 0, mask=valid, other=0.0)
    x1 = tl.load(x_ptr + i * 3 + 1, mask=valid, other=0.0)
    x2 = tl.load(x_ptr + i * 3 + 2, mask=valid, other=0.0)

    if HAS_MASK:
        m = tl.load(mask_ptr + i, mask=valid, other=0.0)
    else:
        m = tl.where(valid, 1.0, 0.0)

    xw0 = x0 * m
    xw1 = x1 * m
    xw2 = x2 * m

    s0 = tl.sum(xw0, axis=0)
    s1 = tl.sum(xw1, axis=0)
    s2 = tl.sum(xw2, axis=0)
    den = tl.sum(m, axis=0)

    c0 = s0 / (den + eps_scaled)
    c1 = s1 / (den + eps_scaled)
    c2 = s2 / (den + eps_scaled)

    xc0 = x0 - c0
    xc1 = x1 - c1
    xc2 = x2 - c2

    u1 = tl.load(u1_ptr + s, mask=valid, other=0.0)
    u2 = tl.load(u2_ptr + s, mask=valid, other=0.0)
    u3 = tl.load(u3_ptr + s, mask=valid, other=0.0)

    twopi = 6.283185307179586
    r1 = tl.sqrt(1.0 - u1)
    q1 = r1 * tl.sin(twopi * u2)
    q2 = r1 * tl.cos(twopi * u2)
    r3 = tl.sqrt(u1)
    q3 = r3 * tl.sin(twopi * u3)
    q4 = r3 * tl.cos(twopi * u3)

    xx = q1 * q1
    yy = q2 * q2
    zz = q3 * q3
    xy = q1 * q2
    xz = q1 * q3
    yz = q2 * q3
    wx = q4 * q1
    wy = q4 * q2
    wz = q4 * q3

    m00 = 1.0 - 2.0 * (yy + zz)
    m01 = 2.0 * (xy - wz)
    m02 = 2.0 * (xz + wy)
    m10 = 2.0 * (xy + wz)
    m11 = 1.0 - 2.0 * (xx + zz)
    m12 = 2.0 * (yz - wx)
    m20 = 2.0 * (xz - wy)
    m21 = 2.0 * (yz + wx)
    m22 = 1.0 - 2.0 * (xx + yy)

    t0 = tl.load(t_ptr + s * 3 + 0, mask=valid, other=0.0) * s_trans
    t1 = tl.load(t_ptr + s * 3 + 1, mask=valid, other=0.0) * s_trans
    t2 = tl.load(t_ptr + s * 3 + 2, mask=valid, other=0.0) * s_trans

    out0 = m00 * xc0 + m01 * xc1 + m02 * xc2 + t0
    out1 = m10 * xc0 + m11 * xc1 + m12 * xc2 + t1
    out2 = m20 * xc0 + m21 * xc1 + m22 * xc2 + t2

    if HAS_MASK:
        out0 = out0 * m
        out1 = out1 * m
        out2 = out2 * m

    tl.store(out_ptr + offs * 3 + 0, out0, mask=valid)
    tl.store(out_ptr + offs * 3 + 1, out1, mask=valid)
    tl.store(out_ptr + offs * 3 + 2, out2, mask=valid)


@triton.jit
def _centre_rotate_kernel(
    x_ptr, mask_ptr, u1_ptr, u2_ptr, u3_ptr, t_ptr, center_ptr, out_ptr,
    N, n_sample, s_trans,
    HAS_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = n_sample * N
    valid = offs < total
    s = offs // N
    i = offs % N

    x0 = tl.load(x_ptr + i * 3 + 0, mask=valid, other=0.0)
    x1 = tl.load(x_ptr + i * 3 + 1, mask=valid, other=0.0)
    x2 = tl.load(x_ptr + i * 3 + 2, mask=valid, other=0.0)

    c0 = tl.load(center_ptr + 0)
    c1 = tl.load(center_ptr + 1)
    c2 = tl.load(center_ptr + 2)

    xc0 = x0 - c0
    xc1 = x1 - c1
    xc2 = x2 - c2

    u1 = tl.load(u1_ptr + s, mask=valid, other=0.0)
    u2 = tl.load(u2_ptr + s, mask=valid, other=0.0)
    u3 = tl.load(u3_ptr + s, mask=valid, other=0.0)

    twopi = 6.283185307179586
    r1 = tl.sqrt(1.0 - u1)
    q1 = r1 * tl.sin(twopi * u2)
    q2 = r1 * tl.cos(twopi * u2)
    r3 = tl.sqrt(u1)
    q3 = r3 * tl.sin(twopi * u3)
    q4 = r3 * tl.cos(twopi * u3)

    xx = q1 * q1
    yy = q2 * q2
    zz = q3 * q3
    xy = q1 * q2
    xz = q1 * q3
    yz = q2 * q3
    wx = q4 * q1
    wy = q4 * q2
    wz = q4 * q3

    m00 = 1.0 - 2.0 * (yy + zz)
    m01 = 2.0 * (xy - wz)
    m02 = 2.0 * (xz + wy)
    m10 = 2.0 * (xy + wz)
    m11 = 1.0 - 2.0 * (xx + zz)
    m12 = 2.0 * (yz - wx)
    m20 = 2.0 * (xz - wy)
    m21 = 2.0 * (yz + wx)
    m22 = 1.0 - 2.0 * (xx + yy)

    t0 = tl.load(t_ptr + s * 3 + 0, mask=valid, other=0.0) * s_trans
    t1 = tl.load(t_ptr + s * 3 + 1, mask=valid, other=0.0) * s_trans
    t2 = tl.load(t_ptr + s * 3 + 2, mask=valid, other=0.0) * s_trans

    out0 = m00 * xc0 + m01 * xc1 + m02 * xc2 + t0
    out1 = m10 * xc0 + m11 * xc1 + m12 * xc2 + t1
    out2 = m20 * xc0 + m21 * xc1 + m22 * xc2 + t2

    if HAS_MASK:
        mv = tl.load(mask_ptr + i, mask=valid, other=0.0)
        out0 = out0 * mv
        out1 = out1 * mv
        out2 = out2 * mv

    tl.store(out_ptr + offs * 3 + 0, out0, mask=valid)
    tl.store(out_ptr + offs * 3 + 1, out1, mask=valid)
    tl.store(out_ptr + offs * 3 + 2, out2, mask=valid)


_MAX_BLOCK = 1024


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def centre_random_augmentation(
    x_input_coords: torch.Tensor,
    n_sample: int = 1,
    s_trans: float = 1.0,
    centre_only: bool = False,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    device = x_input_coords.device
    dtype = x_input_coords.dtype

    if centre_only:
        if mask is None:
            center = x_input_coords.mean(dim=-2, keepdim=True)
        else:
            m = mask.to(dtype=dtype).unsqueeze(-1)
            center = (x_input_coords * m).sum(dim=-2, keepdim=True) / (m.sum(dim=-2, keepdim=True) + eps)
        x = x_input_coords - center
        return x.unsqueeze(0).expand(n_sample, -1, -1).contiguous()

    u1 = torch.rand(n_sample, device=device, dtype=dtype)
    u2 = torch.rand(n_sample, device=device, dtype=dtype)
    u3 = torch.rand(n_sample, device=device, dtype=dtype)
    t = torch.randn(n_sample, 3, device=device, dtype=dtype)

    x = x_input_coords
    N = x.shape[0]
    total = n_sample * N
    out = torch.empty((n_sample, N, 3), device=device, dtype=dtype)

    if mask is not None:
        m = mask
        if m.dtype != dtype:
            m = m.to(dtype)
        if not m.is_contiguous():
            m = m.contiguous()
    else:
        m = torch.empty(1, device=device, dtype=dtype)

    if total <= _MAX_BLOCK:
        BLOCK = _next_pow2(total)
        eps_scaled = float(n_sample) * eps if mask is not None else 0.0
        _centre_rotate_fused_kernel[(1,)](
            x, m, u1, u2, u3, t, out,
            N, n_sample, s_trans, eps_scaled,
            HAS_MASK=(mask is not None),
            BLOCK=BLOCK,
        )
    else:
        if mask is None:
            center = x.mean(dim=-2, keepdim=True)
        else:
            mm = mask.to(dtype=dtype).unsqueeze(-1)
            center = (x * mm).sum(dim=-2, keepdim=True) / (mm.sum(dim=-2, keepdim=True) + eps)
        c = center.reshape(-1).contiguous()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _centre_rotate_kernel[grid](
            x, m, u1, u2, u3, t, c, out,
            N, n_sample, s_trans,
            HAS_MASK=(mask is not None),
            BLOCK=BLOCK,
        )
    return out


class Model(nn.Module):
    def __init__(self, n_sample: int = 1, s_trans: float = 1.0, centre_only: bool = False):
        super().__init__()
        self.n_sample = n_sample
        self.s_trans = s_trans
        self.centre_only = centre_only

    def forward(self, x_input_coords: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return centre_random_augmentation(
            x_input_coords=x_input_coords,
            n_sample=self.n_sample,
            s_trans=self.s_trans,
            centre_only=self.centre_only,
            mask=mask,
        )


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


if __name__ == "__main__":
    m = Model(*get_init_inputs()).cuda()
    x, mask = get_inputs()
    out = m(x, mask)
    print("output shape:", tuple(out.shape))
