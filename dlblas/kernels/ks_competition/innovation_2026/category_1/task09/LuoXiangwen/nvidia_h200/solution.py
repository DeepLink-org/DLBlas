import math
from typing import Optional
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _aug_fused_kernel(
    x_ptr, mask_ptr, u1_ptr, u2_ptr, u3_ptr, T_ptr, out_ptr,
    N, S, s_trans, eps,
    CENTRE_ONLY: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    s = tl.program_id(0)
    if s >= S:
        return

    offs = tl.arange(0, BLOCK)
    m = offs < N

    # ---- pass 1: reduce center over all N atoms ----
    x0 = tl.load(x_ptr + offs * 3 + 0, mask=m, other=0.0)
    x1 = tl.load(x_ptr + offs * 3 + 1, mask=m, other=0.0)
    x2 = tl.load(x_ptr + offs * 3 + 2, mask=m, other=0.0)
    if HAS_MASK:
        w = tl.load(mask_ptr + offs, mask=m, other=0.0)
    else:
        w = tl.full([BLOCK], 1.0, tl.float32)

    sx0 = tl.sum(x0 * w, axis=0)
    sx1 = tl.sum(x1 * w, axis=0)
    sx2 = tl.sum(x2 * w, axis=0)
    sw = tl.sum(w, axis=0)
    if HAS_MASK:
        denom = sw + eps
    else:
        denom = N
    cx = sx0 / denom
    cy = sx1 / denom
    cz = sx2 / denom

    # ---- quaternion -> rotation matrix for sample s ----
    u1 = tl.load(u1_ptr + s)
    u2 = tl.load(u2_ptr + s)
    u3 = tl.load(u3_ptr + s)

    sq = tl.sqrt(1.0 - u1)
    qx = sq * tl.sin(6.283185307179586 * u2)
    qy = sq * tl.cos(6.283185307179586 * u2)
    su = tl.sqrt(u1)
    qz = su * tl.sin(6.283185307179586 * u3)
    qw = su * tl.cos(6.283185307179586 * u3)

    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    tx = tl.load(T_ptr + s * 3 + 0) * s_trans
    ty = tl.load(T_ptr + s * 3 + 1) * s_trans
    tz = tl.load(T_ptr + s * 3 + 2) * s_trans

    # ---- pass 2: reload x, apply center + rotation + translation + mask ----
    x0 = tl.load(x_ptr + offs * 3 + 0, mask=m, other=0.0)
    x1 = tl.load(x_ptr + offs * 3 + 1, mask=m, other=0.0)
    x2 = tl.load(x_ptr + offs * 3 + 2, mask=m, other=0.0)

    a0 = x0 - cx
    a1 = x1 - cy
    a2 = x2 - cz

    if CENTRE_ONLY:
        o0 = a0
        o1 = a1
        o2 = a2
    else:
        o0 = r00 * a0 + r01 * a1 + r02 * a2 + tx
        o1 = r10 * a0 + r11 * a1 + r12 * a2 + ty
        o2 = r20 * a0 + r21 * a1 + r22 * a2 + tz
        if HAS_MASK:
            o0 = o0 * w
            o1 = o1 * w
            o2 = o2 * w

    base = s * N * 3 + offs * 3
    tl.store(out_ptr + base + 0, o0, mask=m)
    tl.store(out_ptr + base + 1, o1, mask=m)
    tl.store(out_ptr + base + 2, o2, mask=m)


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
    N = x_input_coords.shape[0]
    S = n_sample
    has_mask = mask is not None

    if mask is not None and mask.dtype != dtype:
        mask = mask.to(dtype=dtype)

    out = torch.empty((S, N, 3), device=device, dtype=dtype)
    BLOCK = triton.next_power_of_2(N)

    if centre_only:
        _aug_fused_kernel[(S,)](
            x_input_coords, x_input_coords,
            x_input_coords, x_input_coords, x_input_coords, x_input_coords,
            out, N, S, s_trans, eps,
            CENTRE_ONLY=True, HAS_MASK=False, BLOCK=BLOCK,
        )
        return out

    u1 = torch.rand(S, device=device, dtype=dtype)
    u2 = torch.rand(S, device=device, dtype=dtype)
    u3 = torch.rand(S, device=device, dtype=dtype)
    T = torch.randn(S, 3, device=device, dtype=dtype)

    _aug_fused_kernel[(S,)](
        x_input_coords,
        mask if has_mask else x_input_coords,
        u1, u2, u3, T, out,
        N, S, s_trans, eps,
        CENTRE_ONLY=False, HAS_MASK=has_mask, BLOCK=BLOCK,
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
    init_inputs = get_init_inputs()
    model = ModelNew(*init_inputs).cuda().eval()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    print(out.shape)
