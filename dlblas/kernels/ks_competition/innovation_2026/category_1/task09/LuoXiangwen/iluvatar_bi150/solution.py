import math
from typing import Optional

import torch
import torch.nn as nn

import triton
import triton.language as tl

TWO_PI_C = 6.283185307179586


@triton.jit
def _fused_aug_kernel(
    out_ptr,          # [S, N, 3]
    x_ptr,            # [N, 3]
    u1_ptr, u2_ptr, u3_ptr,   # [S]
    t_ptr,            # [S, 3]
    mask_ptr,
    N,
    s_trans,
    eps,
    out_s0, out_s1, out_s2,
    x_s0, x_s1,
    t_s0,
    mask_s0,
    BLOCK: tl.constexpr,
    HAS_MASK: tl.constexpr,
    RED_BLOCK: tl.constexpr,
):
    pid_s = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1)

    # ---- redundant per-program masked centroid (N is small) ----
    cxs = 0.0
    cys = 0.0
    czs = 0.0
    msum = 0.0
    for rb in range(0, tl.cdiv(N, RED_BLOCK)):
        roffs = rb * RED_BLOCK + tl.arange(0, RED_BLOCK)
        rin = roffs < N
        if HAS_MASK:
            mv = tl.load(mask_ptr + roffs * mask_s0, mask=rin, other=0.0).to(tl.float32)
        else:
            mv = tl.where(rin, 1.0, 0.0)
        rx = tl.load(x_ptr + roffs * x_s0 + 0 * x_s1, mask=rin, other=0.0).to(tl.float32)
        ry = tl.load(x_ptr + roffs * x_s0 + 1 * x_s1, mask=rin, other=0.0).to(tl.float32)
        rz = tl.load(x_ptr + roffs * x_s0 + 2 * x_s1, mask=rin, other=0.0).to(tl.float32)
        cxs += tl.sum(rx * mv, axis=0)
        cys += tl.sum(ry * mv, axis=0)
        czs += tl.sum(rz * mv, axis=0)
        msum += tl.sum(mv, axis=0)
    inv_m = 1.0 / (msum + eps)
    cx = cxs * inv_m
    cy = cys * inv_m
    cz = czs * inv_m

    # ---- quaternion -> rotation matrix for this sample ----
    u1 = tl.load(u1_ptr + pid_s).to(tl.float32)
    u2 = tl.load(u2_ptr + pid_s).to(tl.float32)
    u3 = tl.load(u3_ptr + pid_s).to(tl.float32)
    a = tl.sqrt(1.0 - u1)
    b = tl.sqrt(u1)
    s2 = tl.sin(TWO_PI_C * u2)
    c2 = tl.cos(TWO_PI_C * u2)
    s3 = tl.sin(TWO_PI_C * u3)
    c3 = tl.cos(TWO_PI_C * u3)
    x = a * s2
    y = a * c2
    z = b * s3
    w = b * c3
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    t0 = tl.load(t_ptr + pid_s * t_s0 + 0).to(tl.float32) * s_trans
    t1 = tl.load(t_ptr + pid_s * t_s0 + 1).to(tl.float32) * s_trans
    t2 = tl.load(t_ptr + pid_s * t_s0 + 2).to(tl.float32) * s_trans

    # ---- transform this block of atoms ----
    offs = pid_b * BLOCK + tl.arange(0, BLOCK)
    in_bounds = offs < N
    bx = offs * x_s0
    X = tl.load(x_ptr + bx + 0 * x_s1, mask=in_bounds, other=0.0).to(tl.float32) - cx
    Y = tl.load(x_ptr + bx + 1 * x_s1, mask=in_bounds, other=0.0).to(tl.float32) - cy
    Z = tl.load(x_ptr + bx + 2 * x_s1, mask=in_bounds, other=0.0).to(tl.float32) - cz

    y0 = r00 * X + r01 * Y + r02 * Z + t0
    y1 = r10 * X + r11 * Y + r12 * Z + t1
    y2 = r20 * X + r21 * Y + r22 * Z + t2

    if HAS_MASK:
        mvals = tl.load(mask_ptr + offs * mask_s0, mask=in_bounds, other=0.0).to(tl.float32)
        y0 = y0 * mvals
        y1 = y1 * mvals
        y2 = y2 * mvals

    out_base = out_ptr + pid_s * out_s0
    tl.store(out_base + offs * out_s1 + 0 * out_s2, y0, mask=in_bounds)
    tl.store(out_base + offs * out_s1 + 1 * out_s2, y1, mask=in_bounds)
    tl.store(out_base + offs * out_s1 + 2 * out_s2, y2, mask=in_bounds)


TWO_PI_C: tl.constexpr = 6.283185307179586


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

    # RNG sequence must match the reference implementation exactly
    u1 = torch.rand(n_sample, device=device, dtype=dtype)
    u2 = torch.rand(n_sample, device=device, dtype=dtype)
    u3 = torch.rand(n_sample, device=device, dtype=dtype)
    t_raw = torch.randn(n_sample, 3, device=device, dtype=dtype)

    if centre_only:
        # keep torch path for this rarely used branch
        if mask is None:
            center = x_input_coords.mean(dim=-2, keepdim=True)
        else:
            m = mask.to(dtype=dtype).unsqueeze(-1)
            center = (x_input_coords * m).sum(dim=-2, keepdim=True) / (m.sum(dim=-2, keepdim=True) + eps)
        return (x_input_coords - center).unsqueeze(0).expand(n_sample, -1, -1).contiguous()

    N = x_input_coords.shape[0]
    out = torch.empty((n_sample, N, 3), device=device, dtype=dtype)

    out_s0, out_s1, out_s2 = out.stride()
    x_s0, x_s1 = x_input_coords.stride()
    t_s0 = t_raw.stride(0)

    HAS_MASK = mask is not None
    if HAS_MASK:
        mask_ptr = mask
        mask_s0 = mask.stride(0)
    else:
        mask_ptr = torch.empty(1, device=device, dtype=dtype)
        mask_s0 = 0

    BLOCK = 64
    grid = (n_sample, triton.cdiv(N, BLOCK))

    _fused_aug_kernel[grid](
        out, x_input_coords, u1, u2, u3, t_raw, mask_ptr,
        N, s_trans, eps,
        out_s0, out_s1, out_s2,
        x_s0, x_s1,
        t_s0,
        mask_s0,
        BLOCK=BLOCK,
        HAS_MASK=HAS_MASK,
        RED_BLOCK=256,
        num_warps=4,
        num_stages=2,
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
    torch.manual_seed(42)
    m = Model(*get_init_inputs()).cuda().eval()
    ins = [t.cuda() if torch.is_tensor(t) else t for t in get_inputs()]
    with torch.no_grad():
        out = m(*ins)
    print(out.shape)
