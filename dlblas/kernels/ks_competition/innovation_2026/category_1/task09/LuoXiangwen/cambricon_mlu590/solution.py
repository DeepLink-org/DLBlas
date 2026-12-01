import math
from typing import Optional
import torch
import torch.nn as nn
import triton
import triton.language as tl


def random_rotation_matrices(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    u1 = torch.rand(n, device=device, dtype=dtype)
    u2 = torch.rand(n, device=device, dtype=dtype)
    u3 = torch.rand(n, device=device, dtype=dtype)

    s0 = torch.sqrt(1 - u1)
    s1 = torch.sqrt(u1)
    a2 = 2 * math.pi * u2
    a3 = 2 * math.pi * u3
    s2 = torch.sin(a2)
    c2 = torch.cos(a2)
    s3 = torch.sin(a3)
    c3 = torch.cos(a3)

    x, y, z, w = s0 * s2, s0 * c2, s1 * s3, s1 * c3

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
    ).reshape(n, 3, 3)
    return R


def rot_vec_mul(r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    x, y, z = torch.unbind(t, dim=-1)
    return torch.stack(
        [
            r[..., 0, 0] * x + r[..., 0, 1] * y + r[..., 0, 2] * z,
            r[..., 1, 0] * x + r[..., 1, 1] * y + r[..., 1, 2] * z,
            r[..., 2, 0] * x + r[..., 2, 1] * y + r[..., 2, 2] * z,
        ],
        dim=-1,
    )


@triton.jit
def _centre_aug_kernel(
    x_ptr,
    out_ptr,
    r_ptr,
    t_ptr,
    mask_ptr,
    N,
    stride_x_n,
    stride_out_s,
    stride_out_n,
    HAS_MASK: tl.constexpr,
    CENTRE_ONLY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs = pid_b * BLOCK + tl.arange(0, BLOCK)
    mask_oob = offs < N

    cols = tl.arange(0, 3)
    x_ptrs = x_ptr + offs[:, None] * stride_x_n + cols[None, :]
    x_tile = tl.load(x_ptrs, mask=mask_oob[:, None], other=0.0)
    x0 = x_tile[:, 0]
    x1 = x_tile[:, 1]
    x2 = x_tile[:, 2]

    out_base = pid_s * stride_out_s + offs * stride_out_n
    out_ptr_base = out_ptr + out_base

    if CENTRE_ONLY:
        tl.store(out_ptr_base + 0, x0, mask=mask_oob)
        tl.store(out_ptr_base + 1, x1, mask=mask_oob)
        tl.store(out_ptr_base + 2, x2, mask=mask_oob)
        return

    r_base = pid_s * 9
    r00 = tl.load(r_ptr + r_base + 0)
    r01 = tl.load(r_ptr + r_base + 1)
    r02 = tl.load(r_ptr + r_base + 2)
    r10 = tl.load(r_ptr + r_base + 3)
    r11 = tl.load(r_ptr + r_base + 4)
    r12 = tl.load(r_ptr + r_base + 5)
    r20 = tl.load(r_ptr + r_base + 6)
    r21 = tl.load(r_ptr + r_base + 7)
    r22 = tl.load(r_ptr + r_base + 8)

    t_base = pid_s * 3
    tx = tl.load(t_ptr + t_base + 0)
    ty = tl.load(t_ptr + t_base + 1)
    tz = tl.load(t_ptr + t_base + 2)

    ox = r00 * x0 + r01 * x1 + r02 * x2 + tx
    oy = r10 * x0 + r11 * x1 + r12 * x2 + ty
    oz = r20 * x0 + r21 * x1 + r22 * x2 + tz

    if HAS_MASK:
        m = tl.load(mask_ptr + offs, mask=mask_oob, other=0.0)
        ox = ox * m
        oy = oy * m
        oz = oz * m

    tl.store(out_ptr_base + 0, ox, mask=mask_oob)
    tl.store(out_ptr_base + 1, oy, mask=mask_oob)
    tl.store(out_ptr_base + 2, oz, mask=mask_oob)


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

    if mask is None:
        center = x_input_coords.mean(dim=-2, keepdim=True)
    else:
        m = mask.to(dtype=dtype).unsqueeze(-1)
        center = (x_input_coords * m).sum(dim=-2, keepdim=True) / (m.sum(dim=-2, keepdim=True) + eps)

    x_centered = (x_input_coords - center).contiguous()

    if centre_only:
        return x_centered.unsqueeze(0).expand(n_sample, -1, -1).contiguous()

    R = random_rotation_matrices(n_sample, device=device, dtype=dtype).contiguous()
    T = (s_trans * torch.randn(n_sample, 3, device=device, dtype=dtype)).contiguous()

    N = x_centered.shape[0]
    out = torch.empty((n_sample, N, 3), device=device, dtype=dtype)

    BLOCK = 128
    grid = (n_sample, triton.cdiv(N, BLOCK))

    stride_x_n = x_centered.stride(0)
    stride_out_s = out.stride(0)
    stride_out_n = out.stride(1)

    mask_ptr = None
    has_mask = mask is not None
    if has_mask:
        mask_ptr = mask.to(dtype=dtype).contiguous()
    else:
        mask_ptr = x_centered

    _centre_aug_kernel[grid](
        x_centered, out, R, T, mask_ptr,
        N, stride_x_n, stride_out_s, stride_out_n,
        HAS_MASK=has_mask,
        CENTRE_ONLY=False,
        BLOCK=BLOCK,
        num_warps=4,
        num_stages=3,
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
    torch.manual_seed(42)
    x_input_coords = torch.randn(N_ATOM, 3)
    mask = torch.ones(N_ATOM, dtype=torch.float32)

    return [x_input_coords, mask]


def get_init_inputs():
    return [N_SAMPLE, S_TRANS, CENTRE_ONLY]


if __name__ == "__main__":
    model = Model(*get_init_inputs())
    inputs = get_inputs()
    if torch.cuda.is_available():
        model = model.cuda()
        inputs = [t.cuda() for t in inputs]
    model.eval()
    with torch.no_grad():
        out = model(*inputs)
    print(out.shape)
