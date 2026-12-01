# Cambricon MLU590-M9D evaluation reference.
import math
from typing import Optional

import torch
import torch.nn as nn
import torch_mlu

# Try to import Triton; we will use it opportunistically when available on supported devices.
try:
    import triton
    import triton.language as tl
    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False


def random_rotation_matrices(
    n: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    u1 = torch.rand(n, device=device, dtype=dtype)
    u2 = torch.rand(n, device=device, dtype=dtype)
    u3 = torch.rand(n, device=device, dtype=dtype)

    a2 = 2 * math.pi * u2
    a3 = 2 * math.pi * u3
    sqrt1mu1 = torch.sqrt(1 - u1)
    sqru1 = torch.sqrt(u1)

    q1 = sqrt1mu1 * torch.sin(a2)
    q2 = sqrt1mu1 * torch.cos(a2)
    q3 = sqru1 * torch.sin(a3)
    q4 = sqru1 * torch.cos(a3)
    x, y, z, w = q1, q2, q3, q4

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    return torch.stack(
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


# Triton kernel: apply per-sample 3x3 rotation and 3D translation to a batch of N points.
# Grid: (S, ceil_div(N, BLOCK))
@triton.jit
def _rot_trans_kernel(
    x_ptr,             # *f32 [N, 3]
    r_ptr,             # *f32 [S, 3, 3]
    t_ptr,             # *f32 [S, 3]
    m_ptr,             # *f32 [N] (ignored if HAS_MASK == 0)
    o_ptr,             # *f32 [S, N, 3]
    N: tl.constexpr,   # number of points
    stride_x_n, stride_x_c,
    stride_r_s, stride_r_i, stride_r_j,
    stride_t_s, stride_t_c,
    stride_o_s, stride_o_n, stride_o_c,
    HAS_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask_n = offs_n < N

    # Load input points x: shape (BLOCK,)
    x0 = tl.load(x_ptr + offs_n * stride_x_n + 0 * stride_x_c, mask=mask_n, other=0.0)
    x1 = tl.load(x_ptr + offs_n * stride_x_n + 1 * stride_x_c, mask=mask_n, other=0.0)
    x2 = tl.load(x_ptr + offs_n * stride_x_n + 2 * stride_x_c, mask=mask_n, other=0.0)

    # Load rotation matrix R for sample pid_s
    base_r = r_ptr + pid_s * stride_r_s
    r00 = tl.load(base_r + 0 * stride_r_i + 0 * stride_r_j)
    r01 = tl.load(base_r + 0 * stride_r_i + 1 * stride_r_j)
    r02 = tl.load(base_r + 0 * stride_r_i + 2 * stride_r_j)
    r10 = tl.load(base_r + 1 * stride_r_i + 0 * stride_r_j)
    r11 = tl.load(base_r + 1 * stride_r_i + 1 * stride_r_j)
    r12 = tl.load(base_r + 1 * stride_r_i + 2 * stride_r_j)
    r20 = tl.load(base_r + 2 * stride_r_i + 0 * stride_r_j)
    r21 = tl.load(base_r + 2 * stride_r_i + 1 * stride_r_j)
    r22 = tl.load(base_r + 2 * stride_r_i + 2 * stride_r_j)

    # Load translation t for sample pid_s
    base_t = t_ptr + pid_s * stride_t_s
    t0 = tl.load(base_t + 0 * stride_t_c)
    t1 = tl.load(base_t + 1 * stride_t_c)
    t2 = tl.load(base_t + 2 * stride_t_c)

    # Compute y = R * x + t
    y0 = r00 * x0 + r01 * x1 + r02 * x2 + t0
    y1 = r10 * x0 + r11 * x1 + r12 * x2 + t1
    y2 = r20 * x0 + r21 * x1 + r22 * x2 + t2

    # Optional elementwise mask per point
    if HAS_MASK:
        m = tl.load(m_ptr + offs_n, mask=mask_n, other=0.0)
        y0 = y0 * m
        y1 = y1 * m
        y2 = y2 * m

    # Store results
    base_o = o_ptr + pid_s * stride_o_s
    tl.store(base_o + offs_n * stride_o_n + 0 * stride_o_c, y0, mask=mask_n)
    tl.store(base_o + offs_n * stride_o_n + 1 * stride_o_c, y1, mask=mask_n)
    tl.store(base_o + offs_n * stride_o_n + 2 * stride_o_c, y2, mask=mask_n)


def _can_use_triton(x: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor, mask: Optional[torch.Tensor]) -> bool:
    # We only use the Triton kernel when Triton is available and tensors are on a supported device/dtype.
    if not _TRITON_AVAILABLE:
        return False
    # Triton currently targets CUDA-class accelerators; avoid on MLU/CPU.
    if x.device.type != "cuda":
        return False
    # Restrict to float32 for numerical parity and broad support.
    if x.dtype != torch.float32 or rotation.dtype != torch.float32 or translation.dtype != torch.float32:
        return False
    if mask is not None and mask.dtype not in (torch.float32,):
        return False
    return True


def _apply_rot_trans_triton(
    x_centered: torch.Tensor,      # [N, 3]
    rotation: torch.Tensor,        # [S, 3, 3]
    translation: torch.Tensor,     # [S, 3]
    mask: Optional[torch.Tensor],  # [N] or None
) -> torch.Tensor:
    S = rotation.shape[0]
    N = x_centered.shape[0]
    dtype = x_centered.dtype
    device = x_centered.device

    # Ensure contiguous layouts for predictable strides
    x_c = x_centered.contiguous()
    r = rotation.contiguous()
    t = translation.contiguous()

    out = torch.empty((S, N, 3), device=device, dtype=dtype)

    stride_x_n, stride_x_c = x_c.stride()
    stride_r_s, stride_r_i, stride_r_j = r.stride()
    stride_t_s, stride_t_c = t.stride()
    stride_o_s, stride_o_n, stride_o_c = out.stride()

    BLOCK = 128
    grid = (S, triton.cdiv(N, BLOCK))
    has_mask = mask is not None
    m_ptr = (mask.contiguous() if has_mask else x_c)  # dummy pointer if mask is None

    _rot_trans_kernel[grid](
        x_c, r, t, m_ptr, out,
        N,
        stride_x_n, stride_x_c,
        stride_r_s, stride_r_i, stride_r_j,
        stride_t_s, stride_t_c,
        stride_o_s, stride_o_n, stride_o_c,
        HAS_MASK=has_mask,
        BLOCK=BLOCK,
        num_warps=4,
        num_stages=2,
    )
    return out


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
        center = (x_input_coords * m).sum(
            dim=-2, keepdim=True
        ) / (m.sum(dim=-2, keepdim=True) + eps)
    x_centered = x_input_coords - center

    if centre_only:
        # Exact semantics: return expanded centered coordinates without applying mask.
        return x_centered.unsqueeze(0).expand(n_sample, -1, -1).contiguous()

    # Generate per-sample random rotation and translation on the same device/dtype
    rotation = random_rotation_matrices(
        n_sample, device=device, dtype=dtype
    )
    translation = s_trans * torch.randn(
        n_sample, 3, device=device, dtype=dtype
    )

    # Fast path: Triton fused kernel when available and supported
    if _can_use_triton(x_centered, rotation, translation, mask):
        out = _apply_rot_trans_triton(x_centered, rotation, translation, mask)
    else:
        # Vectorized PyTorch path: y = R * x + t
        # rotation: [S, 3, 3], x_centered: [N, 3] -> [S, N, 3] via batched matmul
        out = torch.matmul(x_centered, rotation.transpose(1, 2))
        out = out + translation[:, None, :]

        if mask is not None:
            out = out * mask.to(dtype=dtype)[None, :, None]

    return out


class ModelNew(nn.Module):
    def __init__(
        self,
        n_sample: int = 1,
        s_trans: float = 1.0,
        centre_only: bool = False,
    ):
        super().__init__()
        self.n_sample = n_sample
        self.s_trans = s_trans
        self.centre_only = centre_only

    def forward(
        self,
        x_input_coords: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return centre_random_augmentation(
            x_input_coords=x_input_coords,
            n_sample=self.n_sample,
            s_trans=self.s_trans,
            centre_only=self.centre_only,
            mask=mask,
        )


N_ATOM = 256
N_SAMPLE = 4
S_TRANS = 1.0
CENTRE_ONLY = False


def get_inputs():
    torch.manual_seed(42)
    x_input_coords = torch.randn(N_ATOM, 3, device="mlu")
    mask = torch.ones(N_ATOM, device="mlu", dtype=torch.float32)
    return [x_input_coords, mask]


def get_init_inputs():
    return [N_SAMPLE, S_TRANS, CENTRE_ONLY]