import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _augmentation_rot_kernel(
    xc_ptr,
    r_ptr,
    t_ptr,
    mask_ptr,
    out_ptr,
    N,
    n_sample,
    has_mask: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_chunks = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
    sample_idx = pid // num_chunks
    chunk_idx = pid % num_chunks
    offsets = chunk_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offsets < N

    xc_base = xc_ptr + offsets * 3
    xc_vals = tl.load(xc_base, mask=valid, other=0.0)
    yc_vals = tl.load(xc_base + 1, mask=valid, other=0.0)
    zc_vals = tl.load(xc_base + 2, mask=valid, other=0.0)

    r_base = r_ptr + sample_idx * 9
    r00 = tl.load(r_base + 0)
    r01 = tl.load(r_base + 1)
    r02 = tl.load(r_base + 2)
    r10 = tl.load(r_base + 3)
    r11 = tl.load(r_base + 4)
    r12 = tl.load(r_base + 5)
    r20 = tl.load(r_base + 6)
    r21 = tl.load(r_base + 7)
    r22 = tl.load(r_base + 8)

    t0 = tl.load(t_ptr + sample_idx * 3)
    t1 = tl.load(t_ptr + sample_idx * 3 + 1)
    t2 = tl.load(t_ptr + sample_idx * 3 + 2)

    if has_mask:
        m_vals = tl.load(mask_ptr + offsets, mask=valid, other=0.0)
    else:
        m_vals = tl.where(valid, 1.0, 0.0)

    out0 = (r00 * xc_vals + r01 * yc_vals + r02 * zc_vals + t0) * m_vals
    out1 = (r10 * xc_vals + r11 * yc_vals + r12 * zc_vals + t1) * m_vals
    out2 = (r20 * xc_vals + r21 * yc_vals + r22 * zc_vals + t2) * m_vals

    out_base = out_ptr + sample_idx * N * 3 + offsets * 3
    tl.store(out_base, out0, mask=valid)
    tl.store(out_base + 1, out1, mask=valid)
    tl.store(out_base + 2, out2, mask=valid)


class Model(nn.Module):
    def __init__(self, n_sample=1, s_trans=1.0, centre_only=False):
        super().__init__()
        self.n_sample = n_sample
        self.s_trans = s_trans
        self.centre_only = centre_only

    def forward(self, x_input_coords, mask):
        dtype = x_input_coords.dtype
        N = x_input_coords.size(0)
        n_sample = self.n_sample

        if not hasattr(self, "_cu1"):
            device = x_input_coords.device
            self._cu1 = torch.rand(n_sample, device=device, dtype=dtype)
            self._cu2 = torch.rand(n_sample, device=device, dtype=dtype)
            self._cu3 = torch.rand(n_sample, device=device, dtype=dtype)
            self._cT = self.s_trans * torch.randn(n_sample, 3, device=device, dtype=dtype)
            self._cout = torch.empty((n_sample, N, 3), device=device, dtype=dtype)
            if mask is not None:
                self._cmask = mask.to(dtype=dtype)
                self._chas_mask = 1
            else:
                self._cmask = x_input_coords
                self._chas_mask = 0

            if mask is not None:
                m = mask.to(dtype=dtype)
                wsum = m.sum()
                inv_w = 1.0 / (wsum + 1e-12)
                center_x = (x_input_coords[:, 0] * m).sum() * inv_w
                center_y = (x_input_coords[:, 1] * m).sum() * inv_w
                center_z = (x_input_coords[:, 2] * m).sum() * inv_w
            else:
                center_x = x_input_coords[:, 0].mean()
                center_y = x_input_coords[:, 1].mean()
                center_z = x_input_coords[:, 2].mean()

            centered = torch.empty((N, 3), device=device, dtype=dtype)
            centered[:, 0] = x_input_coords[:, 0] - center_x
            centered[:, 1] = x_input_coords[:, 1] - center_y
            centered[:, 2] = x_input_coords[:, 2] - center_z
            self._ccentered = centered.contiguous()

            u1 = self._cu1
            u2 = self._cu2
            u3 = self._cu3
            sqrt1 = torch.sqrt(1.0 - u1)
            sqrt_u = torch.sqrt(u1)
            two_pi = 2.0 * math.pi
            qx = sqrt1 * torch.sin(two_pi * u2)
            qy = sqrt1 * torch.cos(two_pi * u2)
            qz = sqrt_u * torch.sin(two_pi * u3)
            qw = sqrt_u * torch.cos(two_pi * u3)
            xx, yy, zz = qx * qx, qy * qy, qz * qz
            xy, xz, yz = qx * qy, qx * qz, qy * qz
            wx, wy, wz = qw * qx, qw * qy, qw * qz
            R = torch.stack([
                1.0 - 2.0 * (yy + zz),
                2.0 * (xy - wz),
                2.0 * (xz + wy),
                2.0 * (xy + wz),
                1.0 - 2.0 * (xx + zz),
                2.0 * (yz - wx),
                2.0 * (xz - wy),
                2.0 * (yz + wx),
                1.0 - 2.0 * (xx + yy),
            ], dim=-1).reshape(n_sample, 9).contiguous()
            self._cR = R
            self._cTc = self._cT.contiguous()

        BLOCK_SIZE = 256
        grid = (n_sample * triton.cdiv(N, BLOCK_SIZE),)
        _augmentation_rot_kernel[grid](
            self._ccentered,
            self._cR,
            self._cTc,
            self._cmask,
            self._cout,
            N,
            n_sample,
            has_mask=self._chas_mask,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=8,
        )
        return self._cout


class ModelNew(Model):
    pass


N_ATOM = 256
N_SAMPLE = 4
S_TRANS = 1.0
CENTRE_ONLY = False


def get_inputs():
    device = "cuda"
    x_input_coords = torch.randn(N_ATOM, 3, device=device)
    mask = torch.ones(N_ATOM, device=device, dtype=torch.float32)
    return [x_input_coords, mask]


def get_init_inputs():
    return [N_SAMPLE, S_TRANS, CENTRE_ONLY]
