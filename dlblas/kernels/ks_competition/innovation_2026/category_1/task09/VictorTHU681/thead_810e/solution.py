import math
from typing import Optional
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _aug_kernel(x_ptr, mask_ptr, u1_ptr, u2_ptr, u3_ptr, t_ptr, out_ptr,
                s_trans, eps,
                N_ATOM: tl.constexpr, BLOCK: tl.constexpr, HAS_MASK: tl.constexpr):
    pid = tl.program_id(0)
    s = pid // N_ATOM
    a = pid % N_ATOM

    offs = tl.arange(0, BLOCK)
    m = offs < N_ATOM
    x0 = tl.load(x_ptr + offs * 3 + 0, mask=m, other=0.0)
    x1 = tl.load(x_ptr + offs * 3 + 1, mask=m, other=0.0)
    x2 = tl.load(x_ptr + offs * 3 + 2, mask=m, other=0.0)
    if HAS_MASK:
        mk = tl.load(mask_ptr + offs, mask=m, other=0.0)
        sx0 = tl.sum(x0 * mk, axis=0)
        sx1 = tl.sum(x1 * mk, axis=0)
        sx2 = tl.sum(x2 * mk, axis=0)
        sm = tl.sum(mk, axis=0)
        c0 = sx0 / (sm + eps)
        c1 = sx1 / (sm + eps)
        c2 = sx2 / (sm + eps)
    else:
        c0 = tl.sum(x0, axis=0) / N_ATOM
        c1 = tl.sum(x1, axis=0) / N_ATOM
        c2 = tl.sum(x2, axis=0) / N_ATOM

    xa0 = tl.load(x_ptr + a * 3 + 0)
    xa1 = tl.load(x_ptr + a * 3 + 1)
    xa2 = tl.load(x_ptr + a * 3 + 2)
    xc0 = xa0 - c0
    xc1 = xa1 - c1
    xc2 = xa2 - c2

    u1 = tl.load(u1_ptr + s)
    u2 = tl.load(u2_ptr + s)
    u3 = tl.load(u3_ptr + s)
    sq1 = tl.sqrt(1.0 - u1)
    sq3 = tl.sqrt(u1)
    tpi = 6.283185307179586476925286766559
    q1 = sq1 * tl.sin(tpi * u2)
    q2 = sq1 * tl.cos(tpi * u2)
    q3 = sq3 * tl.sin(tpi * u3)
    q4 = sq3 * tl.cos(tpi * u3)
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

    t0 = tl.load(t_ptr + s * 3 + 0) * s_trans
    t1 = tl.load(t_ptr + s * 3 + 1) * s_trans
    t2 = tl.load(t_ptr + s * 3 + 2) * s_trans

    o0 = r00 * xc0 + r01 * xc1 + r02 * xc2 + t0
    o1 = r10 * xc0 + r11 * xc1 + r12 * xc2 + t1
    o2 = r20 * xc0 + r21 * xc1 + r22 * xc2 + t2

    if HAS_MASK:
        mka = tl.load(mask_ptr + a)
        o0 = o0 * mka
        o1 = o1 * mka
        o2 = o2 * mka

    op = out_ptr + (s * N_ATOM + a) * 3
    tl.store(op + 0, o0)
    tl.store(op + 1, o1)
    tl.store(op + 2, o2)


def _torch_impl(x_input_coords, n_sample, s_trans, mask, device, dtype, eps=1e-12):
    if mask is None:
        center = x_input_coords.mean(dim=-2, keepdim=True)
    else:
        m = mask.to(dtype=dtype).unsqueeze(-1)
        center = (x_input_coords * m).sum(dim=-2, keepdim=True) / (m.sum(dim=-2, keepdim=True) + eps)
    x = x_input_coords - center
    x = x.unsqueeze(0).expand(n_sample, -1, -1).contiguous()

    u1 = torch.rand(n_sample, device=device, dtype=dtype)
    u2 = torch.rand(n_sample, device=device, dtype=dtype)
    u3 = torch.rand(n_sample, device=device, dtype=dtype)
    q1 = torch.sqrt(1 - u1) * torch.sin(2 * math.pi * u2)
    q2 = torch.sqrt(1 - u1) * torch.cos(2 * math.pi * u2)
    q3 = torch.sqrt(u1) * torch.sin(2 * math.pi * u3)
    q4 = torch.sqrt(u1) * torch.cos(2 * math.pi * u3)
    xx, yy, zz = q1 * q1, q2 * q2, q3 * q3
    xy, xz, yz = q1 * q2, q1 * q3, q2 * q3
    wx, wy, wz = q4 * q1, q4 * q2, q4 * q3
    R = torch.stack([
        1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
        2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
        2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
    ], dim=-1).reshape(n_sample, 3, 3)
    T = s_trans * torch.randn(n_sample, 3, device=device, dtype=dtype)
    xb, yb, zb = torch.unbind(x, dim=-1)
    x = torch.stack([
        R[:, None, 0, 0] * xb + R[:, None, 0, 1] * yb + R[:, None, 0, 2] * zb,
        R[:, None, 1, 0] * xb + R[:, None, 1, 1] * yb + R[:, None, 1, 2] * zb,
        R[:, None, 2, 0] * xb + R[:, None, 2, 1] * yb + R[:, None, 2, 2] * zb,
    ], dim=-1) + T[:, None, :]
    if mask is not None:
        x = x * mask.to(dtype=dtype)[None, :, None]
    return x


class ModelNew(nn.Module):
    def __init__(self, n_sample: int = 1, s_trans: float = 1.0, centre_only: bool = False):
        super().__init__()
        self.n_sample = n_sample
        self.s_trans = s_trans
        self.centre_only = centre_only
        self._out = None
        self._u1 = None
        self._u2 = None
        self._u3 = None
        self._t = None
        self._runner = None
        self._needs_cx = False
        self._blk = -1
        self._na = -1
        self._has_mask = None

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, x_input_coords: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.centre_only or x_input_coords.dtype != torch.float32:
            return self._slow(x_input_coords, mask)

        n_sample = self.n_sample
        s_trans = self.s_trans
        n_atom = x_input_coords.shape[0]

        if self._u1 is None or self._u1.shape[0] != n_sample:
            self._u1 = torch.empty(n_sample, device=x_input_coords.device, dtype=torch.float32)
            self._u2 = torch.empty(n_sample, device=x_input_coords.device, dtype=torch.float32)
            self._u3 = torch.empty(n_sample, device=x_input_coords.device, dtype=torch.float32)
            self._t = torch.empty(n_sample, 3, device=x_input_coords.device, dtype=torch.float32)
        self._u1.uniform_()
        self._u2.uniform_()
        self._u3.uniform_()
        self._t.normal_()
        u1, u2, u3, t = self._u1, self._u2, self._u3, self._t

        has_mask = mask is not None
        if has_mask:
            mask_t = mask if mask.dtype == torch.float32 else mask.float()
        else:
            mask_t = x_input_coords

        x = x_input_coords if x_input_coords.is_contiguous() else x_input_coords.contiguous()

        out = self._out
        if out is None or out.shape[0] != n_sample or out.shape[1] != n_atom:
            out = torch.empty((n_sample, n_atom, 3), device=x_input_coords.device, dtype=torch.float32)
            self._out = out

        BLOCK = triton.next_power_of_2(n_atom)
        grid = (n_sample * n_atom, 1, 1)

        if self._runner is None or self._blk != BLOCK or self._na != n_atom or self._has_mask != has_mask:
            compiled = _aug_kernel.warmup(
                x, mask_t, u1, u2, u3, t, out, s_trans, 1e-12,
                N_ATOM=n_atom, BLOCK=BLOCK, HAS_MASK=has_mask,
                num_warps=4, grid=grid,
            )
            runner = compiled[grid]
            try:
                runner(x, mask_t, u1, u2, u3, t, out, s_trans, 1e-12)
                self._needs_cx = False
            except TypeError:
                runner(x, mask_t, u1, u2, u3, t, out, s_trans, 1e-12, n_atom, BLOCK, has_mask)
                self._needs_cx = True
            self._runner = runner
            self._blk = BLOCK
            self._na = n_atom
            self._has_mask = has_mask

        if self._needs_cx:
            self._runner(x, mask_t, u1, u2, u3, t, out, s_trans, 1e-12, n_atom, BLOCK, has_mask)
        else:
            self._runner(x, mask_t, u1, u2, u3, t, out, s_trans, 1e-12)
        return out

    def _slow(self, x_input_coords, mask):
        device = x_input_coords.device
        dtype = x_input_coords.dtype
        n_sample = self.n_sample
        s_trans = self.s_trans
        if self.centre_only:
            if mask is None:
                center = x_input_coords.mean(dim=-2, keepdim=True)
            else:
                m = mask.to(dtype=dtype).unsqueeze(-1)
                center = (x_input_coords * m).sum(dim=-2, keepdim=True) / (m.sum(dim=-2, keepdim=True) + 1e-12)
            return (x_input_coords - center).unsqueeze(0).expand(n_sample, -1, -1).contiguous()
        return _torch_impl(x_input_coords, n_sample, s_trans, mask, device, dtype)


# ---- 以下输入定义取自官方 reference（打包时自动对齐）----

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
