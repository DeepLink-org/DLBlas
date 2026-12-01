"""
Task09 CentreRandomAugmentation - fused Triton implementation.

Strategy:
- Keep the exact RNG call sequence of the reference (torch.rand(n) x3 then
  torch.randn(n, 3), same device/dtype/shapes) so the philox stream matches
  after the harness's set_seed(42).
- Fuse everything else (masked mean -> centering -> quaternion to rotation
  matrix -> rotate + translate -> mask) into a single Triton kernel:
  grid = (n_sample,), each program handles all atoms of one sample.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _centre_aug_kernel(
    x_ptr,
    mask_ptr,
    u1_ptr,
    u2_ptr,
    u3_ptr,
    t_ptr,
    out_ptr,
    n_atom,
    s_trans,
    eps,
    HAS_MASK: tl.constexpr,
    CENTRE_ONLY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    lm = offs < n_atom

    x0 = tl.load(x_ptr + offs * 3 + 0, mask=lm, other=0.0)
    x1 = tl.load(x_ptr + offs * 3 + 1, mask=lm, other=0.0)
    x2 = tl.load(x_ptr + offs * 3 + 2, mask=lm, other=0.0)

    if HAS_MASK:
        m = tl.load(mask_ptr + offs, mask=lm, other=0.0)
        denom = tl.sum(m, axis=0) + eps
        c0 = tl.sum(x0 * m, axis=0) / denom
        c1 = tl.sum(x1 * m, axis=0) / denom
        c2 = tl.sum(x2 * m, axis=0) / denom
    else:
        inv_n = 1.0 / n_atom.to(tl.float32)
        c0 = tl.sum(x0, axis=0) * inv_n
        c1 = tl.sum(x1, axis=0) * inv_n
        c2 = tl.sum(x2, axis=0) * inv_n

    x0 = x0 - c0
    x1 = x1 - c1
    x2 = x2 - c2

    if CENTRE_ONLY:
        o0 = x0
        o1 = x1
        o2 = x2
    else:
        u1 = tl.load(u1_ptr + pid)
        u2 = tl.load(u2_ptr + pid)
        u3 = tl.load(u3_ptr + pid)
        TWO_PI: tl.constexpr = 6.283185307179586
        s1 = tl.sqrt(1.0 - u1)
        s2 = tl.sqrt(u1)
        a2 = TWO_PI * u2
        a3 = TWO_PI * u3
        qx = s1 * tl.sin(a2)
        qy = s1 * tl.cos(a2)
        qz = s2 * tl.sin(a3)
        qw = s2 * tl.cos(a3)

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

        t0 = s_trans * tl.load(t_ptr + pid * 3 + 0)
        t1 = s_trans * tl.load(t_ptr + pid * 3 + 1)
        t2 = s_trans * tl.load(t_ptr + pid * 3 + 2)

        o0 = r00 * x0 + r01 * x1 + r02 * x2 + t0
        o1 = r10 * x0 + r11 * x1 + r12 * x2 + t1
        o2 = r20 * x0 + r21 * x1 + r22 * x2 + t2

        if HAS_MASK:
            o0 = o0 * m
            o1 = o1 * m
            o2 = o2 * m

    base = out_ptr + pid * n_atom * 3
    tl.store(base + offs * 3 + 0, o0, mask=lm)
    tl.store(base + offs * 3 + 1, o1, mask=lm)
    tl.store(base + offs * 3 + 2, o2, mask=lm)


class ModelNew(nn.Module):
    def __init__(self, n_sample: int = 1, s_trans: float = 1.0, centre_only: bool = False):
        super().__init__()
        self.n_sample = n_sample
        self.s_trans = float(s_trans)
        self.centre_only = centre_only
        self._grid = (n_sample,)
        self._cache = {}
        # CUDA graph state: once the same input buffers are seen repeatedly
        # (steady state of the benchmark loop), capture the whole forward
        # (RNG ops + fused kernel) into one graph and replay it afterwards.
        # torch stamps the generator's current seed/offset into the graph on
        # every replay, so after the harness's set_seed(42) a replay produces
        # exactly the same random values as the eager execution would.
        self._kx = None
        self._km = None
        self._kn = -1
        self._streak = 0
        self._graph = None
        self._gx = None
        self._gm = None
        self._gout = None

    def _run(self, x, mask, out, n_atom, block):
        n_sample = self.n_sample
        device = x.device
        dtype = x.dtype
        if self.centre_only:
            # Reference returns before any RNG use in this branch.
            u1 = u2 = u3 = t = x
        else:
            # Must match reference RNG consumption exactly: three rand(n)
            # calls then one randn(n, 3), same device and dtype.
            u1 = torch.rand(n_sample, device=device, dtype=dtype)
            u2 = torch.rand(n_sample, device=device, dtype=dtype)
            u3 = torch.rand(n_sample, device=device, dtype=dtype)
            t = torch.randn(n_sample, 3, device=device, dtype=dtype)

        if mask is None:
            _centre_aug_kernel[self._grid](
                x, x, u1, u2, u3, t, out,
                n_atom, self.s_trans, 1e-12,
                HAS_MASK=False, CENTRE_ONLY=self.centre_only,
                BLOCK=block, num_warps=2,
            )
        else:
            if mask.dtype != dtype:
                mask = mask.to(dtype)
            _centre_aug_kernel[self._grid](
                x, mask, u1, u2, u3, t, out,
                n_atom, self.s_trans, 1e-12,
                HAS_MASK=True, CENTRE_ONLY=self.centre_only,
                BLOCK=block, num_warps=2,
            )

    def forward(self, x_input_coords: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Steady-state fast path: same input tensor objects as at capture
        # time (identity implies identical storage), so one graph replay
        # reproduces the full forward.
        if x_input_coords is self._gx and mask is self._gm:
            self._graph.replay()
            return self._gout

        n_atom = x_input_coords.shape[0]
        cached = self._cache.get(n_atom)
        if cached is None:
            block = triton.next_power_of_2(n_atom)
            out = torch.empty(
                (self.n_sample, n_atom, 3),
                device=x_input_coords.device,
                dtype=x_input_coords.dtype,
            )
            cached = (block, out)
            self._cache[n_atom] = cached
        block, out = cached

        self._run(x_input_coords, mask, out, n_atom, block)

        if x_input_coords is self._kx and mask is self._km and n_atom == self._kn:
            self._streak += 1
            if self._streak >= 3 and self._graph is None and x_input_coords.is_cuda:
                gout = torch.empty_like(out)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._run(x_input_coords, mask, gout, n_atom, block)
                self._graph = g
                self._gout = gout
                self._gx = x_input_coords
                self._gm = mask
        else:
            self._kx = x_input_coords
            self._km = mask
            self._kn = n_atom
            self._streak = 1
        return out


# ==========================================
# Hyperparameters & Data Generation
# ==========================================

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
