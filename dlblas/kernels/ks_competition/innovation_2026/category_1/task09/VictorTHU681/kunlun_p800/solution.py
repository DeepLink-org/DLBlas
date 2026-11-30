"""Task09 CentreRandomAugmentation — 昆仑芯 P800（flagtree 0.5.1+xpu3.0）盲交变体。

从 impl30/task09_centre_random_augmentation.py 出发，按 notes/flaggems_xpu.md
铁律改造：
- 输出改写进 [n_sample, 3, n_atom] 连续缓冲（每 program 三条连续 store），
  forward 返回其 permute(0,2,1) 视图 —— 值/形状/dtype 与 reference 完全一致，
  allclose 与 stride 无关；store 侧零离散访问、零 mask（n_atom=256 为
  2 的幂时 EVEN 分支彻底消 mask）；
- 行基址提升进标量指针；BLOCK=next_pow2(n_atom) ≤ 8192；去 num_warps。
RNG 序列与 reference 完全一致（rand×3 + randn(n,3)，torch 生成后传入 kernel）。
sin/cos/sqrt 纯向量管线 libdevice，无 SDNN 查表。
CUDA 上该形态照常正确（A100 trt30 验证口径）。

v2（性能打磨，2026-08-23）：稳态改走 CompiledKernel 裸 runner 直调
（task03 验证的技术：首调标准 JIT 编译后缓存 ck[grid] runner + stream，
跳过 JIT run 的 ~25μs 稳态分发；triton 3.0 launcher 只收非 constexpr 实参）。
u1/u2/u3/t 每次 forward 都是新张量，作为实参逐次传给 runner，无指针失配。
4 个 torch RNG 调用是 AGENTS.md 红线（顺序/形状必须与 reference 一致），不可省。
真机 13.83x（v1=202μs）。

v3（真机迭代，2026-08-23）：删 host 转置 eager op（~38μs），kernel 改
stride-3 affine load 直读原始 [n_atom,3] 交错布局——真机 PASS 且不减速
（数据仅 3KB，离散读“量小无碍”与 task08 lane load 同证；注意 %-索引
gather load 在 task10 真机错值，但 stride 常数的 affine 交错 load 无恙）。
17.51x，v1=163.8μs。地板论证：4 RNG eager（~120μs，语义红线不可省）+
harness ~27 + 单 launch 裸分发 ~17 ≈ 164μs——已贴死 RNG 结构地板，
kernel 本体近乎免费，勿再打这题。
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.runtime import driver


@triton.jit
def _centre_aug_kernel(
    x_ptr,
    mask_ptr,   # [n_atom] fp32
    u1_ptr,
    u2_ptr,
    u3_ptr,
    t_ptr,
    out_ptr,    # [n_sample, 3, n_atom] fp32 (permuted view returned by host)
    n_atom,
    s_trans,
    eps,
    HAS_MASK: tl.constexpr,
    CENTRE_ONLY: tl.constexpr,
    EVEN: tl.constexpr,     # BLOCK == n_atom: no masks at all
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    o3 = offs * 3

    if EVEN:
        lm = None
        x0 = tl.load(x_ptr + o3)
        x1 = tl.load(x_ptr + o3 + 1)
        x2 = tl.load(x_ptr + o3 + 2)
    else:
        lm = offs < n_atom
        x0 = tl.load(x_ptr + o3, mask=lm, other=0.0)
        x1 = tl.load(x_ptr + o3 + 1, mask=lm, other=0.0)
        x2 = tl.load(x_ptr + o3 + 2, mask=lm, other=0.0)

    if HAS_MASK:
        if EVEN:
            m = tl.load(mask_ptr + offs)
        else:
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

    # Output is [n_sample, 3, n_atom]: three contiguous row stores per
    # program (host returns the permuted view).
    ob = out_ptr + pid * 3 * n_atom
    if EVEN:
        tl.store(ob + offs, o0)
        tl.store(ob + n_atom + offs, o1)
        tl.store(ob + 2 * n_atom + offs, o2)
    else:
        tl.store(ob + offs, o0, mask=lm)
        tl.store(ob + n_atom + offs, o1, mask=lm)
        tl.store(ob + 2 * n_atom + offs, o2, mask=lm)


class ModelNew(nn.Module):
    def __init__(self, n_sample: int = 1, s_trans: float = 1.0, centre_only: bool = False):
        super().__init__()
        self.n_sample = n_sample
        self.s_trans = float(s_trans)
        self.centre_only = centre_only
        self._grid = (n_sample,)
        self._st = {}

    def forward(self, x_input_coords: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        n_atom = x_input_coords.shape[0]
        n_sample = self.n_sample
        device = x_input_coords.device
        dtype = x_input_coords.dtype
        if self.centre_only:
            # Reference returns before any RNG use in this branch.
            u1 = u2 = u3 = t = x_input_coords
        else:
            # Must match reference RNG consumption exactly: three rand(n)
            # calls then one randn(n, 3), same device and dtype.
            u1 = torch.rand(n_sample, device=device, dtype=dtype)
            u2 = torch.rand(n_sample, device=device, dtype=dtype)
            u3 = torch.rand(n_sample, device=device, dtype=dtype)
            t = torch.randn(n_sample, 3, device=device, dtype=dtype)

        x = x_input_coords.contiguous()  # 评测输入本就连续：无设备 op

        has_mask = mask is not None
        if has_mask and mask.dtype != dtype:
            mask = mask.to(dtype)
        marg = mask if has_mask else x

        st = self._st.get((n_atom, has_mask))
        if st is not None:
            # 稳态：裸 runner 直调（编译产物 + stream 已缓存）。
            runner, stream, buf, out_view = st
            runner(x, marg, u1, u2, u3, t, buf,
                   n_atom, self.s_trans, 1e-12, stream=stream)
            return out_view

        block = triton.next_power_of_2(n_atom)
        buf = torch.empty((n_sample, 3, n_atom), device=device, dtype=dtype)
        out_view = buf.permute(0, 2, 1)
        # 首调：标准 JIT 路径完成编译 + 实际执行，随后捕获裸 runner。
        ck = _centre_aug_kernel[self._grid](
            x, marg, u1, u2, u3, t, buf,
            n_atom, self.s_trans, 1e-12,
            HAS_MASK=has_mask, CENTRE_ONLY=self.centre_only,
            EVEN=(block == n_atom), BLOCK=block, num_stages=1,
        )
        stream = driver.active.get_current_stream(
            driver.active.get_current_device())
        # runner 参数 = 声明序的非 constexpr 实参（3.0 launcher 不收 constexpr）
        self._st[(n_atom, has_mask)] = (
            ck[(n_sample, 1, 1)], stream, buf, out_view)
        return out_view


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
