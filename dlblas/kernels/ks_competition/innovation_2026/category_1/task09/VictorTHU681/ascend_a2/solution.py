"""Task09 CentreRandomAugmentation — 昇腾 910B3 graph-RNG 形态（主实现）。

真机审计 16/16 全绿（logs/p09_audit_graphrng2.log，hot==cold 逐位 0 差）后
自 _p09_impl_graphrng.py 提升为主文件。

探针裁决（2026-08-24 深夜，logs/p09_*.log）：
- _p09_philox_kernel.py NO-GO：毕昇编译的 uint32 philox（umulhi 路 + u64 路）
  输出全错 → in-kernel philox 形态（BI150 四波技术）在昇腾死刑。
- _p09_graphrng.py 全绿：torch_npu 2.7 V2R5+ 的 graph-safe RNG 成立——
  NPUGraph 可捕获 torch.rand/randn，replay 读 generator 活状态（换 seed /
  预推进 offset 后 replay 均逐位正确，且 replay 会推进 offset，与 eager 语义
  完全一致）→ "aclgraph 不能捕获 RNG" 先验作废。

据此本形态：整 forward（3×rand + randn + 单 triton kernel）一体捕获，
(x_ptr, mask_ptr) 键控 replay。相比 philox 形态更稳：无 offset 簿记、
seed/offset 不进 key（graph 每次 replay 从 generator 读活状态）。

一审 12/23 教训（logs/p09_audit_graphrng.log）：唯一错的是 capture 当次
调用的返回值——侧流预热重跑 RNG 后把脏值写回了同一 out 缓冲。修复：
①预热写独立 scratch 缓冲；②capture 后 gen.set_offset 回拨到 forward 入口
状态（set_offset 已真机验证逐位可回放）；③以 g.replay() 作为 capture 当次
的真实执行——replay 读回拨后的 generator 活状态，产出与 reference 逐位
一致的本次输出。kernel 本体 = 冒烟 PASS 3.58x 的 eager 版原样。
"""

from typing import Optional

import torch
import torch_npu  # noqa: F401  (registers the npu backend)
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
        self._graphs = {}
        self._hot = None

    def forward(self, x_input_coords: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        key = (x_input_coords.data_ptr(),
               mask.data_ptr() if mask is not None else -1)
        hot = self._hot
        if hot is not None and hot[0] == key:
            hot[1]()
            return hot[2]
        return self._miss(x_input_coords, mask, key)

    def _miss(self, x, mask, key):
        n_atom = x.shape[0]
        cached = self._cache.get(n_atom)
        if cached is None:
            block = triton.next_power_of_2(n_atom)
            out = torch.empty(
                (self.n_sample, n_atom, 3), device=x.device, dtype=x.dtype,
            )
            cached = (block, out)
            self._cache[n_atom] = cached
        block, out = cached

        n_sample = self.n_sample
        device = x.device
        dtype = x.dtype
        converted = False
        if mask is None:
            marg = x
            has_mask = False
        else:
            has_mask = True
            if mask.dtype != dtype:
                mask = mask.to(dtype)
                converted = True
            marg = mask

        def _run(dst):
            if self.centre_only:
                # Reference returns before any RNG use in this branch.
                u1 = u2 = u3 = t = x
            else:
                # RNG 调用序列与 reference 逐一对应：rand(n)x3 + randn(n,3)。
                u1 = torch.rand(n_sample, device=device, dtype=dtype)
                u2 = torch.rand(n_sample, device=device, dtype=dtype)
                u3 = torch.rand(n_sample, device=device, dtype=dtype)
                t = torch.randn(n_sample, 3, device=device, dtype=dtype)
            _centre_aug_kernel[self._grid](
                x, marg, u1, u2, u3, t, dst,
                n_atom, self.s_trans, 1e-12,
                HAS_MASK=has_mask, CENTRE_ONLY=self.centre_only,
                BLOCK=block, num_warps=2,
            )

        if converted:
            _run(out)  # mask dtype 转换路径不 capture，直接 eager 真实执行
            return out

        g = self._graphs.get(key)
        if g is None and len(self._graphs) < 4:
            gen = torch.npu.default_generators[torch.npu.current_device()]
            off0 = gen.get_offset()  # forward 入口 RNG 状态
            scratch = torch.empty_like(out)
            s = torch.npu.Stream()
            s.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(s):
                for _ in range(3):
                    _run(scratch)
            torch.npu.current_stream().wait_stream(s)
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                _run(out)
            gen.set_offset(off0)  # 回拨预热/capture 消耗，replay 从入口状态取数
            self._graphs[key] = g
        if g is not None:
            g.replay()  # capture 当次的真实执行：读当前 generator 状态产出本次输出
            self._hot = (key, g.replay, out)
            return out
        _run(out)  # graph 名额用尽的键：普通 eager 真实执行
        return out


# ==========================================
# Hyperparameters & Data Generation
# ==========================================

N_ATOM = 256
N_SAMPLE = 4
S_TRANS = 1.0
CENTRE_ONLY = False


def get_inputs():
    device = 'npu'
    torch.manual_seed(42)

    x_input_coords = torch.randn(N_ATOM, 3, device=device)
    mask = torch.ones(N_ATOM, device=device, dtype=torch.float32)

    return [x_input_coords, mask]


def get_init_inputs():
    return [N_SAMPLE, S_TRANS, CENTRE_ONLY]
