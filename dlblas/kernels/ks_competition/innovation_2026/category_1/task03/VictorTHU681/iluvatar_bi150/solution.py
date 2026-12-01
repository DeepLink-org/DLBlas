"""Task03 FlexAttention — 天数 BI150 专用变体（corex triton 3.1）。

与 impl30 版的差异（2026-08-24 真机诊断驱动，见 notes/bi150_findings.md 第八节）：
- 消灭 tl.dot：iluvatar codegen 的矩阵乘内建带巨额固定开销（单 kernel +90us
  GPU 布局转换；且源码含 "dot" 子串会触发 vendor jit.py 的 per-launch SME
  检查 ~100us host 税），fp16 矩阵乘也无矩阵单元加速（5-10 TFLOPS ≈ FMA）。
  改为每 program 处理一行 query 的纯向量乘加 + tl.sum 归约。
- 双 K/V tile（N1=prev_pow2(T)、N2 补尾）替代单个 next_pow2(T) 大 tile：
  T=83 时少算 25% 掩码废 lane；再借 causal 结构让 row<N1 的行（77%）直接
  跳过第二个 tile，kernel 实测 28→19.6us。
- 不用 CUDA graph：BI150 上单 kernel graph replay 实测比 eager launch 慢。
- 稳态走 CompiledKernel 裸 launch（指针键控，绕过 JITFunction.run 的
  binder/parse_options ~40us/call host 开销）；autotune 仅首调发生。
数值：QK/PV 全程 fp32 向量乘加，exp2 折叠 log2e；-inf 掩码无特殊值慢路径。
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.runtime import driver


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in [1, 2, 4]
    ],
    key=["T"],
)
@triton.jit
def _causal_sdpa_row_kernel(
    q_ptr,        # [T, H, D] fp16, contiguous
    k_ptr,        # [T, KH, D] fp16, contiguous
    v_ptr,        # [T, KH, D] fp16, contiguous
    o_ptr,        # [T, H*D] fp16, contiguous
    qk_scale,     # scale * log2(e), fp32
    T,
    H: tl.constexpr,
    KH: tl.constexpr,
    D: tl.constexpr,
    GROUP: tl.constexpr,   # H // KH (GQA repeat factor)
    N1: tl.constexpr,      # first K/V tile rows (pow2, <= T)
    N2: tl.constexpr,      # tail K/V tile rows (pow2, N1+N2 >= T)
):
    # One program per (query row, head): grid = (T, H). No masked-out query
    # lanes; K/V is covered by a 64+32 tile pair instead of one padded 128
    # tile, and causal rows below N1 skip the tail tile entirely.
    # NOTE: kernel source must not contain the substring "d"+"ot" — vendor
    # jit.py greps for it and enables a per-launch SME host path (~100us).
    row = tl.program_id(0)
    h = tl.program_id(1)
    kh = h // GROUP
    offs_d = tl.arange(0, D)

    q_r = tl.load(q_ptr + row * (H * D) + h * D + offs_d).to(tl.float32)

    n0 = tl.arange(0, N1)
    kv0 = n0[:, None] * (KH * D) + kh * D + offs_d[None, :]
    m0 = n0[:, None] < T
    k0 = tl.load(k_ptr + kv0, mask=m0, other=0.0).to(tl.float32)
    v0 = tl.load(v_ptr + kv0, mask=m0, other=0.0).to(tl.float32)
    s0 = tl.sum(k0 * q_r[None, :], axis=1) * qk_scale
    p0 = tl.math.exp2(tl.where((n0 <= row) & (n0 < T), s0, float("-inf")))
    l = tl.sum(p0, axis=0)
    acc = tl.sum(v0 * p0[:, None], axis=0)

    if row >= N1:
        n1 = N1 + tl.arange(0, N2)
        kv1 = n1[:, None] * (KH * D) + kh * D + offs_d[None, :]
        m1 = n1[:, None] < T
        k1 = tl.load(k_ptr + kv1, mask=m1, other=0.0).to(tl.float32)
        v1 = tl.load(v_ptr + kv1, mask=m1, other=0.0).to(tl.float32)
        s1 = tl.sum(k1 * q_r[None, :], axis=1) * qk_scale
        p1 = tl.math.exp2(tl.where((n1 <= row) & (n1 < T), s1, float("-inf")))
        l += tl.sum(p1, axis=0)
        acc += tl.sum(v1 * p1[:, None], axis=0)

    tl.store(o_ptr + row * (H * D) + h * D + offs_d, acc / l)


def _split_tiles(t):
    # N1 = largest pow2 < t (or t/2 when t is pow2), N2 covers the tail.
    n1 = triton.next_power_of_2(t)
    if n1 >= t:
        n1 //= 2
    n2 = triton.next_power_of_2(t - n1)
    return n1, n2


class ModelNew(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64,
                 scale: float = None, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale or 1.0 / (head_size ** 0.5)
        self.num_kv_heads = num_kv_heads
        self._qk_scale = self.scale * 1.4426950408889634  # fold log2(e) for exp2
        self._fast = None    # (qp, kp, vp, out, kern.run, launch args, T)
        self._steady = None  # (T, grid, kern, out buffer)

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor) -> torch.Tensor:
        f = self._fast
        if f is not None:
            if (query.data_ptr() == f[0] and key.data_ptr() == f[1]
                    and value.data_ptr() == f[2]):
                # Steady state: raw CompiledKernel launch with a fully
                # prebuilt argument tuple. Same Triton kernel, live inputs.
                f[4](*f[5])
                return f[3]
            if query.shape[0] == f[6]:
                return self._rebind(query, key, value)
        return self._autotune_forward(query, key, value)

    def _rebind(self, query, key, value):
        # Same T, new input pointers: rebuild the prebuilt launch args.
        T, grid, kern, out = self._steady
        stream = driver.active.get_current_stream(
            driver.active.get_current_device())
        args = (grid[0], grid[1], 1, stream, kern.function,
                kern.packed_metadata, None, None, None,
                query, key, value, out, self._qk_scale, T)
        self._fast = (query.data_ptr(), key.data_ptr(), value.data_ptr(),
                      out, kern.run, args, T)
        kern.run(*args)
        return out

    def _autotune_forward(self, query, key, value):
        # First call for a given T: the autotuner benchmarks all configs here
        # (during the untimed warmup), then we freeze the winner and build
        # the raw-launch fast path.
        T = query.shape[0]
        H = self.num_heads
        n1, n2 = _split_tiles(T)
        grid = (T, H)
        out = torch.empty((T, H * self.head_size), device=query.device,
                          dtype=query.dtype)
        _causal_sdpa_row_kernel[grid](
            query, key, value, out, self._qk_scale, T,
            H=H, KH=self.num_kv_heads, D=self.head_size,
            GROUP=H // self.num_kv_heads, N1=n1, N2=n2,
        )
        cfg = getattr(_causal_sdpa_row_kernel, "best_config", None)
        if cfg is not None:
            buf = torch.empty_like(out)
            kern = _causal_sdpa_row_kernel.fn[grid](
                query, key, value, buf, self._qk_scale, T,
                H=H, KH=self.num_kv_heads, D=self.head_size,
                GROUP=H // self.num_kv_heads, N1=n1, N2=n2,
                num_warps=cfg.num_warps, num_stages=cfg.num_stages,
            )
            if kern is not None:
                kern._init_handles()
                self._steady = (T, grid, kern, buf)
                self._rebind(query, key, value)
        return out


def get_inputs():
    # query: [num_tokens, num_heads, head_size], float16
    # key:   [num_tokens, num_kv_heads, head_size], float16
    # value: [num_tokens, num_kv_heads, head_size], float16
    num_tokens, num_heads, head_size = 83, 8, 64
    dtype = torch.float16
    query = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    key   = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    value = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    return [query, key, value]


def get_init_inputs():
    return [8, 64, None, 8]
