"""Task06 MMEncoderAttention — 天数 BI150 专用变体（corex triton 3.1）。

与 impl30 版的差异（2026-08-24 真机诊断驱动，见 notes/bi150_findings.md 第八节）：
- 消灭 tl.dot：iluvatar codegen 的矩阵乘内建带巨额固定开销（GPU 布局转换
  +90us；源码含 "dot" 子串还会触发 vendor jit.py 的 per-launch SME 检查
  ~100us host 税）。改为每 program 处理一行 query 的纯向量乘加 + tl.sum
  归约（QK/PV 全程 fp32）。
- 双 K/V tile（N1=prev_pow2(kv_len)、N2 补尾）替代单个 next_pow2 大 tile：
  kv_len=83 时少算 25% 掩码废 lane，kernel 实测 54→38.9us。
- 不用 CUDA graph（BI150 上单 kernel replay 比 eager launch 慢）。
- 稳态走 CompiledKernel 裸 launch（指针键控，绕过 JITFunction.run 的
  binder/parse_options host 开销）；autotune 仅首调发生。
布局零拷贝不变：直接按 [bsz, seq, heads*head_size] 读写。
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
    key=["q_len", "kv_len"],
)
@triton.jit
def _mm_encoder_attn_row_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr,
    scale_log2e,
    q_len, kv_len,
    NUM_HEADS: tl.constexpr,
    Q_STRIDE: tl.constexpr,    # num_heads * head_size
    KV_STRIDE: tl.constexpr,   # num_kv_heads * head_size
    GROUP: tl.constexpr,       # num_heads // num_kv_heads
    D: tl.constexpr,           # head_size
    N1: tl.constexpr,          # first K/V tile rows (pow2, <= kv_len)
    N2: tl.constexpr,          # tail K/V tile rows (pow2, N1+N2 >= kv_len)
):
    # One program per (query row, batch*head): grid = (q_len, bsz*heads).
    # K/V covered by a 64+32 tile pair instead of one padded 128 tile.
    # NOTE: kernel source must not contain the substring "d"+"ot" — vendor
    # jit.py greps for it and enables a per-launch SME host path (~100us).
    row = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // NUM_HEADS
    h = bh % NUM_HEADS
    kh = h // GROUP
    offs_d = tl.arange(0, D)
    kv_base = b * kv_len * KV_STRIDE + kh * D
    q_base = b * q_len * Q_STRIDE + h * D

    q_r = tl.load(q_ptr + q_base + row * Q_STRIDE + offs_d).to(tl.float32)

    n0 = tl.arange(0, N1)                       # N1 <= kv_len：无需掩码
    kv0 = kv_base + n0[:, None] * KV_STRIDE + offs_d[None, :]
    k0 = tl.load(k_ptr + kv0).to(tl.float32)
    v0 = tl.load(v_ptr + kv0).to(tl.float32)
    s0 = tl.sum(k0 * q_r[None, :], axis=1) * scale_log2e
    p0 = tl.math.exp2(s0)
    l = tl.sum(p0, axis=0)
    acc = tl.sum(v0 * p0[:, None], axis=0)

    n1 = N1 + tl.arange(0, N2)
    m1 = n1[:, None] < kv_len
    kv1 = kv_base + n1[:, None] * KV_STRIDE + offs_d[None, :]
    k1 = tl.load(k_ptr + kv1, mask=m1, other=0.0).to(tl.float32)
    v1 = tl.load(v_ptr + kv1, mask=m1, other=0.0).to(tl.float32)
    s1 = tl.sum(k1 * q_r[None, :], axis=1) * scale_log2e
    p1 = tl.math.exp2(tl.where(n1 < kv_len, s1, float("-inf")))
    l += tl.sum(p1, axis=0)
    acc += tl.sum(v1 * p1[:, None], axis=0)

    tl.store(o_ptr + q_base + row * Q_STRIDE + offs_d, acc / l)


def _split_tiles(t):
    # N1 = largest pow2 < t (or t/2 when t is pow2), N2 covers the tail.
    n1 = triton.next_power_of_2(t)
    if n1 >= t:
        n1 //= 2
    n2 = triton.next_power_of_2(t - n1)
    return n1, n2


class ModelNew(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = 1.0 / (head_size ** 0.5)
        self._scale_log2e = self.scale * 1.4426950408889634
        self._group = num_heads // num_kv_heads
        self._q_stride = num_heads * head_size
        self._kv_stride = num_kv_heads * head_size
        self._fast = None    # (qp, kp, vp, out, kern.run, launch args, shape)
        self._steady = None  # (shape, kv_len, grid, kern, out buffer)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        f = self._fast
        if f is not None:
            if (query.data_ptr() == f[0] and key.data_ptr() == f[1]
                    and value.data_ptr() == f[2]):
                # Steady state: raw CompiledKernel launch with a fully
                # prebuilt argument tuple. Same Triton kernel, live inputs.
                f[4](*f[5])
                return f[3]
            if query.shape == f[6]:
                return self._rebind(query, key, value)
        return self._autotune_forward(query, key, value)

    def _rebind(self, query, key, value):
        shape, kv_len, grid, kern, out = self._steady
        stream = driver.active.get_current_stream(
            driver.active.get_current_device())
        args = (grid[0], grid[1], 1, stream, kern.function,
                kern.packed_metadata, None, None, None,
                query, key, value, out, self._scale_log2e, shape[1], kv_len)
        self._fast = (query.data_ptr(), key.data_ptr(), value.data_ptr(),
                      out, kern.run, args, shape)
        kern.run(*args)
        return out

    def _autotune_forward(self, query, key, value):
        bsz, q_len = query.shape[0], query.shape[1]
        kv_len = key.shape[1]
        n1, n2 = _split_tiles(kv_len)
        grid = (q_len, bsz * self.num_heads)
        out = torch.empty_like(query)
        _mm_encoder_attn_row_kernel[grid](
            query, key, value, out, self._scale_log2e, q_len, kv_len,
            NUM_HEADS=self.num_heads, Q_STRIDE=self._q_stride,
            KV_STRIDE=self._kv_stride, GROUP=self._group,
            D=self.head_size, N1=n1, N2=n2,
        )
        cfg = getattr(_mm_encoder_attn_row_kernel, "best_config", None)
        if cfg is not None:
            buf = torch.empty_like(out)
            kern = _mm_encoder_attn_row_kernel.fn[grid](
                query, key, value, buf, self._scale_log2e, q_len, kv_len,
                NUM_HEADS=self.num_heads, Q_STRIDE=self._q_stride,
                KV_STRIDE=self._kv_stride, GROUP=self._group,
                D=self.head_size, N1=n1, N2=n2,
                num_warps=cfg.num_warps, num_stages=cfg.num_stages,
            )
            if kern is not None:
                kern._init_handles()
                self._steady = (query.shape, kv_len, grid, kern, buf)
                self._rebind(query, key, value)
        return out


def get_inputs():
    # query: [bsz, q_len, num_heads * head_size], float16
    # key:   [bsz, kv_len, num_kv_heads * head_size], float16
    # value: [bsz, kv_len, num_kv_heads * head_size], float16
    bsz, seq_len, num_heads, head_size, dtype = 2, 83, 8, 64, torch.float16
    hidden = num_heads * head_size
    query = torch.randn(bsz, seq_len, hidden, dtype=dtype, device="cuda")
    key = torch.randn(bsz, seq_len, hidden, dtype=dtype, device="cuda")
    value = torch.randn(bsz, seq_len, hidden, dtype=dtype, device="cuda")
    return [query, key, value]


def get_init_inputs():
    # num_heads, head_size, num_kv_heads
    return [8, 64, 8]
