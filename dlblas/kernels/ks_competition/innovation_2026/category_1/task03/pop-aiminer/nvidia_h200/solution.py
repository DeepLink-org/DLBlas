import torch, torch.nn as nn, torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def causal_sdpa_fwd(
    Q, K, V, O,
    stride_qh, stride_qt, stride_qd,
    stride_kh, stride_kt, stride_kd,
    stride_vh, stride_vt, stride_vd,
    stride_oh, stride_ot, stride_od,
    n_ctx, scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)  # block id along sequence (queries)
    pid_h = tl.program_id(1)  # head id

    # Offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    tl.multiple_of(offs_d, 16)
    tl.max_contiguous(offs_d, HEAD_DIM)
    tl.max_contiguous(offs_m, BLOCK_M)
    m_mask = offs_m < n_ctx
    q_pos = offs_m[:, None]

    # Base pointers for this head
    q_head = Q + pid_h * stride_qh
    k_head = K + pid_h * stride_kh
    v_head = V + pid_h * stride_vh
    o_head = O + pid_h * stride_oh

    # Load Q tile [BLOCK_M, HEAD_DIM]; pre-scale then cast to fp16 to leverage tensor cores
    q_ptrs = q_head + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_last")
    q = (q.to(tl.float32) * scale).to(tl.float16)

    # Online softmax accumulators
    m_i = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

    # Because of causality, this M-tile only needs keys up to end of this tile
    n_end = tl.minimum(n_ctx, (pid_m + 1) * BLOCK_M)

    # Iteration state and first K/V prefetch; use pointer bases + incremental offsets
    start_n = 0
    offs_bn = tl.arange(0, BLOCK_N)
    tl.max_contiguous(offs_bn, BLOCK_N)

    # Base pointer patterns for a [BLOCK_N, HEAD_DIM] tile
    k_base_ptrs = k_head + offs_bn[:, None] * stride_kt + offs_d[None, :] * stride_kd
    v_base_ptrs = v_head + offs_bn[:, None] * stride_vt + offs_d[None, :] * stride_vd

    offs_n = start_n + offs_bn
    n_mask = offs_n < n_end
    k_cur = tl.load(k_base_ptrs + start_n * stride_kt, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")
    v_cur = tl.load(v_base_ptrs + start_n * stride_vt, mask=n_mask[:, None], other=0.0, eviction_policy="evict_first")

    LOG2E = 1.4426950408889634

    while start_n < n_end:
        # Compute attention logits [BLOCK_M, BLOCK_N] = Q @ K^T; fp16 inputs -> fp32 accum
        logits = tl.dot(q, tl.trans(k_cur))

        # Apply causal and bounds mask
        causal = offs_n[None, :] <= q_pos
        valid = m_mask[:, None] & n_mask[None, :] & causal
        logits = tl.where(valid, logits, -float("inf"))

        # Numerically-stable online softmax update (use exp2 for faster math)
        block_max = tl.max(logits, axis=1)
        m_new = tl.maximum(m_i, block_max)
        logits = logits - m_new[:, None]
        p = tl.exp2(logits * LOG2E)
        alpha = tl.exp2((m_i - m_new) * LOG2E)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        # Accumulate: acc = acc * alpha + p @ V (use tensor cores via fp16 inputs, fp32 accum)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v_cur)

        # Prefetch next K/V tile early to hide latency
        start_n_next = start_n + BLOCK_N
        offs_n_next = start_n_next + offs_bn
        n_mask_next = offs_n_next < n_end
        k_cur = tl.load(k_base_ptrs + start_n_next * stride_kt, mask=n_mask_next[:, None], other=0.0, eviction_policy="evict_first")
        v_cur = tl.load(v_base_ptrs + start_n_next * stride_vt, mask=n_mask_next[:, None], other=0.0, eviction_policy="evict_first")

        # Advance iteration
        m_i = m_new
        start_n = start_n_next
        offs_n = offs_n_next
        n_mask = n_mask_next

    # Normalize and store
    inv_l = 1.0 / l_i
    out = acc * inv_l[:, None]
    o_ptrs = o_head + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out.to(O.dtype.element_ty), mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_heads=8, head_size=64, scale=None, num_kv_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale or 1.0 / (head_size ** 0.5)
        self.num_kv_heads = num_kv_heads

    def forward(self, query, key, value):
        # Inputs are [T, H, D]
        T, Hq, D = query.shape

        # Reorder to [H, T, D] for kernel (avoid unnecessary copies)
        q = query.permute(1, 0, 2)
        k = key.permute(1, 0, 2)
        v = value.permute(1, 0, 2)

        # Handle GQA/MQA replication exactly as original code
        if self.num_kv_heads != self.num_heads:
            r = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(r, dim=0)
            v = v.repeat_interleave(r, dim=0)

        # Output buffer [H, T, D]
        o = torch.empty_like(q)

        H = q.shape[0]

        # Strides (in elements)
        stride_qh, stride_qt, stride_qd = q.stride()
        stride_kh, stride_kt, stride_kd = k.stride()
        stride_vh, stride_vt, stride_vd = v.stride()
        stride_oh, stride_ot, stride_od = o.stride()

        # Larger tiles reduce KV loop iterations for small T to improve perf
        BLOCK_M = 128
        BLOCK_N = 128

        # Grid: (blocks along M, heads)
        grid = (triton.cdiv(T, BLOCK_M), H)

        causal_sdpa_fwd[grid](
            q, k, v, o,
            stride_qh, stride_qt, stride_qd,
            stride_kh, stride_kt, stride_kd,
            stride_vh, stride_vt, stride_vd,
            stride_oh, stride_ot, stride_od,
            T, self.scale,
            HEAD_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=8, num_stages=3
        )

        # Return to [T, H*D]
        return o.permute(1, 0, 2).reshape(T, H * D)


def get_inputs():
    return [torch.randn(83, 8, 64, device="cuda").to(torch.float16) for _ in range(3)]
def get_init_inputs(): return [8,64,None,8]