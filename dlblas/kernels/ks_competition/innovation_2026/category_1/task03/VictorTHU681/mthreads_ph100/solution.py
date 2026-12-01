import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _causal_attn_small_kernel(
    Q, K, V, O,
    sm_scale,
    num_tokens,
    NUM_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    MAX_N: tl.constexpr,
):
    """
    Single-pass causal attention for short sequences (num_tokens <= MAX_N).

    The entire causal window of a row-block fits in one padded tile, so the
    online-softmax loop, the rescaling arithmetic and the dynamic trip count
    disappear: each program performs exactly two tl.dots and one softmax.
    """
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE)
    offs_n = tl.arange(0, MAX_N)
    row_mask = offs_m < num_tokens

    # ---- Q tile [BLOCK_M, HEAD_SIZE]: one coalesced global read ----
    q_ptrs = (Q + offs_m[:, None] * (NUM_HEADS * HEAD_SIZE)
              + pid_h * HEAD_SIZE + offs_d[None, :])
    q = tl.load(q_ptrs, mask=row_mask[:, None], other=0.0)

    # GQA mapping: query head -> kv head (replaces repeat_interleave entirely)
    kv_h = pid_h // (NUM_HEADS // NUM_KV_HEADS)
    kv_stride = NUM_KV_HEADS * HEAD_SIZE

    # Columns beyond the causal extent of this row-block are never touched
    hi = tl.minimum((pid_m + 1) * BLOCK_M, num_tokens)
    n_mask = offs_n < hi

    # K^T tile [HEAD_SIZE, MAX_N]
    k = tl.load(K + kv_h * HEAD_SIZE + offs_n[None, :] * kv_stride
                + offs_d[:, None], mask=n_mask[None, :], other=0.0)

    qk = tl.dot(q, k) * (sm_scale * 1.4426950408889634)  # log2(e) for exp2
    valid = (offs_m[:, None] >= offs_n[None, :]) & n_mask[None, :]
    qk = tl.where(valid, qk, float('-inf'))

    # Plain softmax: row max is exact, no online rescaling needed
    m_i = tl.max(qk, 1)
    m_safe = tl.where(m_i == float('-inf'), 0.0, m_i)
    p = tl.exp2(qk - m_safe[:, None])
    l_i = tl.sum(p, 1)

    # V tile [MAX_N, HEAD_SIZE]
    v = tl.load(V + kv_h * HEAD_SIZE + offs_n[:, None] * kv_stride
                + offs_d[None, :], mask=n_mask[:, None], other=0.0)
    acc = tl.dot(p.to(v.dtype), v)

    acc = acc / tl.where(l_i == 0.0, 1.0, l_i)[:, None]

    o_ptrs = (O + offs_m[:, None] * (NUM_HEADS * HEAD_SIZE)
              + pid_h * HEAD_SIZE + offs_d[None, :])
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=row_mask[:, None])


@triton.jit
def _causal_gqa_attn_kernel(
    Q, K, V, O,
    sm_scale,
    num_tokens,
    NUM_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Flash-style causal attention with native GQA support (long sequences).

    Inputs are contiguous:
        Q: [num_tokens, NUM_HEADS, HEAD_SIZE]
        K, V: [num_tokens, NUM_KV_HEADS, HEAD_SIZE]
        O: [num_tokens, NUM_HEADS * HEAD_SIZE]  (head dim pre-flattened)
    """
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE)
    row_mask = offs_m < num_tokens

    q_ptrs = (Q + offs_m[:, None] * (NUM_HEADS * HEAD_SIZE)
              + pid_h * HEAD_SIZE + offs_d[None, :])
    q = tl.load(q_ptrs, mask=row_mask[:, None], other=0.0)

    kv_h = pid_h // (NUM_HEADS // NUM_KV_HEADS)
    k_base = K + kv_h * HEAD_SIZE + offs_d[:, None]
    v_base = V + kv_h * HEAD_SIZE + offs_d[None, :]

    m_i = tl.full([BLOCK_M], float('-inf'), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634

    hi = tl.minimum((pid_m + 1) * BLOCK_M, num_tokens)

    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        col_mask = offs_n < hi

        k = tl.load(k_base + offs_n[None, :] * (NUM_KV_HEADS * HEAD_SIZE),
                    mask=col_mask[None, :], other=0.0)
        qk = tl.dot(q, k) * qk_scale

        valid = (offs_m[:, None] >= offs_n[None, :]) & col_mask[None, :]
        qk = tl.where(valid, qk, float('-inf'))

        m_new = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_new == float('-inf'), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(qk - m_safe[:, None])

        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]

        v = tl.load(v_base + offs_n[:, None] * (NUM_KV_HEADS * HEAD_SIZE),
                    mask=col_mask[:, None], other=0.0)
        acc += tl.dot(p.to(v.dtype), v)

        m_i = m_new

    acc = acc / tl.where(l_i == 0.0, 1.0, l_i)[:, None]

    o_ptrs = (O + offs_m[:, None] * (NUM_HEADS * HEAD_SIZE)
              + pid_h * HEAD_SIZE + offs_d[None, :])
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64,
                 scale: float = None, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale or 1.0 / (head_size ** 0.5)
        self.num_kv_heads = num_kv_heads
        self._out_cols = num_heads * head_size
        self._fast_path = (
            16 <= head_size <= 128
            and (head_size & (head_size - 1)) == 0
            and num_kv_heads > 0
            and num_heads % num_kv_heads == 0
        )

    def _reference_forward(self, query, key, value):
        # Exact replica of the reference implementation (fallback path)
        num_tokens = query.shape[0]
        q = query.unsqueeze(0).transpose(1, 2)
        k = key.unsqueeze(0).transpose(1, 2)
        v = value.unsqueeze(0).transpose(1, 2)
        if self.num_kv_heads != self.num_heads:
            r = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(r, dim=1)
            v = v.repeat_interleave(r, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale,
                                             is_causal=True)
        return out.squeeze(0).transpose(0, 1).reshape(
            num_tokens, self.num_heads * self.head_size)

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor) -> torch.Tensor:
        num_tokens = query.shape[0]

        if self._fast_path and num_tokens > 0:
            if not (query.is_contiguous() and key.is_contiguous()
                    and value.is_contiguous()):
                query = query.contiguous()
                key = key.contiguous()
                value = value.contiguous()

            # Output written directly in final flattened layout (no reshape copy)
            out = torch.empty((num_tokens, self._out_cols),
                              dtype=query.dtype, device=query.device)

            if num_tokens <= 128:
                # Short sequences: whole causal window in one padded tile ->
                # loop-free kernel, more CTAs (BLOCK_M=16) for latency hiding
                BLOCK_M = 16
                max_n = 1 << (num_tokens - 1).bit_length()
                if max_n < 16:
                    max_n = 16
                _causal_attn_small_kernel[
                    ((num_tokens + BLOCK_M - 1) // BLOCK_M, self.num_heads)](
                    query, key, value, out,
                    self.scale,
                    num_tokens,
                    NUM_HEADS=self.num_heads,
                    NUM_KV_HEADS=self.num_kv_heads,
                    HEAD_SIZE=self.head_size,
                    BLOCK_M=BLOCK_M,
                    MAX_N=max_n,
                    num_warps=4,
                )
                return out

            # Long sequences: classic 64x64 flash tiling
            BLOCK_M, BLOCK_N = 64, 64
            _causal_gqa_attn_kernel[
                ((num_tokens + BLOCK_M - 1) // BLOCK_M, self.num_heads)](
                query, key, value, out,
                self.scale,
                num_tokens,
                NUM_HEADS=self.num_heads,
                NUM_KV_HEADS=self.num_kv_heads,
                HEAD_SIZE=self.head_size,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                num_warps=4,
                num_stages=2,
            )
            return out

        return self._reference_forward(query, key, value)




def get_init_inputs():
    return [8, 64, None, 8]


# ---- 以下输入定义取自官方 reference（打包时自动对齐）----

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
