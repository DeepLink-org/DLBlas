import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

# FlashAttention-style tiling. BLOCK_N=128 covers the whole KV sequence of the
# target workload (kv_len <= 128) in one block. q_len/kv_len are passed as
# constexpr so the compiler folds every KV-side bounds mask into constants and
# collapses the KV loop; the single-block case then needs only one plain
# (max -> exp2 -> sum) softmax pass with no online-rescale bookkeeping. The
# fully general online-softmax loop is retained for kv_len > BLOCK_N and is
# selected at compile time, so results are identical for every input shape.
_BLOCK_M = 64
_BLOCK_N = 128


@triton.jit
def _attn_fwd_kernel(
    Q, K, V, O,
    sm_scale,
    q_len: tl.constexpr,
    kv_len: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused non-causal scaled dot-product attention (flash softmax).

    One program computes a [BLOCK_M, HEAD_DIM] output tile for one
    (batch, query-head) pair. Layouts are the standard contiguous ones:
        Q/O: [bsz, q_len, NUM_HEADS, HEAD_DIM]
        K/V: [bsz, kv_len, NUM_KV_HEADS, HEAD_DIM]
    so all strides are derived in-kernel from shapes (constexpr-folded),
    keeping the launch argument list minimal (host overhead dominates
    for small workloads)."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // NUM_HEADS
    h = pid_bh % NUM_HEADS
    kv_h = h // (NUM_HEADS // NUM_KV_HEADS)  # GQA mapping (identity for MHA)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < q_len

    # Q tile [BLOCK_M, HEAD_DIM] (rows beyond q_len masked out)
    q_ptrs = Q + ((b * q_len + offs_m[:, None]) * NUM_HEADS + h) * HEAD_DIM + offs_d[None, :]
    q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

    qk_scale = sm_scale * 1.4426950408889634  # log2(e): exp2-based softmax

    kv_row = NUM_KV_HEADS * HEAD_DIM                        # stride between keys
    kv_base = (b * kv_len * NUM_KV_HEADS + kv_h) * HEAD_DIM  # K and V share layout

    if kv_len <= BLOCK_N:
        # Whole KV sequence fits in one block: the pad mask is a compile-time
        # constant and a single plain softmax pass suffices -- no running
        # max/denominator, no rescaling of prior state, no loop-carried state.
        offs_n = tl.arange(0, BLOCK_N)
        n_mask = offs_n < kv_len
        kv_offs = offs_n[:, None] * kv_row + offs_d[None, :]

        # Issue K and V loads back-to-back so their memory requests overlap;
        # V is only consumed after the QK^T softmax step below.
        k = tl.load(K + kv_base + kv_offs, mask=n_mask[:, None], other=0.0)  # [N, D]
        v = tl.load(V + kv_base + kv_offs, mask=n_mask[:, None], other=0.0)  # [N, D]

        qk = tl.dot(q, tl.trans(k)) * qk_scale             # fp32 [M, N]
        qk = tl.where(n_mask[None, :], qk, float('-inf'))  # mask pad keys

        row_max = tl.max(qk, 1)
        p = tl.math.exp2(qk - row_max[:, None])            # [M, N] in [0, 1]
        row_sum = tl.sum(p, 1)
        acc = tl.dot(p.to(v.dtype), v) / row_sum[:, None]  # fp16 MMA, fp32 acc
    else:
        # General path: online (flash) softmax over multiple KV blocks.
        m_i = tl.full([BLOCK_M], float('-inf'), dtype=tl.float32)  # running max
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)                # running denom
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)      # fp32 accumulator

        for start_n in range(0, kv_len, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < kv_len
            kv_offs = offs_n[:, None] * kv_row + offs_d[None, :]

            k = tl.load(K + kv_base + kv_offs, mask=n_mask[:, None], other=0.0)
            v = tl.load(V + kv_base + kv_offs, mask=n_mask[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * qk_scale
            qk = tl.where(n_mask[None, :], qk, float('-inf'))

            m_new = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.math.exp2(m_i - m_new)                  # rescale prior state
            p = tl.math.exp2(qk - m_new[:, None])              # [M, N] in [0, 1]

            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

        acc = acc / l_i[:, None]

    o_ptrs = O + ((b * q_len + offs_m[:, None]) * NUM_HEADS + h) * HEAD_DIM + offs_d[None, :]
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = 1.0 / (head_size ** 0.5)
        # Triton path needs power-of-two head size (tl.arange constraint)
        # and a valid GQA mapping; otherwise fall back to reference SDPA.
        self._use_triton = (
            self.head_size >= 16
            and (self.head_size & (self.head_size - 1)) == 0
            and self.num_kv_heads <= self.num_heads
            and self.num_heads % self.num_kv_heads == 0
        )

    def _reference_forward(self, query, key, value):
        bsz, q_len = query.size()[:2]
        kv_len = key.size(1)
        q = query.view(bsz, q_len, self.num_heads, self.head_size).transpose(1, 2)
        k = key.view(bsz, kv_len, self.num_kv_heads, self.head_size).transpose(1, 2)
        v = value.view(bsz, kv_len, self.num_kv_heads, self.head_size).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return out.transpose(1, 2).reshape(bsz, q_len, -1)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """Inputs: [bsz, seq_len, num_heads * head_size] -> same layout out."""
        # Single fused Triton kernel on the fast path (contiguous inputs,
        # power-of-two head size, valid GQA mapping); reference SDPA otherwise.
        if (
            self._use_triton
            and query.is_contiguous()
            and key.is_contiguous()
            and value.is_contiguous()
        ):
            bsz, q_len, _ = query.shape
            # Direct allocation in final layout; no intermediate views/copies.
            out = torch.empty_like(query)
            # Positional args (constexprs included) keep the Python launch
            # path lean -- host launch overhead dominates at this size.
            _attn_fwd_kernel[((q_len + (_BLOCK_M - 1)) // _BLOCK_M, bsz * self.num_heads)](
                query, key, value, out,
                self.scale,
                q_len, key.shape[1],
                self.num_heads, self.num_kv_heads, self.head_size,
                _BLOCK_M, _BLOCK_N,
                num_warps=4,
            )
            return out
        return self._reference_forward(query, key, value)




def get_init_inputs():
    # num_heads, head_size, num_kv_heads
    return [8, 64, 8]


# ---- 以下输入定义取自官方 reference（打包时自动对齐）----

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
