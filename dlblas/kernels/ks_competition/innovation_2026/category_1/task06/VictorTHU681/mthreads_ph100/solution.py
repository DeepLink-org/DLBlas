import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _flash_attn_fwd_kernel(
    Q, K, V, O,
    sm_scale,
    q_len, kv_len,
    HQ: tl.constexpr, HKV: tl.constexpr,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    """
    FlashAttention-2 style fused forward kernel for full (non-causal) SDPA.

    Inputs are contiguous with layout:
        Q, O : [bsz, q_len,  HQ  * D]
        K, V : [bsz, kv_len, HKV * D]
    All batch/row/head offsets are derived inside the kernel from the shapes
    and constexpr head dims, so the kernel takes only 7 runtime arguments
    (minimal per-call launch overhead).

    Grid = (cdiv(q_len, BLOCK_M), bsz * HQ). Axis 0 varies fastest, so CTAs
    of the same (batch, head) are adjacent and reuse K/V tiles through L2.

    SINGLE_PASS (compile-time flag): when kv_len <= BLOCK_N the whole KV
    range fits in a single tile, so the online-softmax rescale chain
    (alpha rescale of acc/l_i, running maximum) is dead weight -- a plain
    one-shot softmax is emitted instead.
    """
    HD = HQ * D          # row stride of Q / O (constexpr)
    KVD = HKV * D        # row stride of K / V (constexpr)
    GROUP = HQ // HKV    # GQA group size (constexpr)

    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // HQ
    h = pid_bh % HQ
    kvh = h // GROUP     # GQA: query head -> kv head

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    md_mask = (offs_m[:, None] < q_len) & d_mask[None, :]

    # ---- Load the Q tile once; it stays in registers for the whole KV loop ----
    q = tl.load(Q + b * q_len * HD + offs_m[:, None] * HD
                + h * D + offs_d[None, :],
                mask=md_mask, other=0.0)

    k_base = K + b * kv_len * KVD + kvh * D
    v_base = V + b * kv_len * KVD + kvh * D

    # Work in base-2 exponent domain: exp(x) = exp2(x * log2(e))
    qk_scale = sm_scale * 1.4426950408889634

    if SINGLE_PASS:
        # Whole KV range in one tile: plain softmax, no rescale chain.
        offs_n = tl.arange(0, BLOCK_N)
        n_mask = offs_n < kv_len

        # Load K pre-transposed as [BLOCK_D, BLOCK_N]: the contiguous
        # head-dim axis is the tile's first axis, so tl.dot consumes it
        # directly without an extra transpose / layout conversion.
        k_t = tl.load(k_base + offs_n[None, :] * KVD + offs_d[:, None],
                      mask=d_mask[:, None] & n_mask[None, :], other=0.0)

        qk = tl.dot(q, k_t) * qk_scale       # [BLOCK_M, BLOCK_N] fp32
        qk = tl.where(n_mask[None, :], qk, float('-inf'))

        # kv_len >= 1 is guaranteed by the host, so every row has >= 1 valid
        # key column: the row max is finite and l >= 1 (the max element
        # contributes exp2(0) = 1). No NaN / div-by-zero is possible.
        m = tl.max(qk, 1)
        p = tl.math.exp2(qk - m[:, None])
        l = tl.sum(p, 1)

        v = tl.load(v_base + offs_n[:, None] * KVD + offs_d[None, :],
                    mask=n_mask[:, None] & d_mask[None, :], other=0.0)
        acc = tl.dot(p.to(v.dtype), v)       # fp32 accumulation
        acc = acc * (1.0 / l)[:, None]
    else:
        m_i = tl.full([BLOCK_M], float('-inf'), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        for start_n in range(0, kv_len, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < kv_len
            nd_mask = n_mask[:, None] & d_mask[None, :]

            k = tl.load(k_base + offs_n[:, None] * KVD + offs_d[None, :],
                        mask=nd_mask, other=0.0)

            qk = tl.dot(q, tl.trans(k)) * qk_scale   # [BLOCK_M, BLOCK_N] fp32
            qk = tl.where(n_mask[None, :], qk, float('-inf'))

            # Online softmax (every block contains >= 1 valid key -> no NaN)
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            m_safe = tl.where(m_new == float('-inf'), 0.0, m_new)
            p = tl.math.exp2(qk - m_safe[:, None])
            alpha = tl.math.exp2(m_i - m_safe)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]

            v = tl.load(v_base + offs_n[:, None] * KVD + offs_d[None, :],
                        mask=nd_mask, other=0.0)
            acc += tl.dot(p.to(v.dtype), v)          # fp32 accumulation
            m_i = m_new

        l_safe = tl.where(l_i == 0.0, 1.0, l_i)
        acc = acc * (1.0 / l_safe)[:, None]

    # Store directly into the [bsz, q_len, HQ*D] layout: the transpose+reshape
    # copy of the reference implementation is fused away.
    tl.store(O + b * q_len * HD + offs_m[:, None] * HD
             + h * D + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=md_mask)


# Tuned for the target workload (q_len=83, kv_len=83, D=64, fp16):
#  - BLOCK_N=128 >= kv_len -> SINGLE_PASS one-shot softmax: the entire KV
#    range is read exactly once, the online-softmax rescale chain and its
#    [BLOCK_M, BLOCK_D] accumulator rescale are eliminated, and the compiler
#    sees straight-line code (no loop-carried dependencies).
#  - BLOCK_M=32 pads 83 rows to 96 (15% waste vs 54% at 64) and yields
#    3 x 16 = 48 CTAs for good SM coverage; the 32x128 fp32 qk tile stays
#    register-friendly at 4 warps.
_BLOCK_M = 32
_BLOCK_N = 128
_NUM_WARPS = 4


class ModelNew(nn.Module):
    """SDPA implemented with a single fused Triton flash-attention kernel."""

    def __init__(self, num_heads: int = 8, head_size: int = 64, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = 1.0 / (head_size ** 0.5)
        # Validate the configuration once; unsupported configs always use the
        # reference path (identical semantics to the original implementation).
        self._use_triton = (num_kv_heads > 0
                            and num_heads % num_kv_heads == 0
                            and head_size >= 16)
        # Precompute everything that only depends on the module configuration
        # so the hot forward path stays as lean as possible.
        self._cfg = (num_heads, num_kv_heads, head_size,
                     triton.next_power_of_2(head_size))
        self._hd = num_heads * head_size

    # Reference path (identical semantics to the original implementation).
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
        if self._use_triton:
            try:
                H, KVH, D, BLOCK_D = self._cfg
                bsz, q_len, _ = query.shape
                kv_len = key.shape[1]

                # The kernel derives all strides from the shapes, so it needs
                # standard contiguous tensors (always true for the given
                # inputs; otherwise fall back to the reference path).
                if (query.is_contiguous() and key.is_contiguous()
                        and value.is_contiguous()):
                    # Output has exactly the same shape/layout/dtype as the
                    # query input -- one allocation, no extra metadata work.
                    out = torch.empty_like(query)

                    _flash_attn_fwd_kernel[
                        ((q_len + _BLOCK_M - 1) // _BLOCK_M, bsz * H)
                    ](
                        query, key, value, out,
                        self.scale, q_len, kv_len,
                        H, KVH, D, BLOCK_D, _BLOCK_M, _BLOCK_N,
                        0 < kv_len <= _BLOCK_N,
                        num_warps=_NUM_WARPS,
                    )
                    return out
            except Exception:
                # Safety net: never sacrifice correctness for the custom path.
                self._use_triton = False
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
