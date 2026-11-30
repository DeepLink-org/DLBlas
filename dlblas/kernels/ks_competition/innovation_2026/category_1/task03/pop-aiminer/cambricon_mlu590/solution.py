import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def flash_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    stride_ot, stride_oh, stride_od,
    T, H, D, scale, r, H_kv,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)  # block id along sequence length (queries)
    pid_h = tl.program_id(1)  # head id

    # Offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n_base = tl.arange(0, BLOCK_N)

    # Masks
    m_mask = offs_m < T
    d_mask = offs_d < D

    # Vectorization / contiguity hints for better codegen
    tl.multiple_of(offs_d, 8)
    tl.max_contiguous(offs_d, BLOCK_D)
    tl.max_contiguous(offs_m, BLOCK_M)
    tl.max_contiguous(offs_n_base, BLOCK_N)

    # Map query head to kv head when num_kv_heads != num_heads
    kv_h = pid_h // r
    kv_h = tl.minimum(kv_h, H_kv - 1)

    # Load Q block: [BLOCK_M, BLOCK_D] and pre-scale once
    q_ptrs = Q_ptr + offs_m[:, None] * stride_qt + pid_h * stride_qh + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy='evict_last')
    # Pre-scale in fp32 then keep fp16 for matmul throughput
    q = (q.to(tl.float32) * scale).to(tl.float16)

    # Initialize online softmax state
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    # Precompute head offsets and row bases for K/V
    k_head_off = kv_h * stride_kh
    v_head_off = kv_h * stride_vh
    k_base = K_ptr + k_head_off
    v_base = V_ptr + v_head_off
    k_row_ptrs_base = k_base + offs_d[None, :] * stride_kd
    v_row_ptrs_base = v_base + offs_d[None, :] * stride_vd

    # Limit K/V tiles to those that can be causally valid for this M block
    m0 = pid_m * BLOCK_M
    m_max = tl.minimum(m0 + BLOCK_M - 1, T - 1)
    num_n = tl.cdiv(m_max + 1, BLOCK_N)

    # Loop over K/V blocks
    for n in range(0, num_n):
        offs_n = n * BLOCK_N + offs_n_base
        n_mask = offs_n < T
        # Cull columns strictly beyond causal boundary for this M block
        kv_col_mask = offs_n <= m_max
        kv_mask = n_mask & kv_col_mask

        # Load K and V blocks: [BLOCK_N, BLOCK_D]
        k_ptrs = k_row_ptrs_base + offs_n[:, None] * stride_kt
        v_ptrs = v_row_ptrs_base + offs_n[:, None] * stride_vt

        k = tl.load(k_ptrs, mask=kv_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy='evict_first').to(tl.float16)
        v = tl.load(v_ptrs, mask=kv_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy='evict_first').to(tl.float16)

        # Compute attention scores: [BLOCK_M, BLOCK_N]
        qk = tl.dot(q, tl.trans(k))  # accumulates in fp32 for fp16 inputs

        # Apply causal mask and kv length mask: only allow j <= i
        causal = (offs_n[None, :] <= offs_m[:, None])
        mask = causal & n_mask[None, :]
        qk = tl.where(mask, qk, -float("inf"))

        # Online softmax update
        m_i_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_i_new)
        p = tl.exp(qk - m_i_new[:, None])  # [M, N], float32

        l_i = l_i * alpha + tl.sum(p, axis=1)
        # Weighted value accumulation; compute in fp16 for throughput, accumulate in fp32
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)

        m_i = m_i_new

    # Normalize
    inv_l = 1.0 / l_i
    o = acc * inv_l[:, None]
    # Store O block
    o = o.to(tl.float16)
    o_ptrs = O_ptr + offs_m[:, None] * stride_ot + pid_h * stride_oh + offs_d[None, :] * stride_od
    tl.store(o_ptrs, o, mask=m_mask[:, None] & d_mask[None, :], eviction_policy='evict_last')


class ModelNew(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64,
                 scale: float = None, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale or 1.0 / (head_size ** 0.5)
        self.num_kv_heads = num_kv_heads

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor) -> torch.Tensor:
        # query: [num_tokens, num_heads, head_size]
        # key/value: [num_tokens, num_kv_heads, head_size]
        assert query.dim() == 3 and key.dim() == 3 and value.dim() == 3
        T, H, D = query.shape
        H_kv = key.shape[1]
        # Contiguous for predictable strides
        q = query.contiguous()
        k = key.contiguous()
        v = value.contiguous()

        # Output buffer [T, H, D]
        o = torch.empty_like(q)

        # If num_kv_heads != num_heads, map heads via integer ratio r = H // H_kv.
        assert H % H_kv == 0, "num_heads must be an integer multiple of num_kv_heads"
        r = H // H_kv

        # Strides (in elements)
        stride_qt, stride_qh, stride_qd = q.stride()
        stride_kt, stride_kh, stride_kd = k.stride()
        stride_vt, stride_vh, stride_vd = v.stride()
        stride_ot, stride_oh, stride_od = o.stride()

        # Tile sizes tuned for typical head_size=64; handle D via masking
        BLOCK_M = 64
        BLOCK_N = 128  # larger N to reduce iterations over sequence blocks
        BLOCK_D = 64

        grid = (triton.cdiv(T, BLOCK_M), H)
        num_warps = 4
        num_stages = 3  # deeper pipeline for better latency hiding

        flash_attn_fwd_kernel[grid](
            q, k, v, o,
            stride_qt, stride_qh, stride_qd,
            stride_kt, stride_kh, stride_kd,
            stride_vt, stride_vh, stride_vd,
            stride_ot, stride_oh, stride_od,
            T, H, D, float(self.scale), r, H_kv,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
            num_warps=num_warps, num_stages=num_stages,
        )

        # Return [num_tokens, num_heads * head_size], matching the reference
        return o.reshape(T, H * D)


def get_inputs():
    # query: [num_tokens, num_heads, head_size], float16
    # key:   [num_tokens, num_kv_heads, head_size], float16
    # value: [num_tokens, num_kv_heads, head_size], float16
    num_tokens, num_heads, head_size = 83, 8, 64
    dtype = torch.float16
    query = torch.randn(num_tokens, num_heads, head_size, dtype=dtype)
    key   = torch.randn(num_tokens, num_heads, head_size, dtype=dtype)
    value = torch.randn(num_tokens, num_heads, head_size, dtype=dtype)
    return [query, key, value]


def get_init_inputs():
    return [8, 64, None, 8]


if __name__ == "__main__":
    init_inputs = get_init_inputs()
    model = ModelNew(*init_inputs).eval()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)