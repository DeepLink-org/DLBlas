# Cambricon MLU590-M9D optimized Triton SDPA implementation.
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_mlu

import triton
import triton.language as tl


@triton.jit
def sdpa_fwd_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    B, Hq, Hkv, Q_len, K_len, D,
    group_size, scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr
):
    pid_bh = tl.program_id(0)
    pid_m = tl.program_id(1)

    b = pid_bh // Hq
    hq = pid_bh % Hq
    kvh = hq // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)

    # Base pointers
    q_base = q_ptr + b * stride_qb + hq * stride_qh
    k_base = k_ptr + b * stride_kb + kvh * stride_kh
    v_base = v_ptr + b * stride_vb + kvh * stride_vh
    o_base = o_ptr + b * stride_ob + hq * stride_oh

    # Load Q tile [M, D]
    q_ptrs = q_base + (offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd)
    q_mask = (offs_m[:, None] < Q_len) & (offs_d[None, :] < D)
    q = tl.load(q_ptrs, mask=q_mask, other=0.0).to(tl.float32)
    q = q * scale

    # Initialize streaming softmax state
    NEG_INF = -1.0e9
    m_i = tl.full((BLOCK_M,), NEG_INF, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    # Loop over K/V tiles
    num_k_tiles = tl.cdiv(K_len, BLOCK_N)
    for t in range(0, num_k_tiles):
        n_idx = t * BLOCK_N + offs_n
        kn_mask = (n_idx[:, None] < K_len) & (offs_d[None, :] < D)

        # Load K tile [N, D]
        k_ptrs = k_base + (n_idx[:, None] * stride_kn + offs_d[None, :] * stride_kd)
        k = tl.load(k_ptrs, mask=kn_mask, other=0.0).to(tl.float32)

        # Compute scores = Q @ K^T -> [M, N]
        scores = tl.dot(q, tl.trans(k))
        valid_n = n_idx < K_len
        scores = tl.where(valid_n[None, :], scores, NEG_INF)

        # Update max and normalizer in streaming softmax
        m_curr = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_curr)
        p = tl.exp(scores - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        # Load V tile [N, D]
        v_ptrs = v_base + (n_idx[:, None] * stride_vn + offs_d[None, :] * stride_vd)
        v = tl.load(v_ptrs, mask=kn_mask, other=0.0).to(tl.float32)

        # Accumulate output: acc = acc*alpha + p @ V
        acc = acc * alpha[:, None] + tl.dot(p, v)

        m_i = m_new

    # Normalize by l_i
    o = acc / l_i[:, None]

    # Store output tile
    o_ptrs = o_base + (offs_m[:, None] * stride_om + offs_d[None, :] * stride_od)
    o_mask = (offs_m[:, None] < Q_len) & (offs_d[None, :] < D)
    tl.store(o_ptrs, o.to(tl.float16), mask=o_mask)


def _sdpa_triton(q, k, v, scale):
    # q: [B, Hq, Q, D], k/v: [B, Hkv, K, D]
    B, Hq, Q, D = q.shape
    _, Hkv, K, Dk = k.shape
    assert D == Dk, "Head size mismatch between Q and K/V"
    # Only handle grouped-query-attention when divisible
    if Hq % Hkv != 0:
        return None

    # Allocate output
    o = torch.empty_like(q)

    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_D = 64  # head_size is 64 in default; mask guards smaller/larger

    grid = (B * Hq, triton.cdiv(Q, BLOCK_M))
    sdpa_fwd_kernel[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        B, Hq, Hkv, Q, K, D,
        Hq // Hkv, scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
        num_warps=4, num_stages=2
    )
    return o


class Model(nn.Module):
    def __init__(
        self,
        num_heads: int = 8,
        head_size: int = 64,
        num_kv_heads: int = 8,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = 1.0 / (head_size**0.5)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len = query.size()[:2]
        kv_len = key.size(1)

        # Reshape into [B, H, L, D]
        q = query.view(
            bsz, q_len, self.num_heads, self.head_size
        ).transpose(1, 2)
        k = key.view(
            bsz, kv_len, self.num_kv_heads, self.head_size
        ).transpose(1, 2)
        v = value.view(
            bsz, kv_len, self.num_kv_heads, self.head_size
        ).transpose(1, 2)

        use_triton = (
            q.is_mlu
            and k.is_mlu
            and v.is_mlu
            and q.dtype == torch.float16
            and k.dtype == torch.float16
            and v.dtype == torch.float16
        )

        if use_triton:
            out = _sdpa_triton(q, k, v, self.scale)
            if out is None:
                out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        else:
            out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)

        return out.transpose(1, 2).reshape(bsz, q_len, -1)


class ModelNew(Model):
    pass


def get_inputs():
    bsz, seq_len, num_heads, head_size = 2, 83, 8, 64
    hidden = num_heads * head_size
    shape = (bsz, seq_len, hidden)
    query = torch.randn(*shape, dtype=torch.float16, device="mlu")
    key = torch.randn(*shape, dtype=torch.float16, device="mlu")
    value = torch.randn(*shape, dtype=torch.float16, device="mlu")
    return [query, key, value]


def get_init_inputs():
    return [8, 64, 8]


if __name__ == "__main__":
    model = ModelNew(*get_init_inputs()).mlu().eval()
    with torch.no_grad():
        out = model(*get_inputs())
    print(out.shape)
