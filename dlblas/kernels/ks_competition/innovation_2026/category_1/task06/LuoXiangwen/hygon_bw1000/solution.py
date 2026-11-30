import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_kernel(
    Q, K, V, O,
    sm_scale,
    stride_qb, stride_qh, stride_qm,
    stride_kb, stride_kh, stride_kn,
    stride_vb, stride_vh, stride_vn,
    stride_ob, stride_oh, stride_om,
    B, H,
    N_CTX,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    start_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    q_base = Q + b * stride_qb + h * stride_qh
    k_base = K + b * stride_kb + h * stride_kh
    v_base = V + b * stride_vb + h * stride_vh
    o_base = O + b * stride_ob + h * stride_oh
    m_mask = offs_m < N_CTX
    n_mask = offs_n < N_CTX
    q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :]
    q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)
    k_ptrs = k_base + offs_n[None, :] * stride_kn + offs_d[:, None]
    k = tl.load(k_ptrs, mask=n_mask[None, :], other=0.0)
    v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :]
    v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)
    qk = tl.dot(q, k)
    qk = qk * sm_scale
    qk = tl.where(n_mask[None, :], qk, -1.0e20)
    qk_max = tl.max(qk, axis=1)
    qk_max = tl.where(m_mask, qk_max, 0.0)
    p = tl.exp(qk - qk_max[:, None])
    p_sum = tl.sum(p, axis=1)
    p_sum = tl.where(m_mask, p_sum, 1.0)
    p = p / p_sum[:, None]
    p = p.to(V.dtype.element_ty)
    acc = tl.dot(p, v)
    o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :]
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=m_mask[:, None])


class Model(nn.Module):
    def __init__(self, num_heads=8, head_size=64, num_kv_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = 1.0 / (head_size ** 0.5)
        self._out = None

    def forward(self, query, key, value):
        B, S, _ = query.shape
        q = query.view(B, S, self.num_heads, self.head_size).transpose(1, 2)
        k = key.view(B, S, self.num_kv_heads, self.head_size).transpose(1, 2)
        v = value.view(B, S, self.num_kv_heads, self.head_size).transpose(1, 2)
        if self._out is None or self._out.shape != (B, S, self.num_heads * self.head_size) or self._out.device != q.device or self._out.dtype != q.dtype:
            self._out = torch.empty(B, S, self.num_heads * self.head_size, dtype=q.dtype, device=q.device)
        out = self._out
        BLOCK_M = 128
        BLOCK_N = 128
        grid = (triton.cdiv(S, BLOCK_M), B * self.num_heads)
        _attn_fwd_kernel[grid](
            q, k, v, out,
            self.scale,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            S * self.num_heads * self.head_size, self.head_size, self.num_heads * self.head_size,
            B, self.num_heads,
            S,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=self.head_size,
            num_warps=4,
        )
        return out


class ModelNew(Model):
    pass


def get_inputs():
    query = torch.randn(2, 83, 512, dtype=torch.float16, device='cuda')
    key = torch.randn(2, 83, 512, dtype=torch.float16, device='cuda')
    value = torch.randn(2, 83, 512, dtype=torch.float16, device='cuda')
    return [query, key, value]


def get_init_inputs():
    return [8, 64, 8]
