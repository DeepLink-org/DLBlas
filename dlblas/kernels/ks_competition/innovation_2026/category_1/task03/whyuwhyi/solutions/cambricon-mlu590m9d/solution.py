# Cambricon MLU590-M9D evaluation reference.
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_mlu

import triton
import triton.language as tl


@triton.jit
def sdpa_causal_fwd_kernel(
    Q, K, V, O,
    stride_qh, stride_qm, stride_qd,
    stride_kh, stride_km, stride_kd,
    stride_vh, stride_vm, stride_vd,
    stride_oh, stride_om, stride_od,
    H, M, N, D,
    scale: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_DMODEL: tl.constexpr,
):
    # program ids
    h = tl.program_id(0)
    m_block = tl.program_id(1)

    # offsets
    m_offsets = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    d_offsets = tl.arange(0, BLOCK_DMODEL)
    # compiler hints for better vectorization/coalescing
    tl.multiple_of(d_offsets, 8)
    tl.multiple_of(m_offsets, 8)

    # masks
    m_mask = m_offsets < M
    d_mask = d_offsets < D

    # Load Q tile [BLOCK_M, D] and pre-scale once
    q_ptrs = Q + h * stride_qh + m_offsets[:, None] * stride_qm + d_offsets[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
    q = q * scale

    # accumulators for online softmax
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

    # Precompute row indices for causal mask
    row_idx = m_offsets[:, None]

    # Early-exit bound for causal attention:
    # no need to iterate over key blocks beyond the largest valid key index for this query block.
    rows_end = (m_block + 1) * BLOCK_M
    rows_end = tl.where(rows_end < M, rows_end, M)  # clamp to M
    n_end = tl.where(rows_end < N, rows_end, N)     # clamp to N as well

    n_iter = 0
    while n_iter < n_end:
        n_offsets = n_iter + tl.arange(0, BLOCK_N)
        # restrict loads and compute to columns strictly below n_end
        n_mask = n_offsets < n_end

        # Load K/V tiles: K/V: [BLOCK_N, D]
        k_ptrs = K + h * stride_kh + n_offsets[:, None] * stride_km + d_offsets[None, :] * stride_kd
        v_ptrs = V + h * stride_vh + n_offsets[:, None] * stride_vm + d_offsets[None, :] * stride_vd
        k = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

        # Compute scores [BLOCK_M, BLOCK_N] = (q @ k^T); q already scaled
        qk = tl.dot(q, tl.trans(k))

        # Apply causal mask: only keys with index <= query index
        col_idx = n_offsets[None, :]
        causal = row_idx >= col_idx  # True if allowed
        mask = m_mask[:, None] & n_mask[None, :]
        logits = tl.where(causal & mask, qk, -float("inf"))

        # Online softmax update
        m_curr = tl.max(logits, 1)
        m_new = tl.maximum(m_i, m_curr)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(logits - m_new[:, None])
        l_new = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p, v)

        # Update running stats
        m_i = m_new
        l_i = l_new

        n_iter += BLOCK_N

    # Normalize and store
    o = acc / l_i[:, None]
    o_ptrs = O + h * stride_oh + m_offsets[:, None] * stride_om + d_offsets[None, :] * stride_od
    tl.store(o_ptrs, o.to(tl.float16), mask=m_mask[:, None] & d_mask[None, :])


class ModelNew(nn.Module):
    def __init__(
        self,
        num_heads: int = 8,
        head_size: int = 64,
        scale: float = None,
        num_kv_heads: int = 8,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale or 1.0 / (head_size**0.5)
        self.num_kv_heads = num_kv_heads

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        # Shapes: (T, H, D)
        T, H, D = query.shape
        assert H == self.num_heads and D == self.head_size, "Input shape must match model config"

        # Prepare tensors as (H, T, D) for kernel
        q = query.permute(1, 0, 2).contiguous()
        k = key.permute(1, 0, 2).contiguous()
        v = value.permute(1, 0, 2).contiguous()

        # Match PyTorch semantics for GQA: repeat K/V if num_kv_heads != num_heads
        if self.num_kv_heads != self.num_heads:
            repeat = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat, dim=0)
            v = v.repeat_interleave(repeat, dim=0)

        # Allocate output (H, T, D)
        o = torch.empty_like(q)

        # Strides (in elements)
        stride_qh, stride_qm, stride_qd = q.stride()
        stride_kh, stride_km, stride_kd = k.stride()
        stride_vh, stride_vm, stride_vd = v.stride()
        stride_oh, stride_om, stride_od = o.stride()

        # Launch kernel: grid over (heads, blocks over T)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_DMODEL = D  # 64 in provided setup

        grid = (H, triton.cdiv(T, BLOCK_M))
        sdpa_causal_fwd_kernel[grid](
            q, k, v, o,
            stride_qh, stride_qm, stride_qd,
            stride_kh, stride_km, stride_kd,
            stride_vh, stride_vm, stride_vd,
            stride_oh, stride_om, stride_od,
            H, T, T, D,
            scale=self.scale,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_DMODEL=BLOCK_DMODEL,
            num_warps=4, num_stages=2,
        )

        # Return tensor with shape (T, H*D), matching original code
        out = o.permute(1, 0, 2).reshape(T, H * D)
        return out


def get_inputs():
    num_tokens, num_heads, head_size = 83, 8, 64
    shape = (num_tokens, num_heads, head_size)
    query = torch.randn(*shape, dtype=torch.float16, device="mlu")
    key = torch.randn(*shape, dtype=torch.float16, device="mlu")
    value = torch.randn(*shape, dtype=torch.float16, device="mlu")
    return [query, key, value]


def get_init_inputs():
    return [8, 64, None, 8]


if __name__ == "__main__":
    model = Model(*get_init_inputs()).mlu().eval()
    with torch.no_grad():
        out = model(*get_inputs())
    print(out.shape)