import torch
import torch.nn as nn

import triton
import triton.language as tl


@triton.jit
def _flash_attn_fwd(
    Q, K, V, O,
    scale,
    Z, H, N_CTX, D_HEAD,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    # Program ids
    pid_h = tl.program_id(0)  # over Z * H
    pid_m = tl.program_id(1)  # blocks along sequence length

    # Derive z (batch) and h (head) from pid_h
    z = pid_h // H
    h = pid_h % H

    # Offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_init = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    tl.multiple_of(offs_d, 16)
    tl.multiple_of(offs_m, 8)

    # Pointers to Q
    q_ptrs = Q + z * stride_qz + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk

    # Masks for bounds
    m_mask = offs_m < N_CTX
    d_mask = offs_d < D_HEAD

    # Load Q and apply scaling once outside the KV loop
    q = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
    q = q * scale

    # Initialize accumulators for online softmax
    neg_large = -1.0e30
    m_i = tl.full([BLOCK_M], neg_large, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    # Precompute row indices for causal masking
    row_idx = offs_m[:, None]

    # Loop over K/V blocks
    n_blocks = tl.cdiv(N_CTX, BLOCK_N)
    for n in range(0, n_blocks):
        offs_n = n * BLOCK_N + offs_n_init
        n_mask = offs_n < N_CTX

        # Pointers to K and V
        k_ptrs = K + z * stride_kz + h * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kk
        v_ptrs = V + z * stride_vz + h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vk

        # Load K
        k = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

        # Compute QK^T (already scaled via q)
        qk = tl.dot(q, tl.trans(k))  # [BLOCK_M, BLOCK_N]

        # Build validity mask once and apply causal + bounds
        n_mask_brd = n_mask[None, :]
        if CAUSAL:
            col_idx = offs_n[None, :]
            valid = (col_idx <= row_idx) & n_mask_brd
        else:
            valid = n_mask_brd
        qk = tl.where(valid, qk, neg_large)

        # Online softmax
        max_qk = tl.max(qk, axis=1)
        m_i_new = tl.maximum(m_i, max_qk)
        alpha = tl.exp(m_i - m_i_new)
        p = tl.exp(qk - m_i_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)

        # Load V only when needed for acc update (reduces register pressure)
        v = tl.load(v_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        # Update acc with scaling for previous acc
        acc = acc * alpha[:, None] + tl.dot(p, v)
        m_i = m_i_new

    # Normalize
    inv_l_i = 1.0 / l_i
    out = acc * inv_l_i[:, None]

    # Store result
    o_ptrs = O + z * stride_oz + h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(o_ptrs, out.to(O.dtype.element_ty), mask=m_mask[:, None] & d_mask[None, :])


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64,
                 scale: float = None, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale or 1.0 / (head_size ** 0.5)
        self.num_kv_heads = num_kv_heads

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor) -> torch.Tensor:
        # Shapes: [N, H, D]
        num_tokens = query.shape[0]
        q = query.unsqueeze(0).transpose(1, 2)   # [1, H, N, D]
        k = key.unsqueeze(0).transpose(1, 2)     # [1, H, N, D]
        v = value.unsqueeze(0).transpose(1, 2)   # [1, H, N, D]

        # Handle MQA/GQA case by explicit repeat to preserve semantics
        if self.num_kv_heads != self.num_heads:
            r = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(r, dim=1)
            v = v.repeat_interleave(r, dim=1)

        # Allocate output
        out = torch.empty_like(q)

        # Dimensions
        Z = q.shape[0]  # batch (1)
        H = q.shape[1]  # heads
        N_CTX = q.shape[2]
        D_HEAD = q.shape[3]

        # Kernel configs: tuned for D=64
        BLOCK_M = 64
        BLOCK_N = 128  # larger N tile to reduce KV loop iters on short seqs
        BLOCK_D = 64

        grid = (Z * H, triton.cdiv(N_CTX, BLOCK_M))
        _flash_attn_fwd[grid](
            q, k, v, out,
            self.scale,
            Z, H, N_CTX, D_HEAD,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
            CAUSAL=True,
            num_warps=8, num_stages=3,
        )

        return out.squeeze(0).transpose(0, 1).reshape(num_tokens, self.num_heads * self.head_size)


class ModelNew(Model):
    pass


def get_inputs():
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
    model = Model(*init_inputs)
    inputs = get_inputs()
    model.eval()
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)
