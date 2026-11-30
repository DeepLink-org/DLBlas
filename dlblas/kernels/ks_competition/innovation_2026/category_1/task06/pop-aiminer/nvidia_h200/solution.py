import torch, torch.nn as nn, torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _flash_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    B, H, Q_len, K_len, D,
    stride_q_b, stride_q_h, stride_q_m, stride_q_d,
    stride_k_b, stride_k_h, stride_k_n, stride_k_d,
    stride_v_b, stride_v_h, stride_v_n, stride_v_d,
    stride_o_b, stride_o_h, stride_o_m, stride_o_d,
    scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    # Vectorization / contiguity hints
    tl.multiple_of(offs_d, 16)
    tl.max_contiguous(offs_d, BLOCK_D)
    tl.multiple_of(offs_n, 16)
    tl.max_contiguous(offs_n, BLOCK_N)
    tl.max_contiguous(offs_m, BLOCK_M)

    m_mask = offs_m < Q_len
    d_mask = offs_d < D
    row_mask = m_mask[:, None]
    d_brdc = d_mask[None, :]

    # Load Q tile in input dtype and pre-scale once; keep resident across K/V streaming
    q_ptrs = Q_ptr + b * stride_q_b + h * stride_q_h + offs_m[:, None] * stride_q_m + offs_d[None, :] * stride_q_d
    q = tl.load(q_ptrs, mask=row_mask & d_brdc, other=0.0, eviction_policy='evict_last')
    scale_q = tl.full([1], scale, q.dtype)
    q = q * scale_q

    # Fast path: if KV fits in a single tile, avoid streaming softmax
    if K_len <= BLOCK_N:
        n_idxs = offs_n
        n_mask = n_idxs < K_len
        k_ptrs = K_ptr + b * stride_k_b + h * stride_k_h + n_idxs[:, None] * stride_k_n + offs_d[None, :] * stride_k_d
        v_ptrs = V_ptr + b * stride_v_b + h * stride_v_h + n_idxs[:, None] * stride_v_n + offs_d[None, :] * stride_v_d
        k = tl.load(k_ptrs, mask=n_mask[:, None] & d_brdc, other=0.0, eviction_policy='evict_first')
        v = tl.load(v_ptrs, mask=n_mask[:, None] & d_brdc, other=0.0, eviction_policy='evict_first')

        # QK^T -> scores in fp32
        scores = tl.dot(q, tl.trans(k))
        scores = tl.where(n_mask[None, :], scores, -float("inf"))

        # Softmax along N (stable)
        m = tl.max(scores, axis=1)
        p = tl.exp(scores - m[:, None])
        # Avoid useless work for invalid rows
        p = tl.where(row_mask, p, 0.0)
        l = tl.sum(p, axis=1)

        # P @ V
        pv = tl.dot(tl.cast(p, v.dtype), v)
        inv_l = tl.where(m_mask, 1.0 / l, 0.0)
        out = pv * inv_l[:, None]

        # Store
        o_ptrs = O_ptr + b * stride_o_b + h * stride_o_h + offs_m[:, None] * stride_o_m + offs_d[None, :] * stride_o_d
        tl.store(o_ptrs, out, mask=row_mask & d_brdc, eviction_policy='evict_first')
        return

    # Streaming softmax state (fp32)
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    # Double-buffered K/V streaming
    n_start = 0
    # Preload first K/V block
    offs_n_cur = n_start + offs_n
    n_mask_cur = offs_n_cur < K_len
    k_cur_ptrs = K_ptr + b * stride_k_b + h * stride_k_h + offs_n_cur[:, None] * stride_k_n + offs_d[None, :] * stride_k_d
    v_cur_ptrs = V_ptr + b * stride_v_b + h * stride_v_h + offs_n_cur[:, None] * stride_v_n + offs_d[None, :] * stride_v_d
    k_cur = tl.load(k_cur_ptrs, mask=n_mask_cur[:, None] & d_brdc, other=0.0, eviction_policy='evict_first')
    v_cur = tl.load(v_cur_ptrs, mask=n_mask_cur[:, None] & d_brdc, other=0.0, eviction_policy='evict_first')

    # Process full K/V tiles with prefetch of the next
    while (n_start + BLOCK_N) < K_len:
        n_next = n_start + BLOCK_N
        offs_n_next = n_next + offs_n
        n_mask_next = offs_n_next < K_len
        k_next_ptrs = K_ptr + b * stride_k_b + h * stride_k_h + offs_n_next[:, None] * stride_k_n + offs_d[None, :] * stride_k_d
        v_next_ptrs = V_ptr + b * stride_v_b + h * stride_v_h + offs_n_next[:, None] * stride_v_n + offs_d[None, :] * stride_v_d
        k_next = tl.load(k_next_ptrs, mask=n_mask_next[:, None] & d_brdc, other=0.0, eviction_policy='evict_first')
        v_next = tl.load(v_next_ptrs, mask=n_mask_next[:, None] & d_brdc, other=0.0, eviction_policy='evict_first')

        # QK^T -> scores (fp32), key-mask
        qk = tl.dot(q, tl.trans(k_cur))
        qk = tl.where(n_mask_cur[None, :], qk, -float("inf"))

        # Stable streaming softmax update
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        p = tl.exp(qk - m_new[:, None])
        # Zero-out invalid rows to keep numerics clean
        p = tl.where(row_mask, p, 0.0)
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        # Accumulate P @ V (cast p to v.dtype for tensor cores), acc in fp32
        pv = tl.dot(tl.cast(p, v_cur.dtype), v_cur)
        acc = acc * alpha[:, None] + pv

        # Rotate buffers
        m_i = m_new
        k_cur = k_next
        v_cur = v_next
        n_mask_cur = n_mask_next
        n_start = n_next

    # Tail block
    qk = tl.dot(q, tl.trans(k_cur))
    qk = tl.where(n_mask_cur[None, :], qk, -float("inf"))

    m_ij = tl.max(qk, axis=1)
    m_new = tl.maximum(m_i, m_ij)
    p = tl.exp(qk - m_new[:, None])
    p = tl.where(row_mask, p, 0.0)
    alpha = tl.exp(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    pv = tl.dot(tl.cast(p, v_cur.dtype), v_cur)
    acc = acc * alpha[:, None] + pv

    # Normalize and store
    inv_l = tl.where(m_mask, 1.0 / l_i, 0.0)
    out = acc * inv_l[:, None]
    o_ptrs = O_ptr + b * stride_o_b + h * stride_o_h + offs_m[:, None] * stride_o_m + offs_d[None, :] * stride_o_d
    tl.store(o_ptrs, out, mask=row_mask & d_brdc, eviction_policy='evict_first')


class ModelNew(nn.Module):
    def __init__(self, num_heads=8, head_size=64, num_kv_heads=8):
        super().__init__()
        self.num_heads=num_heads; self.head_size=head_size; self.num_kv_heads=num_kv_heads; self.scale=1.0/(head_size**0.5)
    def forward(self, query, key, value):
        bsz,q_len=query.size()[:2]; kv_len=key.size(1)
        q=query.view(bsz,q_len,self.num_heads,self.head_size).transpose(1,2)
        k=key.view(bsz,kv_len,self.num_kv_heads,self.head_size).transpose(1,2)
        v=value.view(bsz,kv_len,self.num_kv_heads,self.head_size).transpose(1,2)

        # Use Triton FlashAttention when heads match; otherwise, fallback to PyTorch SDPA for GQA/MQA cases
        use_triton = (
            query.is_cuda and key.is_cuda and value.is_cuda and
            (self.num_heads == self.num_kv_heads) and
            (q.dtype in (torch.float16, torch.bfloat16)) and
            (self.head_size <= 128)
        )
        if use_triton:
            B, H, QL, D = q.shape[0], q.shape[1], q.shape[2], q.shape[3]
            KL = k.shape[2]
            out = torch.empty_like(q)

            # Strides (in elements)
            stride_q_b, stride_q_h, stride_q_m, stride_q_d = q.stride()
            stride_k_b, stride_k_h, stride_k_n, stride_k_d = k.stride()
            stride_v_b, stride_v_h, stride_v_n, stride_v_d = v.stride()
            stride_o_b, stride_o_h, stride_o_m, stride_o_d = out.stride()

            # Tile configuration: larger BLOCK_N to reduce iterations over keys
            def next_pow2(x):
                v_ = 1
                while v_ < x:
                    v_ <<= 1
                return v_
            BLOCK_D = min(128, next_pow2(D))
            BLOCK_M = 64
            BLOCK_N = 128  # cover typical short contexts in one iteration

            grid = (triton.cdiv(QL, BLOCK_M), B * H)
            _flash_attn_fwd_kernel[grid](
                q, k, v, out,
                B, H, QL, KL, D,
                stride_q_b, stride_q_h, stride_q_m, stride_q_d,
                stride_k_b, stride_k_h, stride_k_n, stride_k_d,
                stride_v_b, stride_v_h, stride_v_n, stride_v_d,
                stride_o_b, stride_o_h, stride_o_m, stride_o_d,
                self.scale,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                num_warps=4, num_stages=2
            )
        else:
            out=F.scaled_dot_product_attention(q,k,v,scale=self.scale)

        return out.transpose(1,2).reshape(bsz,q_len,-1)


def get_inputs():
    return [torch.randn(2,83,512,dtype=torch.float16,device="cuda") for _ in range(3)]
def get_init_inputs(): return [8,64,8]