"""
1.07x
"""
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _causal_attn_kernel(
    Q, K, V, Out,
    stride_qn, stride_qh,
    stride_kn, stride_kh,
    stride_vn, stride_vh,
    stride_on, stride_oh,
    H, N,
    scale: tl.constexpr,
    D: tl.constexpr, Br: tl.constexpr, Bc: tl.constexpr,
):
    """Causal scaled dot-product attention forward pass.

    Grid: (ceil(N/Br), H).  Works directly on [N, H, D] input layout
    without intermediate copies.  QK^T uses fp16 tensor cores;
    PV uses fp32 to avoid conversion overhead on small matmuls.
    """
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    m_offs = pid_m * Br + tl.arange(0, Br)
    m_mask = m_offs < N
    d_offs = tl.arange(0, D)

    q_ptrs = Q + m_offs[:, None] * stride_qn + pid_h * stride_qh + d_offs[None, :]
    q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

    m_i = tl.full([Br], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([Br], dtype=tl.float32)
    acc = tl.zeros([Br, D], dtype=tl.float32)

    for k_start in range(0, N, Bc):
        k_offs = k_start + tl.arange(0, Bc)
        k_mask = k_offs < N
        k_ptrs = K + k_offs[:, None] * stride_kn + pid_h * stride_kh + d_offs[None, :]
        k = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        qk = tl.where(m_offs[:, None] >= k_offs[None, :], qk, float("-inf"))

        m_curr = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_curr)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = V + k_offs[:, None] * stride_vn + pid_h * stride_vh + d_offs[None, :]
        v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0).to(tl.float32)
        acc += tl.dot(p, v)
        m_i = m_new

    acc = acc / l_i[:, None]
    out_ptrs = Out + m_offs[:, None] * stride_on + (pid_h * D + d_offs)[None, :]
    tl.store(out_ptrs, acc.to(Q.dtype.element_ty), mask=m_mask[:, None])


def _causal_attention_fwd(q, k, v, scale=None):
    """Run causal attention on [N, H, D] tensors, returning [N, H*D]."""
    N, H, D = q.shape
    if scale is None:
        scale = 1.0 / (D ** 0.5)
    out = torch.empty(N, H * D, dtype=q.dtype, device=q.device)

    Br = 64
    Bc = 128
    grid = (triton.cdiv(N, Br), H)
    _causal_attn_kernel[grid](
        q, k, v, out,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        out.stride(0), out.stride(1),
        H, N, scale=scale, D=D, Br=Br, Bc=Bc,
    )
    return out


class ModelNew(nn.Module):
    """Optimized causal scaled dot-product attention using Triton.

    Drop-in replacement with the same constructor and forward signature
    as the reference PyTorch implementation.
    """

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
        num_tokens = query.shape[0]

        if self.num_kv_heads != self.num_heads:
            r = self.num_heads // self.num_kv_heads
            key = key.repeat_interleave(r, dim=1)
            value = value.repeat_interleave(r, dim=1)

        return _causal_attention_fwd(query, key, value, scale=self.scale)


def get_inputs():
    num_tokens, num_heads, head_size = 83, 8, 64
    dtype = torch.float16
    query = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    key   = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    value = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    return [query, key, value]


def get_init_inputs():
    return [8, 64, None, 8]


if __name__ == "__main__":
    init_inputs = get_init_inputs()
    model = ModelNew(*init_inputs).cuda().eval()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)
