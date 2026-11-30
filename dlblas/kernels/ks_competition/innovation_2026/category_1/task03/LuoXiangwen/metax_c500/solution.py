import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _causal_attn_kernel(
    Q, K, V, O, sm_scale,
    N_CTX,
    NUM_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    head = tl.program_id(0)
    stride_d = 1
    stride_h = HEAD_DIM
    stride_t = NUM_HEADS * HEAD_DIM

    q_base = Q + head * stride_h
    k_base = K + head * stride_h
    v_base = V + head * stride_h
    o_base = O + head * stride_h

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = q_base + offs_m[:, None] * stride_t + offs_d[None, :] * stride_d
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    k_ptrs = k_base + offs_d[:, None] * stride_d + offs_n[None, :] * stride_t
    k = tl.load(k_ptrs, mask=offs_n[None, :] < N_CTX, other=0.0)

    qk = tl.dot(q, k) * sm_scale

    causal_mask = offs_m[:, None] >= offs_n[None, :]
    n_mask = offs_n[None, :] < N_CTX
    qk = tl.where(causal_mask & n_mask, qk, -1.0e20)

    m_i = tl.max(qk, axis=1)
    p = tl.exp(qk - m_i[:, None])
    l_i = tl.sum(p, axis=1)

    v_ptrs = v_base + offs_n[:, None] * stride_t + offs_d[None, :] * stride_d
    v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

    p = p.to(v.dtype)
    acc = tl.dot(p, v)
    acc = acc / l_i[:, None]

    o_ptrs = o_base + offs_m[:, None] * stride_t + offs_d[None, :] * stride_d
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64,
                 scale: float = None, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale or 1.0 / (head_size ** 0.5)
        self.num_kv_heads = num_kv_heads
        self._o = None
        self._BLOCK_M = 0
        self._grid = (num_heads,)
        self._hidden = num_heads * head_size

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor) -> torch.Tensor:
        num_tokens = query.shape[0]
        if self._o is None or self._o.shape[0] != num_tokens:
            self._o = torch.empty(num_tokens, self.num_heads, self.head_size,
                                  dtype=query.dtype, device=query.device)
            self._BLOCK_M = triton.next_power_of_2(num_tokens)
        _causal_attn_kernel[self._grid](
            query, key, value, self._o, self.scale,
            num_tokens,
            NUM_HEADS=self.num_heads,
            BLOCK_M=self._BLOCK_M, BLOCK_N=self._BLOCK_M, HEAD_DIM=self.head_size,
            num_warps=8, num_stages=1,
        )
        return self._o.view(num_tokens, self._hidden)


class ModelNew(Model):
    pass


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
    model = Model(*init_inputs).cuda().eval()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)
