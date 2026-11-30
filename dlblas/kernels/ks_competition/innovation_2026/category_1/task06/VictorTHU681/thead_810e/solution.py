import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _attn_fwd(Q, K, V, O,
              H: tl.constexpr, Hkv: tl.constexpr,
              q_len: tl.constexpr, kv_len: tl.constexpr,
              HEAD_DIM: tl.constexpr, SM_SCALE: tl.constexpr,
              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    h_kv = h // (H // Hkv)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < q_len
    n_mask = offs_n < kv_len

    sqb = q_len * H * HEAD_DIM
    sqm = H * HEAD_DIM
    skb = kv_len * Hkv * HEAD_DIM
    skn = Hkv * HEAD_DIM
    sob = q_len * H * HEAD_DIM
    som = H * HEAD_DIM

    q = tl.load(Q + b * sqb + h * HEAD_DIM + offs_m[:, None] * sqm + offs_d[None, :],
                mask=m_mask[:, None], other=0.0)
    k = tl.load(K + b * skb + h_kv * HEAD_DIM + offs_n[:, None] * skn + offs_d[None, :],
                mask=n_mask[:, None], other=0.0)
    v = tl.load(V + b * skb + h_kv * HEAD_DIM + offs_n[:, None] * skn + offs_d[None, :],
                mask=n_mask[:, None], other=0.0)

    qk = tl.dot(q, tl.trans(k))
    qk = qk * SM_SCALE
    qk = tl.where(n_mask[None, :], qk, float("-inf"))
    m = tl.max(qk, 1)
    p = tl.exp2((qk - m[:, None]) * 1.4426950408889634)
    l = tl.sum(p, 1)
    acc = tl.dot(p.to(tl.float16), v)
    acc = acc / l[:, None]

    tl.store(O + b * sob + h * HEAD_DIM + offs_m[:, None] * som + offs_d[None, :],
             acc.to(tl.float16), mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = 1.0 / (head_size ** 0.5)
        self._cache = None

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        cache = self._cache
        if cache is None or cache[0] != query.shape:
            H = self.num_heads
            Hkv = self.num_kv_heads
            D = self.head_size
            bsz, q_len = query.size()[:2]
            kv_len = key.size(1)
            out = torch.empty_like(query)
            BLOCK_M = 64
            BLOCK_N = triton.next_power_of_2(kv_len)
            grid = (triton.cdiv(q_len, BLOCK_M), bsz * H)
            self._cache = (query.shape, H, Hkv, D, q_len, kv_len, out, grid, BLOCK_M, BLOCK_N, self.scale)
            cache = self._cache
        _, H, Hkv, D, q_len, kv_len, out, grid, BLOCK_M, BLOCK_N, scale = cache

        _attn_fwd[grid](
            query, key, value, out,
            H, Hkv, q_len, kv_len, D, scale, BLOCK_M, BLOCK_N,
            num_warps=4, num_stages=1,
        )
        return out


def get_inputs():
    bsz, seq_len, num_heads, head_size, dtype = 2, 83, 8, 64, torch.float16
    hidden = num_heads * head_size
    query = torch.randn(bsz, seq_len, hidden, dtype=dtype, device="cuda")
    key = torch.randn(bsz, seq_len, hidden, dtype=dtype, device="cuda")
    value = torch.randn(bsz, seq_len, hidden, dtype=dtype, device="cuda")
    return [query, key, value]


def get_init_inputs():
    return [8, 64, 8]
