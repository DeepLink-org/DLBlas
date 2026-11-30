import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

LOG2_E = tl.constexpr(1.4426950408889634)

GCU_NUM_GRID = 24
GCU_MAX_DSM_MEMORY = int(1.5 * 1024 * 1024)

_BLOCK_M = 64
_BLOCK_N = 128

_DSM_BYTES = (_BLOCK_M * 64 * 2 + 2 * _BLOCK_N * 64 * 2
              + _BLOCK_M * _BLOCK_N * 4 + _BLOCK_M * _BLOCK_N * 2
              + _BLOCK_M * 64 * 4)
assert _DSM_BYTES <= GCU_MAX_DSM_MEMORY


@triton.jit
def _causal_attn_fwd(
    q_ptr, k_ptr, v_ptr, o_ptr,
    seq_len, num_heads, head_dim, scale,
    stride_s, stride_h, stride_d,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPC: tl.constexpr,
):
    pid = tl.program_id(0)
    num_q_blocks = tl.cdiv(seq_len, BLOCK_M)
    num_k_blocks = tl.cdiv(seq_len, BLOCK_N)
    total_work = num_heads * num_q_blocks

    for work_id in range(pid, total_work, NUM_SPC):
        if work_id < total_work:
            head = work_id // num_q_blocks
            q_block = work_id % num_q_blocks

            q_start = q_block * BLOCK_M
            offs_m = q_start + tl.arange(0, BLOCK_M)
            offs_d = tl.arange(0, HEAD_DIM)
            q_mask = offs_m < seq_len

            q_ptrs = q_ptr + head * stride_h + offs_m[:, None] * stride_s + offs_d[None, :] * stride_d
            q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

            m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
            l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
            acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

            for k_block in range(0, num_k_blocks):
                k_start = k_block * BLOCK_N
                if k_start <= q_start + BLOCK_M - 1:
                    offs_n = k_start + tl.arange(0, BLOCK_N)
                    k_mask = offs_n < seq_len

                    k_ptrs = k_ptr + head * stride_h + offs_d[:, None] * stride_d + offs_n[None, :] * stride_s
                    v_ptrs = v_ptr + head * stride_h + offs_n[:, None] * stride_s + offs_d[None, :] * stride_d
                    k_t = tl.load(k_ptrs, mask=k_mask[None, :], other=0.0)
                    v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)

                    s = tl.dot(q, k_t) * scale

                    causal_mask = offs_n[None, :] <= offs_m[:, None]
                    s = tl.where(causal_mask, s, float("-inf"))

                    m_new = tl.maximum(m_i, tl.max(s, axis=1))
                    alpha = tl.math.exp2((m_i - m_new) * LOG2_E)
                    p = tl.math.exp2((s - m_new[:, None]) * LOG2_E)
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
                    m_i = m_new

            acc = acc / l_i[:, None]
            o_ptrs = o_ptr + head * stride_h + offs_m[:, None] * stride_s + offs_d[None, :] * stride_d
            tl.store(o_ptrs, acc.to(tl.float16), mask=q_mask[:, None])


def _sdpa_triton(query, key, value, scale):
    seq_len, num_heads, head_dim = query.shape
    out = torch.empty_like(query)
    stride_s, stride_h, stride_d = query.stride()
    num_q_blocks = triton.cdiv(seq_len, _BLOCK_M)
    total_work = num_heads * num_q_blocks
    grid = (min(total_work, GCU_NUM_GRID),)
    _causal_attn_fwd[grid](
        query, key, value, out,
        seq_len, num_heads, head_dim, scale,
        stride_s, stride_h, stride_d,
        BLOCK_M=_BLOCK_M, BLOCK_N=_BLOCK_N, HEAD_DIM=head_dim,
        NUM_SPC=GCU_NUM_GRID, num_warps=1,
    )
    return out


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64,
                 scale: float = None, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale or 1.0 / (head_size ** 0.5)
        self.num_kv_heads = num_kv_heads

    def forward(self, query, key, value):
        if self.num_kv_heads != self.num_heads:
            r = self.num_heads // self.num_kv_heads
            key = key.repeat_interleave(r, dim=1)
            value = value.repeat_interleave(r, dim=1)
        num_tokens = query.shape[0]
        out = _sdpa_triton(query, key, value, self.scale)
        return out.reshape(num_tokens, self.num_heads * self.head_size)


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
