import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_q_b, stride_q_m, stride_q_h,
    stride_k_b, stride_k_m, stride_k_h,
    stride_v_b, stride_v_m, stride_v_h,
    stride_o_b, stride_o_m, stride_o_h,
    H, Q_LEN, KV_LEN, HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_m = tl.program_id(1)

    b = pid_bh // H
    h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    h_offset = h * HEAD_DIM

    q_ptrs = Q_ptr + b * stride_q_b + offs_m[:, None] * stride_q_m + (h_offset + offs_d[None, :])
    k_ptrs = K_ptr + b * stride_k_b + offs_n[:, None] * stride_k_m + (h_offset + offs_d[None, :])
    v_ptrs = V_ptr + b * stride_v_b + offs_n[:, None] * stride_v_m + (h_offset + offs_d[None, :])
    o_ptrs = O_ptr + b * stride_o_b + offs_m[:, None] * stride_o_m + (h_offset + offs_d[None, :])

    q = tl.load(q_ptrs, mask=offs_m[:, None] < Q_LEN, other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for n_start in range(0, KV_LEN, BLOCK_N):
        n_valid = offs_n < KV_LEN - n_start

        k = tl.load(k_ptrs + n_start * stride_k_m, mask=n_valid[:, None], other=0.0)

        s = tl.dot(q, tl.trans(k)) * SCALE

        s_mask = (offs_m[:, None] < Q_LEN) & (n_valid[None, :])
        s = tl.where(s_mask, s, float("-inf"))

        m_prev = m_i
        m_i = tl.maximum(m_i, tl.max(s, axis=1))

        alpha = tl.exp(m_prev - m_i)
        p = tl.exp(s - m_i[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v = tl.load(v_ptrs + n_start * stride_v_m, mask=n_valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)

    acc = acc / l_i[:, None]
    tl.store(o_ptrs, acc.to(q.dtype), mask=offs_m[:, None] < Q_LEN)


def _triton_attention(query, key, value, scale, num_heads, head_size):
    B, Q_LEN, _ = query.shape
    KV_LEN = key.shape[1]
    H = num_heads
    hidden = H * head_size

    o = torch.empty_like(query)
    stride_b = Q_LEN * hidden
    stride_m = hidden
    stride_h = head_size

    BLOCK_M = 64
    BLOCK_N = 128
    BLOCK_D = head_size

    grid = (B * H, triton.cdiv(Q_LEN, BLOCK_M))
    _attn_fwd_kernel[grid](
        query, key, value, o,
        stride_b, stride_m, stride_h,
        stride_b, stride_m, stride_h,
        stride_b, stride_m, stride_h,
        stride_b, stride_m, stride_h,
        H, Q_LEN, KV_LEN, head_size,
        SCALE=scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
        num_warps=4, num_stages=2,
    )
    return o


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = 1.0 / (head_size ** 0.5)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        return _triton_attention(
            query, key, value,
            scale=self.scale,
            num_heads=self.num_heads,
            head_size=self.head_size,
        )


class ModelNew(Model):
    pass


def get_inputs():
    bsz, seq_len, num_heads, head_size, dtype = 2, 83, 8, 64, torch.float16
    hidden = num_heads * head_size
    query = torch.randn(bsz, seq_len, hidden, dtype=dtype, device="cuda")
    key = torch.randn(bsz, seq_len, hidden, dtype=dtype, device="cuda")
    value = torch.randn(bsz, seq_len, hidden, dtype=dtype, device="cuda")
    return [query, key, value]


def get_init_inputs():
    return [8, 64, 8]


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
