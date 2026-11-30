import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def sdpa_fwd_kernel(
    Q, K, V, O,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    B, H, M, N, D, SCALE,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr
):
    pid = tl.program_id(0)
    n_q_blocks = tl.cdiv(M, BLOCK_M)
    bh = pid // n_q_blocks
    qb = pid % n_q_blocks
    b = bh // H
    h = bh % H

    offs_m = qb * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < M
    d_mask = offs_d < D
    tl.max_contiguous(offs_d, BLOCK_D)
    tl.multiple_of(offs_d, 8)
    tl.max_contiguous(offs_m, BLOCK_M)
    tl.multiple_of(offs_m, 8)

    q_ptrs = Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float16)
    q = (q * SCALE).to(tl.float16)

    m_i = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    tl.max_contiguous(offs_n, BLOCK_N)
    tl.multiple_of(offs_n, 8)
    for n_start in range(0, N, BLOCK_N):
        n_idx = n_start + offs_n
        n_mask = n_idx < N

        k_ptrs = K + b * stride_kb + h * stride_kh + n_idx[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = V + b * stride_vb + h * stride_vh + n_idx[:, None] * stride_vn + offs_d[None, :] * stride_vd
        k = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float16)
        v = tl.load(v_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

        scores = tl.dot(q, tl.trans(k))
        scores = tl.where(n_mask[None, :], scores, -float("inf"))

        block_max = tl.max(scores, axis=1)
        new_m = tl.maximum(m_i, block_max)

        scores_shifted = scores - new_m[:, None]
        p = tl.exp(scores_shifted)
        alpha = tl.exp(m_i - new_m)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v)

        m_i = new_m

    o = acc / l_i[:, None]
    o_ptrs = O + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, o.to(tl.float16), mask=m_mask[:, None] & d_mask[None, :])


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = 1.0 / (head_size ** 0.5)

    def _sdpa_triton(self, q, k, v):
        B, Hq, M, D = q.shape
        Bk, Hk, N, Dk = k.shape
        BLOCK_M = 64
        BLOCK_N = 128
        BLOCK_D = 64

        o = torch.empty_like(q)

        s_qb, s_qh, s_qm, s_qd = q.stride()
        s_kb, s_kh, s_kn, s_kd = k.stride()
        s_vb, s_vh, s_vn, s_vd = v.stride()
        s_ob, s_oh, s_om, s_od = o.stride()

        grid = (int((M + BLOCK_M - 1) // BLOCK_M) * B * Hq,)
        sdpa_fwd_kernel[grid](
            q, k, v, o,
            s_qb, s_qh, s_qm, s_qd,
            s_kb, s_kh, s_kn, s_kd,
            s_vb, s_vh, s_vn, s_vd,
            s_ob, s_oh, s_om, s_od,
            B, Hq, M, N, D, self.scale,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
            num_warps=8, num_stages=3
        )
        return o

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len = query.size()[:2]
        kv_len = key.size(1)
        q = query.view(bsz, q_len, self.num_heads, self.head_size).transpose(1, 2)
        k = key.view(bsz, kv_len, self.num_kv_heads, self.head_size).transpose(1, 2)
        v = value.view(bsz, kv_len, self.num_kv_heads, self.head_size).transpose(1, 2)

        orig_dtype = q.dtype
        q_in = q if q.dtype == torch.float16 else q.to(torch.float16)
        k_in = k if k.dtype == torch.float16 else k.to(torch.float16)
        v_in = v if v.dtype == torch.float16 else v.to(torch.float16)
        out = self._sdpa_triton(q_in, k_in, v_in).to(orig_dtype)

        return out.transpose(1, 2).reshape(bsz, q_len, -1)


class ModelNew(Model):
    pass


def get_inputs():
    bsz, seq_len, num_heads, head_size, dtype = 2, 83, 8, 64, torch.float16
    hidden = num_heads * head_size
    query = torch.randn(bsz, seq_len, hidden, dtype=dtype)
    key = torch.randn(bsz, seq_len, hidden, dtype=dtype)
    value = torch.randn(bsz, seq_len, hidden, dtype=dtype)
    return [query, key, value]


def get_init_inputs():
    return [8, 64, 8]


if __name__ == "__main__":
    init_inputs = get_init_inputs()
    model = Model(*init_inputs)
    inputs = get_inputs()
    if torch.cuda.is_available():
        model = model.cuda()
        inputs = [t.cuda() for t in inputs]
    model.eval()
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)
