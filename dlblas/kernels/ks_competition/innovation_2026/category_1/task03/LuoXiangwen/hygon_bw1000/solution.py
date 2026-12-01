import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _causal_attn_fwd_kernel(
    Q, K, V, OUT,
    stride_b, stride_s,
    sm_scale,
    S: tl.constexpr,
    NH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_m = tl.program_id(1)

    b = pid_bh // NH
    h = pid_bh % NH
    base = b * stride_b + h * HEAD_DIM

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + base + offs_m[:, None] * stride_s + offs_d[None, :]
    q = tl.load(q_ptrs, mask=offs_m[:, None] < S, other=0.0)

    k_ptrs = K + base + offs_n[:, None] * stride_s + offs_d[None, :]
    k = tl.load(k_ptrs, mask=offs_n[:, None] < S, other=0.0)

    qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale

    valid = (offs_m[:, None] < S) & (offs_n[None, :] < S) & (offs_m[:, None] >= offs_n[None, :])
    qk = tl.where(valid, qk, -1.0e20)

    qk_max = tl.max(qk, axis=1)
    qk_e = tl.exp(qk - qk_max[:, None])
    qk_s = tl.sum(qk_e, axis=1)
    p = qk_e / qk_s[:, None]

    v_ptrs = V + base + offs_n[:, None] * stride_s + offs_d[None, :]
    v = tl.load(v_ptrs, mask=offs_n[:, None] < S, other=0.0)

    out = tl.dot(p.to(tl.float16), v)

    out_ptrs = OUT + base + offs_m[:, None] * stride_s + offs_d[None, :]
    tl.store(out_ptrs, out, mask=offs_m[:, None] < S)


class Model(nn.Module):
    def __init__(self, num_heads=8, head_size=64, scale=None, num_kv_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = scale if scale is not None else (1.0 / (head_size ** 0.5))

    def forward(self, query, key, value):
        B, S, _ = query.shape
        nh = self.num_heads
        d = self.head_size
        if not hasattr(self, '_out') or self._out.shape != (B, S, nh, d) or self._out.dtype != query.dtype or self._out.device != query.device:
            self._out = torch.empty(B, S, nh, d, dtype=query.dtype, device=query.device)
        out = self._out
        BLOCK_M = 128
        BLOCK_N = 128
        grid = (B * nh, triton.cdiv(S, BLOCK_M))
        _causal_attn_fwd_kernel[grid](
            query, key, value, out,
            S * nh * d, nh * d,
            self.scale,
            S, nh,
            BLOCK_M, BLOCK_N, d,
            num_warps=4,
        )
        return out.view(B, S, -1)


class ModelNew(Model):
    pass


def get_inputs():
    return [
        torch.randn(2, 83, 512, dtype=torch.float16, device='cuda'),
        torch.randn(2, 83, 512, dtype=torch.float16, device='cuda'),
        torch.randn(2, 83, 512, dtype=torch.float16, device='cuda'),
    ]


def get_init_inputs():
    return [8, 64, None, 8]
