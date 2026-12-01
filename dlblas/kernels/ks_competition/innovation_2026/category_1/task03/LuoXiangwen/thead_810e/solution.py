import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def causal_attn_kernel(
    Q, K, V, Out,
    SCALE: tl.constexpr,
    NUM_TOKENS: tl.constexpr, NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)
    kv_h = pid_h // R
    qt = NUM_HEADS * HEAD_DIM

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(Q + offs_m[:, None] * qt + pid_h * HEAD_DIM + offs_d[None, :],
                mask=offs_m[:, None] < NUM_TOKENS, other=0.0)
    k = tl.load(K + offs_n[:, None] * qt + kv_h * HEAD_DIM + offs_d[None, :],
                mask=offs_n[:, None] < NUM_TOKENS, other=0.0)

    s = tl.dot(q, tl.trans(k)) * SCALE

    causal = offs_m[:, None] >= offs_n[None, :]
    s = tl.where(causal, s, float("-inf"))

    m = tl.max(s, axis=1)
    e = tl.exp(s - m[:, None])
    l = tl.sum(e, axis=1)
    p = e / l[:, None]

    v = tl.load(V + offs_n[:, None] * qt + kv_h * HEAD_DIM + offs_d[None, :],
                mask=offs_n[:, None] < NUM_TOKENS, other=0.0)

    o = tl.dot(p.to(tl.float16), v)

    tl.store(Out + offs_m[:, None] * qt + pid_h * HEAD_DIM + offs_d[None, :],
             o.to(tl.float16), mask=offs_m[:, None] < NUM_TOKENS)


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64,
                 scale: float = None, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale or 1.0 / (head_size ** 0.5)
        self.num_kv_heads = num_kv_heads
        self.r = num_heads // num_kv_heads

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor) -> torch.Tensor:
        num_tokens = query.shape[0]
        out = torch.empty((num_tokens, self.num_heads * self.head_size),
                          dtype=query.dtype, device=query.device)
        grid = (self.num_heads, triton.cdiv(num_tokens, 128))
        causal_attn_kernel[grid](
            query, key, value, out,
            SCALE=self.scale,
            NUM_TOKENS=num_tokens, NUM_HEADS=self.num_heads, HEAD_DIM=self.head_size,
            R=self.r, BLOCK_M=128, BLOCK_N=128, num_warps=8,
        )
        return out


class ModelNew(Model):
    pass


def get_inputs():
    num_tokens, num_heads, head_size = 83, 8, 64
    dtype = torch.float16
    query = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    key = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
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
