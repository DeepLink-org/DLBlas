import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_gcu
import triton
import triton.language as tl
import triton_gcu, triton_gcu.triton


@triton.jit(do_not_specialize=["L"])
def _attn_fwd_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr, L,
    H: tl.constexpr, D: tl.constexpr, scale: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    h = pid % H
    b = pid // H
    s_l = H * D
    s_h = D
    log2e_scaled = 1.4426950408889634 * scale

    base = b * (L * H * D) + h * s_h
    offs_d = tl.arange(0, D)
    offs_m = tl.arange(0, BLOCK)
    offs_n = tl.arange(0, BLOCK)

    q = tl.load(q_ptr + base + offs_m[:, None] * s_l + offs_d[None, :],
                mask=offs_m[:, None] < L, other=0.0)
    k_t = tl.load(k_ptr + base + offs_n[None, :] * s_l + offs_d[:, None],
                  mask=offs_n[None, :] < L, other=0.0)
    v = tl.load(v_ptr + base + offs_n[:, None] * s_l + offs_d[None, :],
                mask=offs_n[:, None] < L, other=0.0)

    qk = tl.dot(q, k_t)
    qk = tl.where(offs_n[None, :] < L, qk, float("-inf"))
    m = tl.max(qk, axis=1)
    p = tl.math.exp2((qk - m[:, None]) * log2e_scaled)
    l = tl.sum(p, axis=1)
    acc = tl.dot(p.to(tl.float16), v)
    o = acc / l[:, None]

    tl.store(o_ptr + base + offs_m[:, None] * s_l + offs_d[None, :],
             o.to(tl.float16), mask=offs_m[:, None] < L)


def _attention_forward(query, key, value, num_heads, head_size, scale):
    if not query.is_contiguous():
        query = query.contiguous()
    if not key.is_contiguous():
        key = key.contiguous()
    if not value.is_contiguous():
        value = value.contiguous()

    bsz, q_len = query.size()[:2]
    H = num_heads
    D = head_size

    out = torch.empty_like(query)

    BLOCK = triton.next_power_of_2(q_len)

    _attn_fwd_kernel[(bsz * H,)](
        query, key, value, out, q_len,
        H=H, D=D, scale=scale, BLOCK=BLOCK,
        num_warps=1, num_stages=2,
    )
    return out


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = 1.0 / (head_size ** 0.5)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        return _attention_forward(query, key, value,
                                  self.num_heads, self.head_size, self.scale)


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
    print(out.shape)
