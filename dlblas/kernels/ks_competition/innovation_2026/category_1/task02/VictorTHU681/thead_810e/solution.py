import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_moe_topk2_kernel(x, w1, w2, logits, out, n_tokens,
                            hidden: tl.constexpr, inter: tl.constexpr,
                            n_experts: tl.constexpr, renorm: tl.constexpr,
                            block_t: tl.constexpr):
    pid = tl.program_id(0)
    t_offs = pid * block_t + tl.arange(0, block_t)
    t_mask = t_offs < n_tokens
    k = tl.arange(0, hidden)
    n = tl.arange(0, inter)
    e_idx = tl.arange(0, n_experts)

    x_tile = tl.load(x + t_offs[:, None] * hidden + k[None, :],
                     mask=t_mask[:, None], other=0.0).to(tl.float16)
    log = tl.load(logits + t_offs[:, None] * n_experts + e_idx[None, :],
                  mask=t_mask[:, None], other=-1e30).to(tl.float32)

    v0 = tl.max(log, axis=1)
    e0 = tl.argmax(log, axis=1)
    masked = tl.where(e_idx[None, :] == e0[:, None], -float("inf"), log)
    v1 = tl.max(masked, axis=1)
    e1 = tl.argmax(masked, axis=1)

    e1v = tl.exp2((v1 - v0) * 1.4426950408889634)
    if renorm:
        s = 1.0 + e1v
        tw0 = 1.0 / s
        tw1 = e1v / s
    else:
        denom = tl.sum(tl.exp2((log - v0[:, None]) * 1.4426950408889634), axis=1)
        tw0 = 1.0 / denom
        tw1 = e1v / denom

    acc = tl.zeros((block_t, hidden), tl.float32)
    for e in range(n_experts):
        base = e * (2 * inter * hidden)
        gate_w = tl.load(w1 + base + n[None, :] * hidden + k[:, None]).to(tl.float16)
        up_w = tl.load(w1 + base + (inter + n[None, :]) * hidden + k[:, None]).to(tl.float16)
        gate = tl.dot(x_tile, gate_w)
        up = tl.dot(x_tile, up_w)
        act = gate * tl.sigmoid(gate) * up

        base2 = e * (hidden * inter)
        w2_t = tl.load(w2 + base2 + k[None, :] * inter + n[:, None]).to(tl.float16)
        down = tl.dot(act.to(tl.float16), w2_t)

        w_e = tl.where(e0 == e, tw0, 0.0) + tl.where(e1 == e, tw1, 0.0)
        acc += w_e[:, None] * down

    tl.store(out + t_offs[:, None] * hidden + k[None, :], acc, mask=t_mask[:, None])


@triton.jit
def _fused_moe_kernel(x, w1, w2, logits, out, n_tokens,
                      hidden: tl.constexpr, inter: tl.constexpr,
                      n_experts: tl.constexpr, top_k: tl.constexpr,
                      renorm: tl.constexpr, block_t: tl.constexpr):
    pid = tl.program_id(0)
    t_offs = pid * block_t + tl.arange(0, block_t)
    t_mask = t_offs < n_tokens
    k = tl.arange(0, hidden)
    n = tl.arange(0, inter)
    e_idx = tl.arange(0, n_experts)
    rank_idx = tl.arange(0, top_k)

    x_tile = tl.load(x + t_offs[:, None] * hidden + k[None, :],
                     mask=t_mask[:, None], other=0.0).to(tl.float16)
    log = tl.load(logits + t_offs[:, None] * n_experts + e_idx[None, :],
                  mask=t_mask[:, None], other=-1e30).to(tl.float32)

    chosen = tl.zeros((block_t, top_k), tl.float32)
    e_ids = tl.zeros((block_t, top_k), tl.int32)
    remaining = log
    for rank in range(top_k):
        v = tl.max(remaining, axis=1)
        e = tl.argmax(remaining, axis=1)
        chosen = tl.where(rank_idx[None, :] == rank, v[:, None], chosen)
        e_ids = tl.where(rank_idx[None, :] == rank, e[:, None], e_ids)
        remaining = tl.where(e_idx[None, :] == e[:, None], -float("inf"), remaining)

    x_max = tl.max(log, axis=1)
    chosen_exp = tl.exp2((chosen - x_max[:, None]) * 1.4426950408889634)
    if renorm:
        denom = tl.sum(chosen_exp, axis=1)
    else:
        denom = tl.sum(tl.exp2((log - x_max[:, None]) * 1.4426950408889634), axis=1)
    w = chosen_exp / denom[:, None]

    acc = tl.zeros((block_t, hidden), tl.float32)
    for e in range(n_experts):
        base = e * (2 * inter * hidden)
        gate_w = tl.load(w1 + base + n[None, :] * hidden + k[:, None]).to(tl.float16)
        up_w = tl.load(w1 + base + (inter + n[None, :]) * hidden + k[:, None]).to(tl.float16)
        gate = tl.dot(x_tile, gate_w)
        up = tl.dot(x_tile, up_w)
        act = gate * tl.sigmoid(gate) * up

        base2 = e * (hidden * inter)
        w2_t = tl.load(w2 + base2 + k[None, :] * inter + n[:, None]).to(tl.float16)
        down = tl.dot(act.to(tl.float16), w2_t)

        sel = e_ids == e
        w_e = tl.sum(tl.where(sel, w, 0.0), axis=1)
        acc += w_e[:, None] * down

    tl.store(out + t_offs[:, None] * hidden + k[None, :], acc, mask=t_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_experts, top_k, hidden_size, intermediate_size,
                 renormalize=True):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.renormalize = renormalize
        self.w1 = nn.Parameter(torch.empty(num_experts, 2 * intermediate_size, hidden_size))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w2, std=0.02)
        self._w1_f16 = None
        self._w2_f16 = None

    def forward(self, hidden_states, router_logits):
        if self._w1_f16 is None:
            self._w1_f16 = self.w1.detach().to(torch.float16).contiguous()
            self._w2_f16 = self.w2.detach().to(torch.float16).contiguous()
        tokens = hidden_states.shape[0]
        out = torch.empty_like(hidden_states)
        block_t = 32
        grid = (triton.cdiv(tokens, block_t),)
        if self.top_k == 2:
            _fused_moe_topk2_kernel[grid](
                hidden_states, self._w1_f16, self._w2_f16, router_logits, out, tokens,
                self.hidden_size, self.intermediate_size, self.num_experts,
                self.renormalize, block_t, num_warps=4, num_stages=1)
        else:
            _fused_moe_kernel[grid](
                hidden_states, self._w1_f16, self._w2_f16, router_logits, out, tokens,
                self.hidden_size, self.intermediate_size, self.num_experts,
                self.top_k, self.renormalize, block_t, num_warps=4, num_stages=1)
        return out




def get_init_inputs():
    return [8, 2, 128, 64]


# ---- 以下输入定义取自官方 reference（打包时自动对齐）----

def get_inputs():
    # hidden_states: [num_tokens, hidden_size], float16
    # router_logits:  [num_tokens, num_experts], float32
    num_tokens, hidden_size, num_experts = 83, 128, 8
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16, device="cuda")
    router_logits = torch.randn(num_tokens, num_experts, dtype=torch.float32, device="cuda")
    return [hidden_states, router_logits]
