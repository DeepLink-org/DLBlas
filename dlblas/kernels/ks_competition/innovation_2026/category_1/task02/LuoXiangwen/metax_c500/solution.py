import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _weighted_reduce_kernel(
    expert_out_all_ptr, topk_ids_ptr, topk_w_ptr, out_ptr,
    num_tokens, TOP_K, H,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    offs_h = h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for j in range(TOP_K):
        e = tl.load(topk_ids_ptr + t * TOP_K + j).to(tl.int32)
        w = tl.load(topk_w_ptr + t * TOP_K + j)
        e_offs = (e * num_tokens + t) * H + offs_h
        val = tl.load(expert_out_all_ptr + e_offs, mask=h_mask, other=0.0).to(tl.float32)
        acc += val * w
    tl.store(out_ptr + t * H + offs_h, acc.to(out_ptr.dtype.element_ty), mask=h_mask)


class Model(nn.Module):
    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.renormalize = renormalize
        self.w1 = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_size, hidden_size)
        )
        self.w2 = nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size)
        )
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w2, std=0.02)

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        dtype = hidden_states.dtype

        if not hasattr(self, '_cached_dtype') or self._cached_dtype != dtype:
            self._w1_flat = self.w1.data.to(dtype).permute(2, 0, 1).reshape(self.hidden_size, self.num_experts * 2 * self.intermediate_size).contiguous()
            self._w2_t = self.w2.data.to(dtype).transpose(1, 2).contiguous()
            self._cached_dtype = dtype

        if self.renormalize:
            topk_logits, topk_ids = torch.topk(router_logits, self.top_k, dim=-1)
            topk_weights = torch.softmax(topk_logits, dim=-1).to(dtype)
        else:
            scores = torch.softmax(router_logits, dim=-1)
            topk_weights, topk_ids = torch.topk(scores, self.top_k, dim=-1)
            topk_weights = topk_weights.to(dtype)

        gate_up_flat = torch.mm(hidden_states, self._w1_flat)
        gate_up_all = gate_up_flat.view(num_tokens, self.num_experts, 2 * self.intermediate_size)
        gate, up = gate_up_all.chunk(2, dim=-1)
        act_all = F.silu(gate) * up
        expert_out_all = torch.matmul(act_all.permute(1, 0, 2), self._w2_t)

        output = torch.empty(num_tokens, self.hidden_size, dtype=dtype, device=hidden_states.device)
        BLOCK_H = 128
        grid = (num_tokens, triton.cdiv(self.hidden_size, BLOCK_H))
        _weighted_reduce_kernel[grid](
            expert_out_all, topk_ids, topk_weights, output,
            num_tokens, self.top_k, self.hidden_size,
            BLOCK_H=BLOCK_H,
            num_warps=4,
        )
        return output


class ModelNew(Model):
    pass


def get_inputs():
    num_tokens, hidden_size, num_experts = 83, 128, 8
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16, device="cuda")
    router_logits = torch.randn(num_tokens, num_experts, dtype=torch.float32, device="cuda")
    return [hidden_states, router_logits]


def get_init_inputs():
    return [8, 2, 128, 64]


if __name__ == "__main__":
    torch.manual_seed(42)
    model = Model(*get_init_inputs()).eval().cuda()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    print(out.shape if not isinstance(out, (tuple, list)) else [o.shape for o in out])
