import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _moe_kernel(
    hidden_ptr,
    w1_ptr,
    w2_ptr,
    ids_ptr,
    weights_ptr,
    out_ptr,
    T,
    H: tl.constexpr,
    I: tl.constexpr,
    TOPK: tl.constexpr,
):
    token = tl.program_id(0)
    if token >= T:
        return

    h_offs = tl.arange(0, H)
    i_offs = tl.arange(0, I)

    x = tl.load(hidden_ptr + token * H + h_offs).to(tl.float32)
    out_acc = tl.zeros([H], dtype=tl.float32)

    for k in range(TOPK):
        eid = tl.load(ids_ptr + token * TOPK + k)
        wt = tl.load(weights_ptr + token * TOPK + k).to(tl.float32)

        w1g_ptrs = w1_ptr + eid * (2 * I) * H + i_offs[:, None] * H + h_offs[None, :]
        gate = tl.sum(x[None, :] * tl.load(w1g_ptrs).to(tl.float32), axis=1)

        w1u_ptrs = w1_ptr + eid * (2 * I) * H + (I + i_offs[:, None]) * H + h_offs[None, :]
        up_vec = tl.sum(x[None, :] * tl.load(w1u_ptrs).to(tl.float32), axis=1)

        act = tl.sigmoid(gate) * gate * up_vec

        w2_ptrs = w2_ptr + eid * H * I + h_offs[:, None] * I + i_offs[None, :]
        expert_out = tl.sum(act[None, :] * tl.load(w2_ptrs).to(tl.float32), axis=1)

        out_acc += expert_out * wt

    tl.store(out_ptr + token * H + h_offs, out_acc.to(tl.float16))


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
        T, H = hidden_states.shape
        I = self.intermediate_size

        scores = torch.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = torch.topk(scores, self.top_k, dim=-1)
        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
        topk_weights = topk_weights.to(torch.float16)

        w1 = self.w1.to(torch.float16)
        w2 = self.w2.to(torch.float16)

        output = torch.empty(T, H, dtype=torch.float16, device=hidden_states.device)
        _moe_kernel[(T,)](
            hidden_states, w1, w2, topk_ids, topk_weights, output,
            T, H=H, I=I, TOPK=self.top_k, num_warps=4,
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
