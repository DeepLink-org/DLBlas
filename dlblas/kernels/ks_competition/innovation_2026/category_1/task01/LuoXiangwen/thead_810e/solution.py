import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _moe_gating_kernel(
    gating_ptr, weights_ptr, ids_ptr,
    E: tl.constexpr, topk: tl.constexpr,
    n_group: tl.constexpr, topk_group: tl.constexpr,
    epg: tl.constexpr,
    renorm: tl.constexpr, use_sigmoid: tl.constexpr,
    scaling_factor,
    BLOCK_E: tl.constexpr,
):
    token = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    g = e // epg
    logits = tl.load(gating_ptr + token * E + e).to(tl.float32)

    if use_sigmoid:
        scores = 1.0 / (1.0 + tl.exp(-logits))
    else:
        m = tl.max(logits, axis=0)
        ex = tl.exp(logits - m)
        scores = ex / tl.sum(ex, axis=0)

    gg = tl.arange(0, n_group)
    gm = tl.zeros([n_group], tl.float32)
    for i in range(n_group):
        gmax = tl.max(tl.where(g == i, logits, -float("inf")), axis=0)
        gm = tl.where(gg == i, gmax, gm)

    chosen = tl.zeros([n_group], tl.int32)
    for k in range(topk_group):
        cand = tl.where(chosen == 1, -float("inf"), gm)
        gstar = tl.argmax(cand, axis=0)
        chosen = tl.where(gg == gstar, 1, chosen)

    valid = tl.zeros([BLOCK_E], tl.int32)
    for i in range(n_group):
        cg = tl.sum(tl.where(gg == i, chosen, 0), axis=0)
        valid = tl.where(g == i, cg, valid)

    selected = tl.zeros([BLOCK_E], tl.int32)
    r = tl.arange(0, topk)
    chosen_logit = tl.zeros([topk], tl.float32)
    chosen_id = tl.zeros([topk], tl.int32)
    for k in range(topk):
        cand = tl.where((valid == 1) & (selected == 0), logits, -float("inf"))
        eid = tl.argmax(cand, axis=0)
        val = tl.max(cand, axis=0)
        chosen_logit = tl.where(r == k, val, chosen_logit)
        chosen_id = tl.where(r == k, eid, chosen_id)
        selected = tl.where(e == eid, 1, selected)

    if use_sigmoid:
        w = 1.0 / (1.0 + tl.exp(-chosen_logit))
    else:
        lm = tl.max(chosen_logit, axis=0)
        we = tl.exp(chosen_logit - lm)
        w = we / tl.sum(we, axis=0)
    if renorm:
        w = w / tl.sum(w, axis=0)
    w = w * scaling_factor

    tl.store(weights_ptr + token * topk + r, w)
    tl.store(ids_ptr + token * topk + r, chosen_id)


class Model(nn.Module):
    def __init__(
        self,
        topk: int,
        renormalize: bool,
        num_expert_group: int,
        topk_group: int,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
    ):
        super().__init__()
        self.topk = topk
        self.renormalize = renormalize
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor

    def forward(self, hidden_states, gating_output):
        assert hidden_states.size(0) == gating_output.size(0)

        T, E = gating_output.shape
        topk = self.topk
        weights = torch.empty((T, topk), dtype=torch.float32, device=gating_output.device)
        ids = torch.empty((T, topk), dtype=torch.int32, device=gating_output.device)
        epg = E // self.num_expert_group
        use_sigmoid = 1 if self.scoring_func == "sigmoid" else 0
        BLOCK_E = triton.next_power_of_2(E)
        _moe_gating_kernel[(T,)](
            gating_output, weights, ids,
            E, topk, self.num_expert_group, self.topk_group, epg,
            self.renormalize, use_sigmoid, float(self.routed_scaling_factor),
            BLOCK_E, num_warps=8,
        )
        return weights, ids


class ModelNew(Model):
    pass


def get_inputs():
    num_tokens, hidden_size, num_experts = 83, 7168, 256
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16, device="cuda")
    gating_output = torch.randn(num_tokens, num_experts, dtype=torch.float32, device="cuda")
    return [hidden_states, gating_output]


def get_init_inputs():
    return [8, True, 8, 4]


if __name__ == "__main__":
    torch.manual_seed(42)
    init_inputs = get_init_inputs()
    model = Model(*init_inputs).eval()
    inputs = get_inputs()
    with torch.no_grad():
        topk_weights, topk_ids = model(*inputs)
    print(topk_weights.shape)
    print(topk_ids.shape)
