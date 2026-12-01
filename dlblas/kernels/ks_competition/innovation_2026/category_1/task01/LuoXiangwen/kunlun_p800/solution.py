import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    gating_ptr,
    scores_ptr,
    E: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, E)
    x = tl.load(gating_ptr + row * E + offs).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    tl.store(scores_ptr + row * E + offs, e / s)


@triton.jit
def _group_max_kernel(
    scores_ptr,
    group_scores_ptr,
    E: tl.constexpr,
    G: tl.constexpr,
    EPG: tl.constexpr,
):
    row = tl.program_id(0)
    g_offs = tl.arange(0, G)
    e_offs = tl.arange(0, EPG)
    x = tl.load(scores_ptr + row * E + g_offs[:, None] * EPG + e_offs[None, :])
    gm = tl.max(x, axis=1)
    tl.store(group_scores_ptr + row * G + g_offs, gm)


class Model(nn.Module):
    def __init__(self, topk, renormalize, num_expert_group, topk_group,
                 scoring_func="softmax", routed_scaling_factor=1.0):
        super().__init__()
        self.topk = topk
        self.renormalize = renormalize
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor
        self._buf_cache = {}

    def forward(self, hidden_states, gating_output):
        assert hidden_states.size(0) == gating_output.size(0)
        gating = gating_output.contiguous()
        T, E = gating.shape
        G = self.num_expert_group
        EPG = E // G

        key = (T, E, G)
        if key not in self._buf_cache:
            self._buf_cache[key] = (
                torch.empty((T, E), dtype=torch.float32, device=gating.device),
                torch.empty((T, G), dtype=torch.float32, device=gating.device),
            )
        scores, group_scores = self._buf_cache[key]

        # two single-reduction kernels: XTriton cannot mix softmax(1D full)
        # reduction and group-max(2D axis=1) reduction in one kernel
        # (Legalize.cpp reduceNGroup consistency assertion)
        _softmax_kernel[(T,)](
            gating, scores,
            E=E,
            num_warps=4,
            num_stages=1,
        )
        _group_max_kernel[(T,)](
            scores, group_scores,
            E=E, G=G, EPG=EPG,
            num_warps=4,
            num_stages=1,
        )

        # group topk + global topk remain on host (XTriton has no sort/topk)
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(T, G, EPG)
            .reshape(T, -1)
        )
        tmp_scores = scores.masked_fill(~score_mask.bool(), float("-inf"))
        topk_weights, topk_ids = torch.topk(tmp_scores, k=self.topk, dim=-1)

        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        if self.routed_scaling_factor != 1.0:
            topk_weights = topk_weights * self.routed_scaling_factor
        return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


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
    model = ModelNew(*init_inputs).cuda().eval()
    inputs = get_inputs()
    with torch.no_grad():
        topk_weights, topk_ids = model(*inputs)
    print(topk_weights.shape)
    print(topk_ids.shape)
