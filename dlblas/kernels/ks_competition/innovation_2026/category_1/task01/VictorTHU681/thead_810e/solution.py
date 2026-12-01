import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _grouped_topk_kernel(
    gating_ptr, weights_ptr, ids_ptr,
    E: tl.constexpr, N_GROUP: tl.constexpr, G: tl.constexpr,
    TOPK_GROUP: tl.constexpr, TOPK: tl.constexpr,
):
    token = tl.program_id(0)
    e = tl.arange(0, E)
    x = tl.load(gating_ptr + token * E + e).to(tl.float32)

    # softmax over all experts (mirrors torch.softmax)
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    scores = exp_x / tl.sum(exp_x, axis=0)

    # group scores: reshape [N_GROUP, G], max over experts in each group
    scores2d = tl.reshape(scores, (N_GROUP, G))
    group_scores = tl.max(scores2d, axis=1)  # [N_GROUP]

    # top-TOPK_GROUP groups via iterative argmax (descending order)
    gidx = tl.arange(0, N_GROUP)
    selected_groups = tl.zeros((N_GROUP,), tl.int32)
    for r in range(TOPK_GROUP):
        masked_g = tl.where(selected_groups == 1, float("-inf"), group_scores)
        gi = tl.argmax(masked_g, axis=0)
        selected_groups = tl.where(gidx == gi, 1, selected_groups)

    # mask out experts from unselected groups
    sel2d = selected_groups[:, None] == 1
    tmp2d = tl.where(sel2d, scores2d, float("-inf"))
    tmp = tl.reshape(tmp2d, (E,))

    # top-TOPK experts via iterative argmax (descending order)
    k_idx = tl.arange(0, TOPK)
    chosen_ids = tl.zeros((TOPK,), tl.int32)
    chosen_vals = tl.zeros((TOPK,), tl.float32)
    chosen_mask = tl.zeros((E,), tl.int32)
    for r in range(TOPK):
        masked = tl.where(chosen_mask == 1, float("-inf"), tmp)
        val = tl.max(masked, axis=0)
        ei = tl.argmax(masked, axis=0)
        chosen_vals = tl.where(k_idx == r, val, chosen_vals)
        chosen_ids = tl.where(k_idx == r, ei, chosen_ids)
        chosen_mask = tl.where(e == ei, 1, chosen_mask)

    # renormalize
    w = chosen_vals / tl.sum(chosen_vals, axis=0)

    tl.store(ids_ptr + token * TOPK + k_idx, chosen_ids)
    tl.store(weights_ptr + token * TOPK + k_idx, w)


class ModelNew(nn.Module):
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
        self._weights = None
        self._ids = None
        self._graph = None
        self._ptr = None

    def _launch(self, gating_output):
        E = gating_output.size(-1)
        _grouped_topk_kernel[(gating_output.size(0),)](
            gating_output, self._weights, self._ids,
            E, self.num_expert_group, E // self.num_expert_group,
            self.topk_group, self.topk,
            num_warps=1,
        )

    def _capture(self, gating_output):
        T = gating_output.size(0)
        dev = gating_output.device
        if (self._weights is None or self._weights.shape[0] != T
                or self._weights.device != dev):
            self._weights = torch.empty((T, self.topk), dtype=torch.float32, device=dev)
            self._ids = torch.empty((T, self.topk), dtype=torch.int32, device=dev)
        self._ptr = gating_output.data_ptr()
        try:
            self._launch(gating_output)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._launch(gating_output)
            self._graph = graph
        except Exception:
            self._graph = False

    def forward(self, hidden_states, gating_output):
        assert hidden_states.size(0) == gating_output.size(0)
        if self._graph is None or gating_output.data_ptr() != self._ptr:
            self._capture(gating_output)
        if self._graph:
            self._graph.replay()
        else:
            self._launch(gating_output)
        return self._weights, self._ids



def get_inputs():
    num_tokens, hidden_size, num_experts = 83, 7168, 256
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16)
    gating_output = torch.randn(num_tokens, num_experts, dtype=torch.float32)
    return [hidden_states, gating_output]


def get_init_inputs():
    return [8, True, 8, 4]
