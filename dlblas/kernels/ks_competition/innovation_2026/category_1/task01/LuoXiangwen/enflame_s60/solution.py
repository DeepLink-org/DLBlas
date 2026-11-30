import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def moe_routing_kernel(
    gating_ptr, weights_ptr, ids_ptr,
    T,
    E: tl.constexpr, G: tl.constexpr, K: tl.constexpr,
    E_PER_G: tl.constexpr, TOPK_GROUP: tl.constexpr,
    RENORMALIZE: tl.constexpr, NUM_SPC: tl.constexpr,
):
    pid = tl.program_id(0)
    for token in range(pid, T, NUM_SPC):
        offs = tl.arange(0, E)
        # 1) load one full expert row (256 experts, fp32)
        x = tl.load(gating_ptr + token * E + offs)

        # 2) softmax over experts (numerically stable)
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        s = tl.sum(e, axis=0)
        scores = e / s

        # 3) group max: (G, E_PER_G) -> (G,)
        sg = tl.reshape(scores, (G, E_PER_G))
        gmax = tl.max(sg, axis=1)

        # 4) topk_group selection over G groups (iterative masked argmax)
        gids = tl.zeros((TOPK_GROUP,), dtype=tl.int32)
        gcur = gmax
        for i in tl.static_range(TOPK_GROUP):
            mv = tl.max(gcur, axis=0)
            mi = tl.max(tl.where(gcur == mv, tl.arange(0, G), -1), axis=0)
            gids = tl.where(tl.arange(0, TOPK_GROUP) == i, mi, gids)
            gcur = tl.where(tl.arange(0, G) == mi, float("-inf"), gcur)

        # 5) keep mask: expert belongs to one of the selected groups
        exp_group = tl.arange(0, E) // E_PER_G
        keep_cnt = tl.sum(tl.where(exp_group[:, None] == gids[None, :], 1, 0), axis=1)
        keep = keep_cnt > 0
        mscores = tl.where(keep, scores, float("-inf"))

        # 6) topk over experts (iterative masked argmax, descending order)
        tvals = tl.zeros((K,), dtype=tl.float32)
        tids = tl.zeros((K,), dtype=tl.int32)
        tcur = mscores
        for i in tl.static_range(K):
            mv = tl.max(tcur, axis=0)
            mi = tl.max(tl.where(tcur == mv, tl.arange(0, E), -1), axis=0)
            tvals = tl.where(tl.arange(0, K) == i, mv, tvals)
            tids = tl.where(tl.arange(0, K) == i, mi, tids)
            tcur = tl.where(tl.arange(0, E) == mi, float("-inf"), tcur)

        # 7) renormalize
        if RENORMALIZE:
            ts = tl.sum(tvals, axis=0)
            tvals = tvals / ts

        koffs = tl.arange(0, K)
        tl.store(weights_ptr + token * K + koffs, tvals)
        tl.store(ids_ptr + token * K + koffs, tids)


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
        assert scoring_func == "softmax", "Triton kernel supports softmax scoring only"
        self.topk = topk
        self.renormalize = renormalize
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor

    def forward(self, hidden_states, gating_output):
        assert hidden_states.size(0) == gating_output.size(0)
        T = gating_output.size(0)
        E = gating_output.size(1)
        G = self.num_expert_group
        K = self.topk
        E_PER_G = E // G
        gating = gating_output.contiguous()
        weights = torch.empty((T, K), device=gating_output.device, dtype=torch.float32)
        ids = torch.empty((T, K), device=gating_output.device, dtype=torch.int32)
        moe_routing_kernel[(24,)](
            gating, weights, ids, T,
            E=E, G=G, K=K, E_PER_G=E_PER_G, TOPK_GROUP=self.topk_group,
            RENORMALIZE=self.renormalize, NUM_SPC=24, num_warps=1,
        )
        if self.routed_scaling_factor != 1.0:
            weights = weights * self.routed_scaling_factor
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
