import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _grouped_topk_kernel(
    gating_ptr,       # [T, E] float32
    weights_ptr,      # [T, K] float32
    ids_ptr,          # [T, K] int32
    E: tl.constexpr,
    G: tl.constexpr,          # num_expert_group
    EPG: tl.constexpr,        # experts per group
    K: tl.constexpr,          # topk
    TG: tl.constexpr,         # topk_group
    RENORMALIZE: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, E)
    x = tl.load(gating_ptr + row * E + offs)

    # Per-group max of the raw logits. softmax/sigmoid are monotonic, so the
    # ranking of group maxima (and of experts) is identical to the ranking of
    # the raw logits -- selecting on raw values is numerically more robust.
    x2d = tl.reshape(x, (G, EPG))
    gm = tl.max(x2d, axis=1)

    # Top-TG groups by their best expert score (iterative argmax).
    gidx = tl.zeros([TG], dtype=tl.int32)
    gs = gm
    g_offs = tl.arange(0, G)
    for i in tl.static_range(TG):
        gv, gi = tl.max(gs, axis=0, return_indices=True)
        mi = tl.arange(0, TG) == i
        gidx = tl.where(mi, gi, gidx)
        gs = tl.where(g_offs == gi, float("-inf"), gs)

    # Mask that zeroes out experts from unchosen groups.
    chosen = tl.zeros([G], dtype=tl.int1)
    for i in tl.static_range(TG):
        gi = tl.sum(tl.where(tl.arange(0, TG) == i, gidx, 0))
        chosen = chosen | (g_offs == gi)

    mask2d = tl.broadcast_to(chosen[:, None], (G, EPG))
    mask1d = tl.reshape(mask2d, (E,))
    xm = tl.where(mask1d, x, float("-inf"))

    # Top-K experts among the chosen groups (iterative argmax).
    topk_ids = tl.zeros([K], dtype=tl.int32)
    xsel = tl.zeros([K], dtype=tl.float32)
    cur = xm
    for i in tl.static_range(K):
        val, idx = tl.max(cur, axis=0, return_indices=True)
        mi = tl.arange(0, K) == i
        topk_ids = tl.where(mi, idx, topk_ids)
        xsel = tl.where(mi, val, xsel)
        cur = tl.where(offs == idx, float("-inf"), cur)

    # Weights: softmax of the selected logits, renormalized.
    if RENORMALIZE:
        m8 = tl.max(xsel, axis=0)
        w = tl.exp(xsel - m8)
        w = w / tl.sum(w, axis=0)
    else:
        mfull = tl.max(x, axis=0)
        e = tl.exp(x - mfull)
        s = tl.sum(e, axis=0)
        w = tl.exp(xsel - mfull) / s
    w = w * SCALE

    w_offs = tl.arange(0, K)
    tl.store(weights_ptr + row * K + w_offs, w)
    tl.store(ids_ptr + row * K + w_offs, topk_ids)


def _is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


def _grouped_topk_triton(gating_output, topk, renormalize, num_expert_group,
                         topk_group, routing_scaling_factor):
    gating_output = gating_output.contiguous()
    T, E = gating_output.shape
    G = num_expert_group
    EPG = E // G
    weights = torch.empty((T, topk), dtype=torch.float32, device=gating_output.device)
    ids = torch.empty((T, topk), dtype=torch.int32, device=gating_output.device)
    _grouped_topk_kernel[(T,)](
        gating_output, weights, ids,
        E=E, G=G, EPG=EPG, K=topk, TG=topk_group,
        RENORMALIZE=renormalize, SCALE=float(routing_scaling_factor),
        num_warps=1,
    )
    return weights, ids


def _grouped_topk_ref(gating_output, topk, renormalize, num_expert_group,
                      topk_group, scoring_func, routed_scaling_factor):
    if scoring_func == "softmax":
        scores = torch.softmax(gating_output, dim=-1)
    elif scoring_func == "sigmoid":
        scores = gating_output.sigmoid()
    else:
        raise ValueError(f"Unsupported scoring_func: {scoring_func}")

    num_token = scores.size(0)
    experts_per_group = scores.size(-1) // num_expert_group
    group_scores = scores.view(num_token, num_expert_group, -1).max(dim=-1).values
    group_idx = torch.topk(group_scores, k=topk_group, dim=-1)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)
    score_mask = (group_mask.unsqueeze(-1)
                  .expand(num_token, num_expert_group, experts_per_group)
                  .reshape(num_token, -1))
    tmp_scores = scores.masked_fill(~score_mask.bool(), float("-inf"))
    topk_weights, topk_ids = torch.topk(tmp_scores, k=topk, dim=-1)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * routed_scaling_factor
    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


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

    def forward(self, hidden_states, gating_output):
        assert hidden_states.size(0) == gating_output.size(0)

        topk = self.topk
        G = self.num_expert_group
        TG = self.topk_group
        E = gating_output.size(-1)
        EPG = E // G

        use_triton = (
            gating_output.is_cuda
            and self.scoring_func == "softmax"
            and _is_pow2(E) and _is_pow2(G) and _is_pow2(EPG)
            and _is_pow2(topk) and _is_pow2(TG)
            and E == G * EPG
            and topk <= TG * EPG
        )
        if use_triton:
            return _grouped_topk_triton(
                gating_output, topk, self.renormalize, G, TG,
                self.routed_scaling_factor)
        return _grouped_topk_ref(
            gating_output, topk, self.renormalize, G, TG,
            self.scoring_func, self.routed_scaling_factor)


def get_inputs():
    # hidden_states: [num_tokens, hidden_size], float16 — only used for batch-size check
    # gating_output: [num_tokens, num_experts], float32
    num_tokens, hidden_size, num_experts = 83, 7168, 256
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16)
    gating_output = torch.randn(num_tokens, num_experts, dtype=torch.float32)
    return [hidden_states, gating_output]


class ModelNew(Model):
    pass


def get_init_inputs():
    # topk=8, renormalize=True, num_expert_group=8, topk_group=4
    return [8, True, 8, 4]


if __name__ == "__main__":
    init_inputs = get_init_inputs()
    model = Model(*init_inputs).eval()
    inputs = get_inputs()
    with torch.no_grad():
        topk_weights, topk_ids = model(*inputs)
    print(topk_weights.shape)   # [83, 8]
    print(topk_ids.shape)       # [83, 8]
