import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _grouped_topk_kernel(
    gating_ptr,
    weights_ptr,
    ids_ptr,
    E,
    G: tl.constexpr,
    EPG: tl.constexpr,
    K: tl.constexpr,
    TG: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, E)
    x = tl.load(gating_ptr + row * E + offs).to(tl.float32)

    x2d = tl.reshape(x, (G, EPG))
    gm = tl.max(x2d, axis=1)

    gidx = tl.zeros([TG], dtype=tl.int32)
    gs = gm
    g_offs = tl.arange(0, G)
    NEG = -1.0e9
    for i in range(TG):
        gv, gi = tl.max(gs, axis=0, return_indices=True)
        mi = tl.arange(0, TG) == i
        gidx = tl.where(mi, gi, gidx)
        gs = tl.where(g_offs == gi, NEG, gs)

    chosen = tl.zeros([G], dtype=tl.int1)
    for i in range(TG):
        gi = tl.sum(tl.where(tl.arange(0, TG) == i, gidx, 0))
        chosen = chosen | (g_offs == gi)

    mask2d = tl.broadcast_to(chosen[:, None], (G, EPG))
    mask1d = tl.reshape(mask2d, (E,))
    xm = tl.where(mask1d, x, NEG)

    topk_ids = tl.zeros([K], dtype=tl.int32)
    xsel = tl.zeros([K], dtype=tl.float32)
    cur = xm
    for i in range(K):
        val, idx = tl.max(cur, axis=0, return_indices=True)
        mi = tl.arange(0, K) == i
        topk_ids = tl.where(mi, idx, topk_ids)
        xsel = tl.where(mi, val, xsel)
        cur = tl.where(offs == idx, NEG, cur)

    if USE_SIGMOID:
        w = tl.sigmoid(xsel)
        if RENORMALIZE:
            w = w / tl.sum(w, axis=0)
    else:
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
        gating = gating_output.contiguous()
        T, E = gating.shape
        G = self.num_expert_group
        EPG = E // G

        weights = torch.empty((T, self.topk), dtype=torch.float32, device=gating.device)
        ids = torch.empty((T, self.topk), dtype=torch.int32, device=gating.device)

        _grouped_topk_kernel[(T,)](
            gating, weights, ids,
            E,
            G=G, EPG=EPG, K=self.topk, TG=self.topk_group,
            RENORMALIZE=1 if self.renormalize else 0,
            USE_SIGMOID=1 if self.scoring_func == "sigmoid" else 0,
            SCALE=float(self.routed_scaling_factor),
            num_warps=4,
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
    init_inputs = get_init_inputs()
    model = ModelNew(*init_inputs).cuda().eval()
    inputs = get_inputs()
    with torch.no_grad():
        topk_weights, topk_ids = model(*inputs)
    print(topk_weights.shape)
    print(topk_ids.shape)
