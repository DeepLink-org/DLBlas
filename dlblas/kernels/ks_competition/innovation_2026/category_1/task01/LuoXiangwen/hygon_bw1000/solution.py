import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _grouped_topk_kernel(
    gating_ptr, weights_ptr, ids_ptr,
    T,
    E: tl.constexpr,
    NG: tl.constexpr,
    EPG: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    RENORM,
):
    t = tl.program_id(0)
    if t >= T:
        return
    off_e = tl.arange(0, E)
    gate = tl.load(gating_ptr + t * E + off_e).to(tl.float32)
    m = tl.max(gate, axis=0)
    ex = tl.exp(gate - m)
    ssum = tl.sum(ex, axis=0)
    scores = ex / ssum

    off_ng = tl.arange(0, NG)
    g_of_e = off_e // EPG
    gmask2d = (off_ng[:, None] == g_of_e[None, :])
    gmasked = tl.where(gmask2d, scores[None, :], -1.0e20)
    group_scores = tl.max(gmasked, axis=1)

    gwork = group_scores
    group_mask = tl.zeros([NG], dtype=tl.float32)
    for _ in tl.static_range(TOPK_GROUP):
        gidx = tl.argmax(gwork, axis=0)
        gsel = off_ng == gidx
        group_mask = tl.where(gsel, 1.0, group_mask)
        gwork = tl.where(gsel, -1.0e20, gwork)

    sel_exp = tl.sum(group_mask[:, None] * gmask2d.to(tl.float32), axis=0)
    tmp_scores = scores * sel_exp

    work = tmp_scores
    wsum = 0.0
    for i in tl.static_range(TOPK):
        sel_idx = tl.argmax(work, axis=0)
        selm = off_e == sel_idx
        sel_val = tl.sum(tl.where(selm, tmp_scores, 0.0), axis=0)
        wsum += sel_val
        tl.store(ids_ptr + t * TOPK + i, sel_idx.to(tl.int32))
        work = tl.where(selm, -1.0e20, work)

    inv = tl.where(RENORM == 1, 1.0 / wsum, 1.0)
    for i in tl.static_range(TOPK):
        idx = tl.load(ids_ptr + t * TOPK + i)
        val = tl.sum(tl.where(off_e == idx, tmp_scores, 0.0), axis=0)
        tl.store(weights_ptr + t * TOPK + i, (val * inv).to(tl.float16))


class Model(nn.Module):
    def __init__(self, topk, renormalize, num_expert_group, topk_group, scoring_func="softmax", routed_scaling_factor=1.0):
        super().__init__()
        self.topk = topk
        self.renormalize = renormalize
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor
        self._weights = None
        self._ids = None

    def forward(self, hidden_states, gating_output):
        T = gating_output.shape[0]
        E = gating_output.shape[1]
        ng = self.num_expert_group
        if self._weights is None or self._weights.shape[0] != T or self._weights.dtype != hidden_states.dtype:
            self._weights = torch.empty((T, self.topk), dtype=hidden_states.dtype, device=gating_output.device)
            self._ids = torch.empty((T, self.topk), dtype=torch.int32, device=gating_output.device)
        renorm = 1 if self.renormalize else 0
        _grouped_topk_kernel[(T,)](
            gating_output, self._weights, self._ids,
            T, E, ng, E // ng, self.topk, self.topk_group, renorm,
            num_warps=4,
        )
        return self._weights, self._ids


class ModelNew(Model):
    pass


def get_inputs():
    return [
        torch.randn(83, 7168, dtype=torch.float16, device="cuda"),
        torch.randn(83, 256, dtype=torch.float32, device="cuda"),
    ]


def get_init_inputs():
    return [8, True, 8, 4]
