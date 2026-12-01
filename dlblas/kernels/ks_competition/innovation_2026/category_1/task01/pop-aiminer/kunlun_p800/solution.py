# 昂仑芯 Task01 v1_klx2 | 拆三段（已验证 PASS 0.36x）：
# K1 softmax+8组max → host topk4 → K2 掩码 topk8+renorm（标量权重，无 8 宽向量）
import torch, torch.nn as nn
import triton, triton.language as tl


@triton.jit
def _softmax_groupmax(go_ptr, gs_ptr, grp_ptr, num_token,
                      NT: tl.constexpr, E: tl.constexpr, NUM_GROUP: tl.constexpr):
    row = tl.program_id(0)
    offs_e = tl.arange(0, E)
    g = tl.load(go_ptr + row * E + offs_e).to(tl.float32)
    m = tl.max(g, axis=0)
    ex = tl.exp(g - m)
    scores = ex / tl.sum(ex, axis=0)
    grp_id = tl.load(grp_ptr + offs_e)
    neg = tl.full((E,), -float('inf'), tl.float32)
    for i in tl.static_range(NUM_GROUP):
        gi = tl.max(tl.where(grp_id == i, scores, neg), axis=0)
        tl.store(gs_ptr + row * NUM_GROUP + i, gi)


@triton.jit
def _masked_topk(go_ptr, gs_ptr, grp_ptr, tw_ptr, ti_ptr, num_token,
                 NT: tl.constexpr, E: tl.constexpr, TOPK_GROUP: tl.constexpr,
                 TOPK: tl.constexpr, RENORM: tl.constexpr):
    row = tl.program_id(0)
    offs_e = tl.arange(0, E)
    g = tl.load(go_ptr + row * E + offs_e).to(tl.float32)
    m = tl.max(g, axis=0)
    ex = tl.exp(g - m)
    scores = ex / tl.sum(ex, axis=0)
    grp_id = tl.load(grp_ptr + offs_e)
    neg = tl.full((E,), -float('inf'), tl.float32)
    keep = tl.zeros((E,), dtype=tl.int32)
    for k in tl.static_range(TOPK_GROUP):
        gid = tl.load(gs_ptr + row * TOPK_GROUP + k)
        keep += (grp_id == gid).to(tl.int32)
    cur = tl.where(keep > 0, scores, neg)
    s = 0.0
    w0 = 0.0; w1 = 0.0; w2 = 0.0; w3 = 0.0; w4 = 0.0; w5 = 0.0; w6 = 0.0; w7 = 0.0
    for r in tl.static_range(TOPK):
        val = tl.max(cur, axis=0)
        idx = tl.min(tl.where(cur == val, offs_e, E), axis=0)
        if r == 0: w0 = val
        if r == 1: w1 = val
        if r == 2: w2 = val
        if r == 3: w3 = val
        if r == 4: w4 = val
        if r == 5: w5 = val
        if r == 6: w6 = val
        if r == 7: w7 = val
        tl.store(ti_ptr + row * TOPK + r, idx.to(tl.int32))
        s += val
        cur = tl.where(offs_e == idx, neg, cur)
    if RENORM:
        inv = 1.0 / s
        w0 = w0 * inv; w1 = w1 * inv; w2 = w2 * inv; w3 = w3 * inv
        w4 = w4 * inv; w5 = w5 * inv; w6 = w6 * inv; w7 = w7 * inv
    tl.store(tw_ptr + row * TOPK + 0, w0)
    tl.store(tw_ptr + row * TOPK + 1, w1)
    tl.store(tw_ptr + row * TOPK + 2, w2)
    tl.store(tw_ptr + row * TOPK + 3, w3)
    tl.store(tw_ptr + row * TOPK + 4, w4)
    tl.store(tw_ptr + row * TOPK + 5, w5)
    tl.store(tw_ptr + row * TOPK + 6, w6)
    tl.store(tw_ptr + row * TOPK + 7, w7)


class ModelNew(nn.Module):
    def __init__(self, topk, renormalize, num_expert_group, topk_group,
                 scoring_func="softmax", routed_scaling_factor=1.0):
        super(ModelNew, self).__init__()
        self.topk = topk; self.renormalize = renormalize
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group; self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor
        E = 256
        self.register_buffer("grp_ids", (torch.arange(E) // (E // num_expert_group)).to(torch.int32))

    def forward(self, hidden_states, gating_output):
        NT = gating_output.size(0); E = gating_output.size(-1)
        NG = self.num_expert_group
        gs = torch.empty(NT, NG, dtype=torch.float32, device=gating_output.device)
        _softmax_groupmax[(NT,)](gating_output, gs, self.grp_ids, NT, NT=NT, E=E, NUM_GROUP=NG)
        sel = torch.topk(gs, self.topk_group, dim=-1)[1]
        tw = torch.empty(NT, self.topk, dtype=torch.float32, device=gating_output.device)
        ti = torch.empty(NT, self.topk, dtype=torch.int32, device=gating_output.device)
        _masked_topk[(NT,)](gating_output, sel, self.grp_ids, tw, ti, NT,
                            NT=NT, E=E, TOPK_GROUP=self.topk_group,
                            TOPK=self.topk, RENORM=1 if self.renormalize else 0)
        if self.routed_scaling_factor != 1.0:
            tw = tw * self.routed_scaling_factor
        return tw, ti


def get_inputs():
    return [torch.randn(83, 7168, dtype=torch.float16, device="cuda"),
            torch.randn(83, 256, dtype=torch.float32, device="cuda")]


def get_init_inputs():
    return [8, True, 8, 4]
