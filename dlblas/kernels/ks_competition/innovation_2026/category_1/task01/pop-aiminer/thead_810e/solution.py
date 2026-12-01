# 海光 Task01-GroupedTopk cuda0 | 移植摩尔 v1_iter_musa0（musa→cuda）。
# 摩尔起手版 musa0 | 源: 02-沐曦-C500/Task01-GroupedTopk/v1_iter_final.py | 处理: device remap
# 待 GPU 模式实测后迭代（attention 路径 / reduce-pass bug / num_warps / BLOCK）
import torch, torch.nn as nn
import triton, triton.language as tl
from typing import Tuple

# iter4: 四合一 — softmax + groupmax + topk4 + groupmask + topk8 + normalize 全在 kernel。
# 输出 topk_weights(NT,8) + topk_ids(NT,8)。

@triton.jit
def _fused_all(go_ptr, tw_ptr, ti_ptr, num_token, E: tl.constexpr, NUM_GROUP: tl.constexpr, EPG: tl.constexpr, TOPK_GROUP: tl.constexpr, TOPK: tl.constexpr, RENORM: tl.constexpr):
    row = tl.program_id(0)
    if row >= num_token: return
    offs_e = tl.arange(0, E)
    g = tl.load(go_ptr + row * E + offs_e).to(tl.float32)
    m = tl.max(g, axis=0); ex = tl.exp(g - m); scores = ex / tl.sum(ex, axis=0)
    grp_id = offs_e // EPG
    neg = tl.full((E,), -float('inf'), dtype=tl.float32)
    offs_g = tl.arange(0, NUM_GROUP)
    gs = tl.full((NUM_GROUP,), -float('inf'), dtype=tl.float32)
    for i in tl.static_range(NUM_GROUP):
        gs = tl.where(offs_g == i, tl.max(tl.where(grp_id == i, scores, neg), axis=0), gs)
    NEG = -float('inf')
    gsw = gs
    sel = tl.zeros((NUM_GROUP,), dtype=tl.int32)
    for r in tl.static_range(TOPK_GROUP):
        idx = tl.argmax(gsw, axis=0)
        sel = tl.where(offs_g == idx, 1, sel)
        gsw = tl.where(offs_g == idx, NEG, gsw)
    grp_e = offs_e // EPG
    keep_e = tl.sum(tl.where(offs_g[:, None] == grp_e[None, :], sel[:, None], 0).to(tl.int32), axis=0)
    masked = tl.where(keep_e == 1, scores, -float('inf'))
    mw = tl.full((TOPK,), -float('inf'), dtype=tl.float32)
    cur = masked
    for r in tl.static_range(TOPK):
        idx8 = tl.argmax(cur, axis=0)
        val8 = tl.max(cur, axis=0)
        tl.store(tw_ptr + row * TOPK + r, val8)
        tl.store(ti_ptr + row * TOPK + r, idx8.to(tl.int32))
        cur = tl.where(offs_e == idx8, -float('inf'), cur)
    if RENORM:
        offs_k = tl.arange(0, TOPK)
        w = tl.load(tw_ptr + row * TOPK + offs_k)
        s = tl.sum(w, axis=0)
        w = w / s
        tl.store(tw_ptr + row * TOPK + offs_k, w)

class ModelNew(nn.Module):
    def __init__(self, topk, renormalize, num_expert_group, topk_group, scoring_func="softmax", routed_scaling_factor=1.0):
        super().__init__()
        self.topk=topk; self.renormalize=renormalize; self.num_expert_group=num_expert_group
        self.topk_group=topk_group; self.scoring_func=scoring_func; self.routed_scaling_factor=routed_scaling_factor; self._ws=None
    def forward(self, hidden_states, gating_output):
        num_token = gating_output.size(0); E = gating_output.size(-1)
        if self._ws is None or self._ws[0].shape[0] != num_token:
            self._ws = (torch.empty(num_token, self.topk, dtype=torch.float32, device=gating_output.device), torch.empty(num_token, self.topk, dtype=torch.int32, device=gating_output.device))
        tw, ti = self._ws
        _fused_all[(num_token,)](gating_output, tw, ti, num_token, E=E, NUM_GROUP=self.num_expert_group, EPG=E//self.num_expert_group, TOPK_GROUP=self.topk_group, TOPK=self.topk, RENORM=1 if self.renormalize else 0)
        if self.routed_scaling_factor != 1.0: tw = tw*self.routed_scaling_factor
        return tw, ti
def get_inputs():
    return [torch.randn(83,7168,dtype=torch.float16,device="cuda"), torch.randn(83,256,dtype=torch.float32,device="cuda")]
def get_init_inputs(): return [8, True, 8, 4]
