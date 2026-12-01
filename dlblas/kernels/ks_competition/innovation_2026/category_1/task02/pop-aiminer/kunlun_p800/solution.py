# 昆仑芯 Task02 v1_klx1 | 摩尔全融合结构按 klx 约束改造：
# klx 限制：单 kernel 内所有 reduce 归约轴长度必须一致 → 拆两个 kernel
# K1: gate/up（reduce len=H=128 均匀）→ inter；K2: down（reduce len=I=64 均匀）→ out
# 路由 softmax/topk 留 host（83x8 小张量）
import torch, torch.nn as nn
import triton, triton.language as tl


@triton.jit
def _moe_inter(x_ptr, w1_ptr, ids_ptr, inter_ptr, H: tl.constexpr, I: tl.constexpr, TOPK: tl.constexpr):
    tok = tl.program_id(0)
    offs_i = tl.arange(0, I)
    offs_h = tl.arange(0, H)
    x = tl.load(x_ptr + tok * H + offs_h).to(tl.float32)
    for k in tl.static_range(TOPK):
        e = tl.load(ids_ptr + tok * TOPK + k).to(tl.int64)
        wg = tl.load(w1_ptr + e * 2 * I * H + offs_i[:, None] * H + offs_h[None, :]).to(tl.float32)
        gate = tl.sum(wg * x[None, :], axis=1)
        wu = tl.load(w1_ptr + e * 2 * I * H + (I + offs_i[:, None]) * H + offs_h[None, :]).to(tl.float32)
        up = tl.sum(wu * x[None, :], axis=1)
        inter = gate * (1.0 / (1.0 + tl.exp(-gate))) * up
        tl.store(inter_ptr + (tok * TOPK + k) * I + offs_i, inter)


@triton.jit
def _moe_down(w2_ptr, inter_ptr, ids_ptr, w_ptr, out_ptr, H: tl.constexpr, I: tl.constexpr, TOPK: tl.constexpr):
    tok = tl.program_id(0)
    offs_h = tl.arange(0, H)
    offs_i = tl.arange(0, I)
    acc = tl.zeros((H,), tl.float32)
    for k in tl.static_range(TOPK):
        e = tl.load(ids_ptr + tok * TOPK + k).to(tl.int64)
        wgt = tl.load(w_ptr + tok * TOPK + k).to(tl.float32)
        inter = tl.load(inter_ptr + (tok * TOPK + k) * I + offs_i)
        wd = tl.load(w2_ptr + e * H * I + offs_h[:, None] * I + offs_i[None, :]).to(tl.float32)
        acc += tl.sum(wd * inter[None, :], axis=1) * wgt
    tl.store(out_ptr + tok * H + offs_h, acc.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_experts, top_k, hidden_size, intermediate_size, renormalize=True):
        super().__init__()
        self.num_experts = num_experts; self.top_k = top_k
        self.hidden_size = hidden_size; self.intermediate_size = intermediate_size
        self.renormalize = renormalize
        self.w1 = nn.Parameter(torch.empty(num_experts, 2 * intermediate_size, hidden_size, dtype=torch.float16))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size, dtype=torch.float16))
        nn.init.normal_(self.w1, std=0.02); nn.init.normal_(self.w2, std=0.02)

    def forward(self, hidden_states, router_logits):
        NT = hidden_states.shape[0]
        E, K, H, I = self.num_experts, self.top_k, self.hidden_size, self.intermediate_size
        scores = torch.softmax(router_logits.float(), dim=-1)
        topk_w, topk_i = torch.topk(scores, K, dim=-1)
        if self.renormalize:
            topk_w = topk_w / topk_w.sum(-1, keepdim=True)
        inter = torch.empty(NT * K, I, dtype=torch.float32, device=hidden_states.device)
        out = torch.empty(NT, H, dtype=hidden_states.dtype, device=hidden_states.device)
        _moe_inter[(NT,)](hidden_states, self.w1, topk_i, inter, H=H, I=I, TOPK=K, num_warps=4)
        _moe_down[(NT,)](self.w2, inter, topk_i, topk_w, out, H=H, I=I, TOPK=K, num_warps=4)
        return out


def get_inputs():
    return [torch.randn(83, 128, dtype=torch.float16, device="cuda"),
            torch.randn(83, 8, dtype=torch.float32, device="cuda")]


def get_init_inputs():
    return [8, 2, 128, 64]
