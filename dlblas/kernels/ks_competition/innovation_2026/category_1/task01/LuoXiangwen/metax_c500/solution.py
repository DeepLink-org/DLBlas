import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _grouped_topk_kernel(
    gating_ptr,
    out_w_ptr,
    out_ids_ptr,
    E,
    N_GROUP: tl.constexpr,
    EPG: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr,
    RENORM: tl.constexpr,
    SCALE: tl.constexpr,
):
    tok = tl.program_id(0)
    cols = tl.arange(0, BLOCK_E)
    in_range = cols < E

    x = tl.load(gating_ptr + tok * E + cols, mask=in_range, other=-1.0e20).to(tl.float32)

    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    denom = tl.sum(e, axis=0)
    scores = e / denom

    scores2d = tl.reshape(scores, (N_GROUP, EPG))
    group_scores = tl.max(scores2d, axis=1)

    g_work = group_scores
    g_ids = tl.arange(0, N_GROUP)
    sel = tl.zeros((N_GROUP,), dtype=tl.int1)
    for _ in tl.static_range(TOPK_GROUP):
        g = tl.argmax(g_work, axis=0)
        hit = g_ids == g
        sel = sel | hit
        g_work = tl.where(hit, -1.0e20, g_work)

    keep = tl.reshape(sel, (N_GROUP, 1))
    masked2d = tl.where(keep, scores2d, -1.0e20)
    masked = tl.reshape(masked2d, (BLOCK_E,))
    masked = tl.where(in_range, masked, -1.0e20)

    work = masked
    k_ids = tl.arange(0, TOPK)
    weights = tl.zeros((TOPK,), dtype=tl.float32)
    ids = tl.zeros((TOPK,), dtype=tl.int32)
    for k in tl.static_range(TOPK):
        i = tl.argmax(work, axis=0)
        ihit = cols == i
        val = tl.sum(tl.where(ihit, work, 0.0), axis=0)
        work = tl.where(ihit, -1.0e20, work)
        khit = k_ids == k
        weights = tl.where(khit, val, weights)
        ids = tl.where(khit, i.to(tl.int32), ids)

    if RENORM:
        wsum = tl.sum(weights, axis=0)
        weights = weights / wsum
    if SCALE != 1.0:
        weights = weights * SCALE

    tl.store(out_w_ptr + tok * TOPK + k_ids, weights)
    tl.store(out_ids_ptr + tok * TOPK + k_ids, ids)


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
        self.routed_scaling_factor = routed_scaling_factor

    def forward(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_token, num_experts = gating_output.shape
        epg = num_experts // self.num_expert_group
        block_e = self.num_expert_group * epg

        out_w = torch.empty((num_token, self.topk), dtype=torch.float32, device=gating_output.device)
        out_ids = torch.empty((num_token, self.topk), dtype=torch.int32, device=gating_output.device)

        grid = (num_token,)
        _grouped_topk_kernel[grid](
            gating_output, out_w, out_ids,
            num_experts,
            N_GROUP=self.num_expert_group,
            EPG=epg,
            TOPK_GROUP=self.topk_group,
            TOPK=self.topk,
            BLOCK_E=block_e,
            RENORM=1 if self.renormalize else 0,
            SCALE=float(self.routed_scaling_factor),
            num_warps=1,
        )
        return out_w, out_ids


class ModelNew(Model):
    pass


def get_inputs():
    num_tokens, hidden_size, num_experts = 83, 7168, 256
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16, device=device)
    gating_output = torch.randn(num_tokens, num_experts, dtype=torch.float32, device=device)
    return [hidden_states, gating_output]


def get_init_inputs():
    return [8, True, 8, 4]
