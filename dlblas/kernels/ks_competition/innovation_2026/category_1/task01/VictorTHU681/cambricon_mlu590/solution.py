# ============================================================
# Fused MoE grouped top-k gating — ONE Triton kernel (Cambricon NPU)
#
# CORRECTNESS CONTRACT:
# 1. topk_ids (int32) is compared with torch.equal — must match torch.topk
#    element-by-element, descending-value order. Implemented with the
#    iterative-argmax pattern (select max -> record index -> mask with -inf
#    -> repeat), which is order-exact for distinct values (float32 randn
#    inputs => no ties in practice). tie_break_left matches torch's
#    lower-index-first behavior should an exact tie ever occur.
# 2. topk_weights computed in float32 exactly like the reference
#    (softmax/sigmoid -> topk values -> renorm -> scaling).
# 3. hidden_states is only used for the batch-size assertion, not compute.
#
# PERFORMANCE DESIGN:
# * Reference = ~12 separate PyTorch kernel launches; here everything is
#   fused into a single launch: one program per token row.
# * Per program: one contiguous 256-wide load, in-register softmax,
#   [G, E] broadcast reduction for group scores, topk_group + topk
#   iterative argmax selections, one vectorized store. No global memory
#   round-trips between stages.
# ============================================================

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _moe_gate_fused_kernel(
    gating_ptr,              # [T, E] float32
    weights_ptr,             # [T, K] float32 out
    ids_ptr,                 # [T, K] int32  out
    num_experts,             # E
    experts_per_group,       # E // num_expert_group
    scaling_factor,          # routed_scaling_factor
    topk: tl.constexpr,              # K experts kept per token
    topk_group: tl.constexpr,        # groups kept per token
    renormalize: tl.constexpr,
    use_softmax: tl.constexpr,
    BLOCK_E: tl.constexpr,   # >= E, power of 2
    BLOCK_G: tl.constexpr,   # >= num_expert_group, power of 2
    BLOCK_K: tl.constexpr,   # >= K, power of 2
):
    pid = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < num_experts

    # ---------------- load one token's gating row ----------------
    logits = tl.load(
        gating_ptr + pid * num_experts + offs_e,
        mask=mask_e, other=float("-inf"),
    ).to(tl.float32)

    # ---------------- scoring function (fp32, like reference) ----------------
    if use_softmax:
        row_max = tl.max(logits, axis=0)
        ex = tl.exp(logits - row_max)            # padding lanes -> 0
        scores = ex / tl.sum(ex, axis=0)
    else:
        scores = 1.0 / (1.0 + tl.exp(-logits))   # padding lanes -> 0
    # padding lanes can never be selected
    scores = tl.where(mask_e, scores, float("-inf"))

    # -------- per-group best score: group_scores[g] = max_{e in g} scores[e]
    grp_of = offs_e // experts_per_group         # [BLOCK_E]
    offs_g = tl.arange(0, BLOCK_G)
    group_scores = tl.max(
        tl.where(offs_g[:, None] == grp_of[None, :], scores[None, :], float("-inf")),
        axis=1,
    )                                            # [BLOCK_G]

    # -------- keep topk_group groups (iterative argmax == torch.topk order)
    emask = tl.zeros([BLOCK_E], dtype=tl.int32)
    for _ in range(topk_group):
        g = tl.argmax(group_scores, axis=0)
        emask = emask | ((grp_of == g).to(tl.int32))
        group_scores = tl.where(offs_g == g, float("-inf"), group_scores)

    # -------- top-K experts among surviving groups --------
    masked = tl.where(emask > 0, scores, float("-inf"))
    offs_k = tl.arange(0, BLOCK_K)
    acc_w = tl.zeros([BLOCK_K], dtype=tl.float32)
    acc_i = tl.zeros([BLOCK_K], dtype=tl.int32)
    for i in range(topk):
        v = tl.max(masked, axis=0)
        idx = tl.argmax(masked, axis=0)
        acc_w = tl.where(offs_k == i, v, acc_w)
        acc_i = tl.where(offs_k == i, idx.to(tl.int32), acc_i)
        # remove only the selected expert (duplicates stay available,
        # exactly like torch.topk over repeated values)
        masked = tl.where(offs_e == idx, float("-inf"), masked)

    # -------- renormalize + routed scaling (same order as reference) --------
    if renormalize:
        acc_w = acc_w / tl.sum(acc_w, axis=0)
    acc_w = acc_w * scaling_factor

    mask_k = offs_k < topk
    out_off = pid * topk + offs_k
    tl.store(weights_ptr + out_off, acc_w, mask=mask_k)
    tl.store(ids_ptr + out_off, acc_i, mask=mask_k)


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

    def forward(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert hidden_states.size(0) == gating_output.size(0)

        if self.scoring_func == "softmax":
            use_softmax = True
        elif self.scoring_func == "sigmoid":
            use_softmax = False
        else:
            raise ValueError(f"Unsupported scoring_func: {self.scoring_func}")

        num_token, num_experts = gating_output.shape
        gating_output = gating_output.contiguous()

        topk_weights = torch.empty(
            (num_token, self.topk), dtype=torch.float32, device=gating_output.device
        )
        topk_ids = torch.empty(
            (num_token, self.topk), dtype=torch.int32, device=gating_output.device
        )

        if num_token > 0:
            _moe_gate_fused_kernel[(num_token,)](
                gating_output,
                topk_weights,
                topk_ids,
                num_experts,
                num_experts // self.num_expert_group,
                float(self.routed_scaling_factor),
                topk=self.topk,
                topk_group=self.topk_group,
                renormalize=self.renormalize,
                use_softmax=use_softmax,
                BLOCK_E=triton.next_power_of_2(num_experts),
                BLOCK_G=triton.next_power_of_2(self.num_expert_group),
                BLOCK_K=triton.next_power_of_2(self.topk),
            )

        return topk_weights, topk_ids


def get_inputs():
    # hidden_states: [num_tokens, hidden_size], float16 — only used for batch-size check
    # gating_output: [num_tokens, num_experts], float32
    num_tokens, hidden_size, num_experts = 83, 7168, 256
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16)
    gating_output = torch.randn(num_tokens, num_experts, dtype=torch.float32)
    return [hidden_states, gating_output]


def get_init_inputs():
    # topk=8, renormalize=True, num_expert_group=8, topk_group=4
    return [8, True, 8, 4]
