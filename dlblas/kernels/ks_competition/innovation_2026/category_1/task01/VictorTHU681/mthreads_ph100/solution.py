# Triton implementation of DeepSeek-style grouped top-k MoE gating.
#
# Design (replaces ~10 sequential PyTorch kernel launches with ONE kernel):
#   * One CTA per token. The whole gating row is loaded as a
#     [BLOCK_G, BLOCK_E] tile (masked, -inf padded) -> single global read.
#   * softmax/sigmoid computed in fp32 inside the kernel.
#   * Group selection + expert top-k done with iterative argmax
#     (max value, lowest index wins ties, then mask with -inf, repeat).
#     This reproduces torch.topk's descending-value order exactly for
#     distinct values, so topk_ids match torch.equal.
#   * Renormalization + routed scaling fused in-kernel; one global store
#     per output tensor. No intermediate global memory traffic.
#
# IMPLEMENTATION CONSTRAINTS honored:
# 1. topk_ids (int32) matches torch.topk element-by-element (descending).
# 2. Iterative-argmax pattern used for exact ordering semantics.
# 3. hidden_states only used for the batch-size assertion.

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _grouped_topk_kernel(
    gating_ptr,                      # [T, E] input logits (any float dtype, cast to fp32)
    out_w_ptr,                       # [T, K] fp32 output weights
    out_id_ptr,                      # [T, K] int32 output expert ids
    n_tokens,
    stride_row,
    scale,
    NUM_GROUPS: tl.constexpr,
    EXPERTS_PER_GROUP: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
    RENORM: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < n_tokens:
        row_ptr = gating_ptr + pid.to(tl.int64) * stride_row

        g_off = tl.arange(0, BLOCK_G)[:, None]      # [BG, 1]
        e_off = tl.arange(0, BLOCK_E)[None, :]      # [1, BE]
        valid = (g_off < NUM_GROUPS) & (e_off < EXPERTS_PER_GROUP)
        offs = g_off * EXPERTS_PER_GROUP + e_off    # expert index in [0, E)

        x = tl.load(row_ptr + offs, mask=valid, other=float("-inf")).to(tl.float32)

        if USE_SIGMOID:
            scores = 1.0 / (1.0 + tl.exp(-x))
            scores = tl.where(valid, scores, float("-inf"))
        else:
            row_max = tl.max(tl.max(x, axis=1), axis=0)
            ex = tl.where(valid, tl.exp(x - row_max), 0.0)
            denom = tl.sum(tl.sum(ex, axis=1), axis=0)
            scores = tl.where(valid, ex / denom, float("-inf"))

        # ---- pick TOPK_GROUP groups by their best expert score -------------
        g_vec = tl.arange(0, BLOCK_G)
        group_scores = tl.max(scores, axis=1)       # [BG], -inf on padded groups
        chosen = g_vec < 0                          # all-false seed
        for _ in tl.static_range(TOPK_GROUP):
            gmax = tl.max(group_scores, axis=0)
            g_sel = tl.min(tl.where(group_scores == gmax, g_vec, BLOCK_G), axis=0)
            chosen = chosen | (g_vec == g_sel)
            group_scores = tl.where(g_vec == g_sel, float("-inf"), group_scores)

        keep = chosen[:, None] & valid
        masked = tl.where(keep, scores, float("-inf"))

        # ---- iterative argmax top-K over surviving experts -----------------
        # tf = tile-flat coordinate; among equal values the smallest tf
        # corresponds to the smallest expert id (deterministic tie-break).
        tf = g_off * BLOCK_E + e_off                # [BG, BE] int32
        SENT = BLOCK_G * BLOCK_E

        k_vec = tl.arange(0, BLOCK_K)
        w_vec = tl.zeros([BLOCK_K], dtype=tl.float32)
        id_vec = tl.zeros([BLOCK_K], dtype=tl.int32)
        for i in tl.static_range(TOPK):
            m = tl.max(tl.max(masked, axis=1), axis=0)
            sel = tl.min(tl.min(tl.where(masked == m, tf, SENT), axis=1), axis=0)
            eid = (sel // BLOCK_E) * EXPERTS_PER_GROUP + (sel % BLOCK_E)
            w_vec = tl.where(k_vec == i, m, w_vec)
            id_vec = tl.where(k_vec == i, eid.to(tl.int32), id_vec)
            masked = tl.where(tf == sel, float("-inf"), masked)

        if RENORM:
            w_vec = w_vec / tl.sum(w_vec, axis=0)
        w_vec = w_vec * scale

        out_off = pid.to(tl.int64) * TOPK + k_vec
        tl.store(out_w_ptr + out_off, w_vec, mask=k_vec < TOPK)
        tl.store(out_id_ptr + out_off, id_vec, mask=k_vec < TOPK)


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
            use_sigmoid = False
        elif self.scoring_func == "sigmoid":
            use_sigmoid = True
        else:
            raise ValueError(f"Unsupported scoring_func: {self.scoring_func}")

        num_token, num_experts = gating_output.shape
        experts_per_group = num_experts // self.num_expert_group

        topk_weights = torch.empty(
            (num_token, self.topk), dtype=torch.float32, device=gating_output.device
        )
        topk_ids = torch.empty(
            (num_token, self.topk), dtype=torch.int32, device=gating_output.device
        )
        if num_token == 0:
            return topk_weights, topk_ids

        if gating_output.stride(1) != 1:
            gating_output = gating_output.contiguous()

        block_g = triton.next_power_of_2(self.num_expert_group)
        block_e = triton.next_power_of_2(experts_per_group)
        tile = block_g * block_e
        if tile <= 1024:
            num_warps = 1
        elif tile <= 8192:
            num_warps = 4
        else:
            num_warps = 8

        _grouped_topk_kernel[(num_token,)](
            gating_output,
            topk_weights,
            topk_ids,
            num_token,
            gating_output.stride(0),
            float(self.routed_scaling_factor),
            NUM_GROUPS=self.num_expert_group,
            EXPERTS_PER_GROUP=experts_per_group,
            TOPK=self.topk,
            TOPK_GROUP=self.topk_group,
            BLOCK_G=block_g,
            BLOCK_E=block_e,
            BLOCK_K=triton.next_power_of_2(self.topk),
            USE_SIGMOID=use_sigmoid,
            RENORM=self.renormalize,
            num_warps=num_warps,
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
