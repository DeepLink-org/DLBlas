# Cambricon MLU590-M9D evaluation reference.
import math
import torch
import torch.nn as nn
import torch_mlu

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    TRITON_AVAILABLE = False


@triton.jit
def _mask_unselected_groups_kernel(
    scores_ptr,          # *f32 [T, E]
    tmp_ptr,             # *f32 [T, E]
    stride_s0,           # stride of token dim for scores
    stride_s1,           # stride of expert dim for scores
    stride_o0,           # stride of token dim for output
    stride_o1,           # stride of expert dim for output
    E,                   # total experts per token (unused but kept for signature stability)
    G,                   # num_expert_group
    P,                   # experts per group (E // G)
    TOPK_GROUP: tl.constexpr,     # k for group topk
    BLOCK_G: tl.constexpr,        # tile over groups
    BLOCK_P: tl.constexpr,        # tile over experts-per-group
    CHUNK_ITERS: tl.constexpr,    # how many P-chunks
):
    pid = tl.program_id(0)
    # Base pointers for this token row
    base_s = scores_ptr + pid * stride_s0
    base_o = tmp_ptr + pid * stride_o0

    # group and per-group expert indices
    g_ids = tl.arange(0, BLOCK_G)
    g_valid = g_ids < G
    g_base = g_ids[:, None] * P  # precompute per-group base offset

    # 1) compute per-group maxima across experts in the group
    neg_inf = tl.full((), -float("inf"), tl.float32)
    group_max = tl.full((BLOCK_G,), -float("inf"), tl.float32)

    p_range = tl.arange(0, BLOCK_P)
    for it in tl.static_range(0, CHUNK_ITERS):
        p_ids = it * BLOCK_P + p_range
        p_valid = p_ids < P
        exp_offs = g_base + p_ids[None, :]
        ptrs = base_s + exp_offs * stride_s1
        mask = g_valid[:, None] & p_valid[None, :]
        vals = tl.load(ptrs, mask=mask, other=neg_inf)
        local_max = tl.max(vals, axis=1)
        group_max = tl.maximum(group_max, local_max)

    # 2) select TOPK_GROUP groups by iterative argmax with deterministic tie-break (prefer smaller index)
    #    tie-break by subtracting tiny bias proportional to group index
    eps = 1e-8
    keys = group_max - g_ids.to(tl.float32) * eps

    # Maintain a boolean-like selection mask (int32) to avoid extra casts
    selected = tl.zeros((BLOCK_G,), dtype=tl.int32)
    work = keys
    # Unrolled iterative selection for small TOPK_GROUP
    for _ in tl.static_range(0, TOPK_GROUP):
        idx = tl.argmax(work, axis=0)
        is_idx = (g_ids == idx)
        # accumulate selection and suppress chosen slot
        selected = selected | is_idx.to(tl.int32)
        work = tl.where(is_idx, neg_inf, work)

    sel_mask = selected > 0  # [BLOCK_G]

    # 3) write output: load only selected groups; directly store -inf for others
    for it in tl.static_range(0, CHUNK_ITERS):
        p_ids = it * BLOCK_P + p_range
        p_valid = p_ids < P
        exp_offs = g_base + p_ids[None, :]
        in_ptrs = base_s + exp_offs * stride_s1
        out_ptrs = base_o + exp_offs * stride_o1
        valid_mask = g_valid[:, None] & p_valid[None, :]
        read_mask = valid_mask & sel_mask[:, None]
        sc = tl.load(in_ptrs, mask=read_mask, other=neg_inf)
        tl.store(out_ptrs, sc, mask=valid_mask)


def _next_pow2(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _mask_unselected_groups_triton(scores: torch.Tensor, num_expert_group: int, topk_group: int) -> torch.Tensor:
    T, E = scores.shape
    G = num_expert_group
    if E % G != 0:
        # fallback to torch if not divisible
        group_scores = scores.view(T, G, -1).max(dim=-1).values
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        P = E // G
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(T, G, P)
            .reshape(T, -1)
        )
        return scores.masked_fill(~score_mask.bool(), float("-inf"))

    P = E // G
    tmp = torch.empty_like(scores)
    # choose tile sizes: use power-of-2 for better vectorization, cap to 256
    BLOCK_G = min(256, max(8, _next_pow2(G)))
    # prefer vector width that fits typical MoE partitions
    if P >= 256:
        BLOCK_P = 128
    elif P >= 64:
        BLOCK_P = 64
    elif P >= 32:
        BLOCK_P = 32
    else:
        BLOCK_P = max(8, _next_pow2(P))
    CHUNK_ITERS = (P + BLOCK_P - 1) // BLOCK_P

    grid = (T,)
    _mask_unselected_groups_kernel[grid](
        scores,
        tmp,
        scores.stride(0),
        scores.stride(1),
        tmp.stride(0),
        tmp.stride(1),
        E,
        G,
        P,
        TOPK_GROUP=topk_group,
        BLOCK_G=BLOCK_G,
        BLOCK_P=BLOCK_P,
        CHUNK_ITERS=CHUNK_ITERS,
        num_warps=2,
        num_stages=2,
    )
    return tmp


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
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor

    def forward(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert hidden_states.size(0) == gating_output.size(0)

        if self.scoring_func == "softmax":
            scores = torch.softmax(gating_output, dim=-1)
        elif self.scoring_func == "sigmoid":
            scores = gating_output.sigmoid()
        else:
            raise ValueError(f"Unsupported scoring_func: {self.scoring_func}")

        # Fused fast path using Triton to compute masked scores by selecting groups
        use_triton = (
            TRITON_AVAILABLE
            and scores.is_contiguous()
            and scores.dtype == torch.float32
            and self.topk_group > 0
            and self.topk_group <= self.num_expert_group
        )
        if use_triton:
            try:
                tmp_scores = _mask_unselected_groups_triton(
                    scores, self.num_expert_group, self.topk_group
                )
            except Exception:
                # Fallback to exact PyTorch path in case Triton is unavailable or fails
                T = scores.size(0)
                P = scores.size(-1) // self.num_expert_group
                group_scores = scores.view(
                    T, self.num_expert_group, -1
                ).max(dim=-1).values
                group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1)[1]
                group_mask = torch.zeros_like(group_scores)
                group_mask.scatter_(1, group_idx, 1)
                score_mask = (
                    group_mask.unsqueeze(-1)
                    .expand(T, self.num_expert_group, P)
                    .reshape(T, -1)
                )
                tmp_scores = scores.masked_fill(~score_mask.bool(), float("-inf"))
        else:
            T = scores.size(0)
            P = scores.size(-1) // self.num_expert_group
            group_scores = scores.view(
                T, self.num_expert_group, -1
            ).max(dim=-1).values
            group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1)[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1)
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(T, self.num_expert_group, P)
                .reshape(T, -1)
            )
            tmp_scores = scores.masked_fill(~score_mask.bool(), float("-inf"))

        topk_weights, topk_ids = torch.topk(
            tmp_scores, k=self.topk, dim=-1
        )

        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(
                dim=-1, keepdim=True
            )
        if self.routed_scaling_factor != 1.0:
            topk_weights = topk_weights * self.routed_scaling_factor

        return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


def get_inputs():
    num_tokens, hidden_size, num_experts = 83, 7168, 256
    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=torch.float16, device="mlu"
    )
    gating_output = torch.randn(
        num_tokens, num_experts, dtype=torch.float32, device="mlu"
    )
    return [hidden_states, gating_output]


def get_init_inputs():
    return [8, True, 8, 4]


class ModelNew(Model):
    pass


if __name__ == "__main__":
    model = Model(*get_init_inputs()).mlu().eval()
    with torch.no_grad():
        topk_weights, topk_ids = model(*get_inputs())
    print(topk_weights.shape)
    print(topk_ids.shape)
