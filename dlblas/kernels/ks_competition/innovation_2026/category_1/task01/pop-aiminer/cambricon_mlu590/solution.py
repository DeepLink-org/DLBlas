import torch
import torch.nn as nn

import triton
import triton.language as tl


@triton.jit
def _group_select_and_expert_topk_kernel(
    x_ptr,      # [T, E] float32 logits
    w_ptr,      # [T, K] float32 top-k weights output
    i_ptr,      # [T, K] int32 top-k indices output
    E: tl.constexpr,
    G: tl.constexpr,
    EG: tl.constexpr,
    K_GROUP: tl.constexpr,   # topk_group
    K: tl.constexpr,         # topk experts
    SCORING: tl.constexpr,   # 0: softmax, 1: sigmoid
):
    pid = tl.program_id(axis=0)
    row_x = x_ptr + pid * E
    row_w = w_ptr + pid * K
    row_i = i_ptr + pid * K

    g_offs = tl.arange(0, G)
    eg_offs = tl.arange(0, EG)
    idxs = g_offs[:, None] * EG + eg_offs[None, :]
    mask2d = idxs < E
    neg_inf = -float("inf")

    # Load logits into registers once
    x2d = tl.load(row_x + idxs, mask=mask2d, other=neg_inf)  # [G, EG]

    # Per-group maxima on logits
    gmax = tl.max(x2d, axis=1)  # [G]

    # Build keep mask for top-K_GROUP groups (by logits' maxima; monotonic for both scoring funcs)
    keep = g_offs == -1  # all False
    tmp = gmax
    for _ in tl.static_range(0, K_GROUP):
        gid = tl.argmax(tmp, axis=0)
        keep = keep | (g_offs == gid)
        tmp = tl.where(g_offs == gid, neg_inf, tmp)
    flags2d = keep[:, None]  # [G, 1]

    # Mask out unselected groups for expert top-k search
    x_sel = tl.where(flags2d & mask2d, x2d, neg_inf)  # [G, EG]

    # For softmax: compute stable normalization once over the entire row
    if SCORING == 0:
        row_max = tl.max(gmax, axis=0)
        # Sum exp over entire row without materializing full exp matrix
        s_row = tl.sum(tl.exp(x2d - row_max), axis=1)  # [G]
        denom = tl.sum(s_row, axis=0)                  # scalar

    # Iteratively pick top-K experts across selected groups
    for t in tl.static_range(0, K):
        per_g_max = tl.max(x_sel, axis=1)              # [G]
        best_g = tl.argmax(per_g_max, axis=0)          # scalar int32
        sel_g = g_offs == best_g

        per_g_arg = tl.argmax(x_sel, axis=1)           # [G] int32
        best_eg = tl.sum(tl.where(sel_g, per_g_arg, 0), axis=0)  # scalar int32

        best_val = tl.sum(tl.where(sel_g, per_g_max, 0.0), axis=0)
        best_flat = (best_g * EG + best_eg).to(tl.int32)

        # Compute and store weight and index
        if SCORING == 0:
            w_val = tl.exp(best_val - row_max) / denom
        else:
            w_val = 1.0 / (1.0 + tl.exp(-best_val))
        tl.store(row_w + t, w_val)
        tl.store(row_i + t, best_flat)

        # Mask out the picked element and refresh candidates only where needed
        win_mask = (g_offs[:, None] == best_g) & (eg_offs[None, :] == best_eg)
        x_sel = tl.where(win_mask, neg_inf, x_sel)


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (int(n - 1).bit_length())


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

        # Decide path: Triton for accelerator devices, PyTorch fallback otherwise
        dev_type = gating_output.device.type if hasattr(gating_output, "device") else "cpu"
        use_triton = dev_type != "cpu"

        if not use_triton:
            # Fallback to reference PyTorch path
            if self.scoring_func == "softmax":
                scores = torch.softmax(gating_output, dim=-1)
            elif self.scoring_func == "sigmoid":
                scores = gating_output.sigmoid()
            else:
                raise ValueError(f"Unsupported scoring_func: {self.scoring_func}")

            num_token = scores.size(0)
            experts_per_group = scores.size(-1) // self.num_expert_group

            # Select top-k groups by their best expert score
            group_scores = (
                scores.view(num_token, self.num_expert_group, -1).max(dim=-1).values
            )  # [T, n_group]
            group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1)[1]  # [T, topk_group]

            # Build a mask that zeroes out experts from unchosen groups
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1)  # [T, n_group]
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(num_token, self.num_expert_group, experts_per_group)
                .reshape(num_token, -1)
            )  # [T, E]

            tmp_scores = scores.masked_fill(~score_mask.bool(), float("-inf"))
            topk_weights, topk_ids = torch.topk(tmp_scores, k=self.topk, dim=-1)

            if self.renormalize:
                topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

            if self.routed_scaling_factor != 1.0:
                topk_weights = topk_weights * self.routed_scaling_factor

            return topk_weights.to(torch.float32), topk_ids.to(torch.int32)

        # Triton-accelerated path
        T = gating_output.size(0)
        E = gating_output.size(1)
        G = int(self.num_expert_group)
        assert E % G == 0, "num_experts must be divisible by num_expert_group"
        EG = E // G

        x = gating_output.contiguous()

        SCORING = 0 if self.scoring_func == "softmax" else (1 if self.scoring_func == "sigmoid" else None)
        if SCORING is None:
            raise ValueError(f"Unsupported scoring_func: {self.scoring_func}")

        # Direct fused kernel: select top-k groups and then top-k experts; avoid extra global loads
        topk_weights = torch.empty((T, self.topk), dtype=torch.float32, device=x.device)
        topk_ids = torch.empty((T, self.topk), dtype=torch.int32, device=x.device)

        grid = (T,)
        # Tuning: fewer pipeline stages often help on MLU; moderate warps for occupancy
        nw = 2 if E <= 1024 else 4
        _group_select_and_expert_topk_kernel[grid](
            x, topk_weights, topk_ids,
            E, G, EG, self.topk_group, self.topk, SCORING,
            num_warps=nw, num_stages=2
        )

        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        if self.routed_scaling_factor != 1.0:
            topk_weights = topk_weights * self.routed_scaling_factor

        return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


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


if __name__ == "__main__":
    init_inputs = get_init_inputs()
    model = ModelNew(*init_inputs).eval()
    inputs = get_inputs()
    with torch.no_grad():
        topk_weights, topk_ids = model(*inputs)
    print(topk_weights.shape)   # [83, 8]
    print(topk_ids.shape)       # [83, 8]