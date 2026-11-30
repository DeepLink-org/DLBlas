import torch, torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def moe_routing_kernel(
    gating_ptr, out_w_ptr, out_i_ptr,
    stride_g, stride_w, stride_i,
    N_COLS: tl.constexpr, NUM_GROUP: tl.constexpr,
    TOPK: tl.constexpr, TOPK_GROUP: tl.constexpr,
    renorm, scaling,
    scoring_type: tl.constexpr
):
    pid = tl.program_id(0)
    row_g_ptr = gating_ptr + pid * stride_g
    row_w_ptr = out_w_ptr + pid * stride_w
    row_i_ptr = out_i_ptr + pid * stride_i

    offs_n = tl.arange(0, N_COLS)
    x = tl.load(row_g_ptr + offs_n, mask=offs_n < N_COLS, other=0.0).to(tl.float32)

    neg_inf = -float('inf')

    # Compute per-group maxima directly from logits (valid for both softmax & sigmoid)
    E = N_COLS // NUM_GROUP
    gids = (offs_n // E).to(tl.int32)
    pos_g = tl.arange(0, NUM_GROUP)
    group_max = tl.full((NUM_GROUP,), neg_inf, dtype=tl.float32)
    for g in tl.static_range(NUM_GROUP):
        gmax = tl.max(tl.where(gids == g, x, neg_inf), axis=0)
        group_max = tl.where(pos_g == g, gmax, group_max)

    # Select top-k groups using boolean mask
    keep = offs_n < 0  # all False boolean tensor
    gm = group_max
    for _ in tl.static_range(TOPK_GROUP):
        g_idx = tl.argmax(gm, axis=0)
        keep = keep | (gids == g_idx)
        gm = tl.where(pos_g == g_idx, neg_inf, gm)

    # Masked logits restricted to selected groups
    cur = tl.where(keep, x, neg_inf)

    # Top-k selection over masked logits
    sel_vals = tl.zeros((TOPK,), dtype=tl.float32)  # selected logits
    topi = tl.zeros((TOPK,), dtype=tl.int32)
    ar_k = tl.arange(0, TOPK)
    for k in tl.static_range(TOPK):
        idx = tl.argmax(cur, axis=0)
        val = tl.max(cur, axis=0)
        sel_vals = tl.where(ar_k == k, val, sel_vals)
        topi = tl.where(ar_k == k, idx.to(tl.int32), topi)
        # remove selected index for next iteration
        cur = tl.where(offs_n == idx, neg_inf, cur)

    # Convert selected logits to final weights according to scoring function
    topw = tl.zeros((TOPK,), dtype=tl.float32)
    if scoring_type == 1:
        # Sigmoid path
        topw = 1.0 / (1.0 + tl.exp(-sel_vals))
        if renorm != 0:
            s = tl.sum(topw, axis=0)
            topw = topw / tl.maximum(s, 1e-12)
    else:
        # Softmax path
        if renorm != 0:
            # Renormalize over selected experts only
            c = tl.max(sel_vals, axis=0)
            topw = tl.exp(sel_vals - c)
            s = tl.sum(topw, axis=0)
            topw = topw / tl.maximum(s, 1e-12)
        else:
            # True softmax values for selected indices: exp(sel - m) / sum(exp(x - m))
            m = tl.max(x, axis=0)
            denom = tl.sum(tl.exp(x - m), axis=0)
            topw = tl.exp(sel_vals - m) / tl.maximum(denom, 1e-20)

    # Apply scaling
    topw = topw * scaling

    # Store outputs
    offs_k = tl.arange(0, TOPK)
    tl.store(row_w_ptr + offs_k, topw)
    tl.store(row_i_ptr + offs_k, topi)

class ModelNew(nn.Module):
    def __init__(self, topk, renormalize, num_expert_group, topk_group, scoring_func="softmax", routed_scaling_factor=1.0):
        super().__init__()
        self.topk=topk; self.renormalize=renormalize; self.num_expert_group=num_expert_group
        self.topk_group=topk_group; self.scoring_func=scoring_func; self.routed_scaling_factor=routed_scaling_factor
    def forward(self, hidden_states, gating_output):
        # gating_output: [num_token, num_experts]
        num_token, num_experts = gating_output.shape
        assert num_experts % self.num_expert_group == 0, "experts_per_group must be an integer"
        topk_weights = torch.empty((num_token, self.topk), dtype=torch.float32, device=gating_output.device)
        topk_ids = torch.empty((num_token, self.topk), dtype=torch.int32, device=gating_output.device)

        scoring_type = 0 if self.scoring_func == "softmax" else 1
        grid = (num_token,)
        moe_routing_kernel[grid](
            gating_output, topk_weights, topk_ids,
            gating_output.stride(0), topk_weights.stride(0), topk_ids.stride(0),
            N_COLS=num_experts, NUM_GROUP=self.num_expert_group,
            TOPK=self.topk, TOPK_GROUP=self.topk_group,
            renorm=int(self.renormalize), scaling=float(self.routed_scaling_factor),
            scoring_type=scoring_type,
            num_warps=4, num_stages=1
        )
        return topk_weights.to(torch.float32), topk_ids.to(torch.int32)

def get_inputs():
    return [torch.randn(83,7168,dtype=torch.float16,device="cuda"), torch.randn(83,256,dtype=torch.float32,device="cuda")]
def get_init_inputs(): return [8, True, 8, 4]