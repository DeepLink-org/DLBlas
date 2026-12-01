import torch, torch.nn as nn, torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def moe_fused_kernel(
    x_ptr,                      # [T, H]
    w1_ptr,                     # [E, 2I, H]
    w2_ptr,                     # [E, H, I]
    ids_ptr,                    # [R] int32
    weights_ptr,                # [R] same dtype as x
    out_ptr,                    # [R, H]
    stride_x_m, stride_x_k,     # strides for x
    stride_w1_e, stride_w1_m, stride_w1_k,  # strides for w1
    stride_w2_e, stride_w2_h, stride_w2_j,  # strides for w2
    stride_out_m, stride_out_k,             # strides for out
    T, K, H, I, E,              # problem sizes
    BLOCK_H: tl.constexpr,      # tile in H (output hidden dim)
    BLOCK_J: tl.constexpr,      # tile in I (intermediate dim)
    BLOCK_K: tl.constexpr,      # tile in K (input hidden dim)
):
    # Codegen hints for better vectorization
    tl.static_assert(BLOCK_H % 8 == 0)
    tl.static_assert(BLOCK_J % 8 == 0)
    tl.static_assert(BLOCK_K % 8 == 0)

    # Program IDs
    pid_col = tl.program_id(0)  # tile along H
    pid_row = tl.program_id(1)  # row index r in [0, R)
    r = pid_row
    R = T * K
    row_mask = r < R

    # Column offsets for this program
    co = pid_col * BLOCK_H + tl.arange(0, BLOCK_H)
    tl.multiple_of(co, BLOCK_H)
    tl.max_contiguous(co, BLOCK_H)
    col_mask = co < H

    # Load expert id and weight for this (token, topk) pair
    e = tl.load(ids_ptr + r, mask=row_mask, other=0).to(tl.int32)
    wgt = tl.load(weights_ptr + r, mask=row_mask, other=0.0).to(tl.float32)

    # Map r -> token index t = r // K
    t = r // K

    # Base pointers for this token and expert
    x_row_ptr = x_ptr + t * stride_x_m
    w1_e_base = w1_ptr + e * stride_w1_e
    w2_e_base = w2_ptr + e * stride_w2_e
    base_w2_co = w2_e_base + co[:, None] * stride_w2_h  # reuse across J tiles

    # Accumulator for y tile [BLOCK_H], fp32 for numerical stability
    y_tile = tl.zeros((BLOCK_H,), dtype=tl.float32)

    # Loop over intermediate dimension in tiles of BLOCK_J to form p = silu(gate) * up
    j0 = 0
    while j0 < I:
        j_offsets = j0 + tl.arange(0, BLOCK_J)
        tl.multiple_of(j_offsets, BLOCK_J)
        tl.max_contiguous(j_offsets, BLOCK_J)
        j_mask = j_offsets < I

        # Accumulate gate and up projections for this j-tile
        gate_tile = tl.zeros((BLOCK_J,), dtype=tl.float32)
        up_tile = tl.zeros((BLOCK_J,), dtype=tl.float32)

        # Precompute row bases for W1 gate/up for current j tile
        gate_row_base = w1_e_base + j_offsets[:, None] * stride_w1_m
        up_row_base   = gate_row_base + I * stride_w1_m

        # Loop over input hidden dimension in tiles of BLOCK_K
        k0 = 0
        while k0 < H:
            k_offsets = k0 + tl.arange(0, BLOCK_K)
            tl.multiple_of(k_offsets, BLOCK_K)
            tl.max_contiguous(k_offsets, BLOCK_K)
            k_mask = k_offsets < H

            # Load a tile of x once and reuse for both gate/up projections
            x_vals = tl.load(
                x_row_ptr + k_offsets * stride_x_k,
                mask=(row_mask & k_mask),
                other=0.0,
                eviction_policy='evict_last'
            ).to(tl.float32)

            # Load W1 gate/up tiles for expert e, using precomputed base
            col_offs = k_offsets[None, :] * stride_w1_k
            gate_ptrs = gate_row_base + col_offs
            up_ptrs   = up_row_base   + col_offs

            jk_mask = (j_mask[:, None] & k_mask[None, :])
            w1g = tl.load(gate_ptrs, mask=jk_mask, other=0.0, eviction_policy='evict_first').to(tl.float32)
            w1u = tl.load(up_ptrs,   mask=jk_mask, other=0.0, eviction_policy='evict_first').to(tl.float32)

            # Dot product along K: sum_k (w1 * x)
            gate_tile += tl.sum(w1g * x_vals[None, :], axis=1)
            up_tile   += tl.sum(w1u * x_vals[None, :], axis=1)

            k0 += BLOCK_K

        # p_tile = silu(gate_tile) * up_tile; silu(x) = x * sigmoid(x)
        p_tile = (gate_tile * tl.sigmoid(gate_tile)) * up_tile  # [BLOCK_J] in fp32

        # Accumulate output y_tile using W2 for expert e
        w2_ptrs = base_w2_co + j_offsets[None, :] * stride_w2_j
        w2_vals = tl.load(
            w2_ptrs,
            mask=(col_mask[:, None] & j_mask[None, :]),
            other=0.0,
            eviction_policy='evict_last'
        ).to(tl.float32)
        y_tile += tl.sum(w2_vals * p_tile[None, :], axis=1)

        j0 += BLOCK_J

    # Apply router weight
    y_tile = y_tile * wgt

    # Store result
    out_row_ptr = out_ptr + r * stride_out_m + co * stride_out_k
    tl.store(out_row_ptr, y_tile, mask=(row_mask & col_mask))


class ModelNew(nn.Module):
    def __init__(self, num_experts, top_k, hidden_size, intermediate_size, renormalize=True):
        super().__init__()
        self.num_experts=num_experts; self.top_k=top_k; self.hidden_size=hidden_size
        self.intermediate_size=intermediate_size; self.renormalize=renormalize
        self.w1 = nn.Parameter(torch.empty(num_experts, 2*intermediate_size, hidden_size))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        nn.init.normal_(self.w1, std=0.02); nn.init.normal_(self.w2, std=0.02)
    def forward(self, hidden_states, router_logits):
        num_tokens = hidden_states.shape[0]; dtype = hidden_states.dtype
        # Router: softmax in fp32 for stability
        scores = torch.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = torch.topk(scores, self.top_k, dim=-1)
        if self.renormalize: topk_weights = topk_weights/topk_weights.sum(-1, keepdim=True)
        topk_weights = topk_weights.to(dtype)

        # Flatten assignments and weights
        flat_ids = topk_ids.reshape(-1).to(torch.int32)
        flat_w = topk_weights.reshape(-1)

        # Cast expert weights to input dtype to match original
        w1 = self.w1.to(dtype).contiguous()
        w2 = self.w2.to(dtype).contiguous()

        T = num_tokens
        K = self.top_k
        H = self.hidden_size
        I = self.intermediate_size
        E = self.num_experts
        R = T * K

        # Output buffer [R, H]
        out_flat = torch.empty((R, H), dtype=dtype, device=hidden_states.device)

        # Strides (in elements)
        stride_x_m, stride_x_k = hidden_states.stride()
        stride_w1_e, stride_w1_m, stride_w1_k = w1.stride()
        stride_w2_e, stride_w2_h, stride_w2_j = w2.stride()
        stride_out_m, stride_out_k = out_flat.stride()

        # Heuristic tile sizes; safe with masks for general sizes
        BLOCK_H = 128 if H >= 128 else 64
        BLOCK_J = 64 if I >= 64 else 32
        BLOCK_K = 128 if H >= 128 else 64
        num_warps = 8 if BLOCK_H >= 128 else 4

        grid = (triton.cdiv(H, BLOCK_H), R)
        moe_fused_kernel[grid](
            hidden_states, w1, w2, flat_ids, flat_w, out_flat,
            stride_x_m, stride_x_k,
            stride_w1_e, stride_w1_m, stride_w1_k,
            stride_w2_e, stride_w2_h, stride_w2_j,
            stride_out_m, stride_out_k,
            T, K, H, I, E,
            BLOCK_H=BLOCK_H, BLOCK_J=BLOCK_J, BLOCK_K=BLOCK_K,
            num_warps=num_warps, num_stages=3
        )

        # Sum over experts per token
        return out_flat.view(T, K, H).sum(dim=1)
def get_inputs():
    return [torch.randn(83,128,dtype=torch.float16,device="cuda"), torch.randn(83,8,dtype=torch.float32,device="cuda")]
def get_init_inputs(): return [8, 2, 128, 64]