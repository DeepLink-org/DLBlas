import torch
import torch.nn as nn
import torch.nn.functional as F

import triton
import triton.language as tl


@triton.jit
def moe_mlp_fused_kernel(
    x_ptr,          # [N, H] input rows
    ids_ptr,        # [N] int32 expert ids per row
    w1_ptr,         # [E, 2*I, H]
    w2_ptr,         # [E, H, I]
    weights_ptr,    # [N] per-row topk weight
    out_ptr,        # [N, H] output rows
    N, H, I, E,
    BLOCK_H: tl.constexpr,   # tile size along H
    BLOCK_I: tl.constexpr,   # tile size along I
):
    pid = tl.program_id(0)
    if pid >= N:
        return

    # Load expert id and weight for this row
    e = tl.load(ids_ptr + pid).to(tl.int32)
    w = tl.load(weights_ptr + pid).to(tl.float32)

    # Base pointers for this row and this expert
    x_row_ptr = x_ptr + pid * H
    out_row_ptr = out_ptr + pid * H
    w1_e_ptr = w1_ptr + e * (2 * I * H)
    w2_e_ptr = w2_ptr + e * (H * I)

    # Reuse arange vectors
    rH = tl.arange(0, BLOCK_H)
    rI = tl.arange(0, BLOCK_I)

    IH = I * H  # stride between gate and up blocks in w1

    # Process up to four H-tiles per computed act-tile to reduce recomputation
    ht = 0
    while ht < H:
        # Offsets for four H-tiles
        h_off0 = ht + rH
        h_off1 = ht + BLOCK_H + rH
        h_off2 = ht + 2 * BLOCK_H + rH
        h_off3 = ht + 3 * BLOCK_H + rH

        mask_h0 = h_off0 < H
        mask_h1 = h_off1 < H
        mask_h2 = h_off2 < H
        mask_h3 = h_off3 < H

        # Validity flags to skip unnecessary work for tiles beyond H
        valid1 = (ht + BLOCK_H) < H
        valid2 = (ht + 2 * BLOCK_H) < H
        valid3 = (ht + 3 * BLOCK_H) < H

        # Accumulators for up to four H-tiles
        y0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        y1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        y2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        y3 = tl.zeros((BLOCK_H,), dtype=tl.float32)

        # Precompute base pointers for W2 rows of each H-tile
        w2_h_base0 = w2_e_ptr + (h_off0[:, None] * I)
        w2_h_base1 = w2_e_ptr + (h_off1[:, None] * I)
        w2_h_base2 = w2_e_ptr + (h_off2[:, None] * I)
        w2_h_base3 = w2_e_ptr + (h_off3[:, None] * I)

        # Iterate over I dimension in tiles; compute act once and reuse for H-tiles
        j0 = 0
        while j0 < I:
            j_off = j0 + rI
            mask_j = j_off < I

            # Compute gate/up vectors for this I-tile via reductions over H
            g_tile = tl.zeros((BLOCK_I,), dtype=tl.float32)
            u_tile = tl.zeros((BLOCK_I,), dtype=tl.float32)

            # Precompute row bases for W1 gate/up parts for this j-tile
            jg_base = w1_e_ptr + (j_off[:, None] * H)
            ju_base = jg_base + IH

            # Reduction across H in chunks of BLOCK_H
            h1 = 0
            while h1 < H:
                h1_off = h1 + rH
                mask_h1_red = h1_off < H

                # Load a chunk of the input row x
                x_chunk = tl.load(x_row_ptr + h1_off, mask=mask_h1_red, other=0.0).to(tl.float32)

                # Load W1[e][j_off, h1_off] for gate and up parts and accumulate dot products
                pg = jg_base + h1_off[None, :]
                w1g_chunk = tl.load(pg, mask=mask_j[:, None] & mask_h1_red[None, :], other=0.0).to(tl.float32)
                g_tile += tl.sum(w1g_chunk * x_chunk[None, :], axis=1)

                pu = ju_base + h1_off[None, :]
                w1u_chunk = tl.load(pu, mask=mask_j[:, None] & mask_h1_red[None, :], other=0.0).to(tl.float32)
                u_tile += tl.sum(w1u_chunk * x_chunk[None, :], axis=1)

                h1 += BLOCK_H

            # Activation for this I-tile
            gate = g_tile * tl.sigmoid(g_tile)
            act = gate * u_tile  # [BLOCK_I], fp32

            # Accumulate contribution to y0 using W2[e][h_off0, j_off]
            p20 = w2_h_base0 + j_off[None, :]
            w2_tile0 = tl.load(p20, mask=mask_h0[:, None] & mask_j[None, :], other=0.0).to(tl.float32)
            y0 += tl.sum(w2_tile0 * act[None, :], axis=1)

            # Accumulate contribution to optional y1..y3 using W2[e][h_off*, j_off]
            if valid1:
                p21 = w2_h_base1 + j_off[None, :]
                w2_tile1 = tl.load(p21, mask=mask_h1[:, None] & mask_j[None, :], other=0.0).to(tl.float32)
                y1 += tl.sum(w2_tile1 * act[None, :], axis=1)
            if valid2:
                p22 = w2_h_base2 + j_off[None, :]
                w2_tile2 = tl.load(p22, mask=mask_h2[:, None] & mask_j[None, :], other=0.0).to(tl.float32)
                y2 += tl.sum(w2_tile2 * act[None, :], axis=1)
            if valid3:
                p23 = w2_h_base3 + j_off[None, :]
                w2_tile3 = tl.load(p23, mask=mask_h3[:, None] & mask_j[None, :], other=0.0).to(tl.float32)
                y3 += tl.sum(w2_tile3 * act[None, :], axis=1)

            j0 += BLOCK_I

        # Apply row weight and write back
        y0 = y0 * w
        tl.store(out_row_ptr + h_off0, y0.to(tl.float16), mask=mask_h0)

        y1 = y1 * w
        tl.store(out_row_ptr + h_off1, y1.to(tl.float16), mask=mask_h1)

        y2 = y2 * w
        tl.store(out_row_ptr + h_off2, y2.to(tl.float16), mask=mask_h2)

        y3 = y3 * w
        tl.store(out_row_ptr + h_off3, y3.to(tl.float16), mask=mask_h3)

        ht += 4 * BLOCK_H


class Model(nn.Module):
    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.renormalize = renormalize
        self.w1 = nn.Parameter(torch.empty(num_experts, 2 * intermediate_size, hidden_size))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w2, std=0.02)

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        dtype = hidden_states.dtype
        # Routing: softmax + top-k + optional renormalization
        scores = torch.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = torch.topk(scores, self.top_k, dim=-1)
        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
        topk_weights = topk_weights.to(dtype)

        # Flatten dispatch info
        flat_ids = topk_ids.reshape(-1).to(torch.int32)
        flat_w = topk_weights.reshape(-1)

        # Replicate tokens for top-k and prepare weights
        x_rep = (
            hidden_states.unsqueeze(1)
            .expand(-1, self.top_k, -1)
            .reshape(-1, self.hidden_size)
            .contiguous()
        )

        # Ensure weights are in the same dtype as activations
        w1 = self.w1.to(dtype).contiguous()
        w2 = self.w2.to(dtype).contiguous()

        # Allocate output buffer
        expert_out = torch.empty_like(x_rep)

        # Launch fused Triton kernel: one program per row in x_rep
        N = x_rep.shape[0]
        H = self.hidden_size
        I = self.intermediate_size
        E = self.num_experts
        if N > 0:
            # Choose tiling parameters; mask logic handles non-multiples
            BLOCK_H = 128
            BLOCK_I = 64
            grid = (N,)
            moe_mlp_fused_kernel[grid](
                x_rep,
                flat_ids,
                w1,
                w2,
                flat_w,
                expert_out,
                N, H, I, E,
                BLOCK_H=BLOCK_H,
                BLOCK_I=BLOCK_I,
                num_warps=4,
                num_stages=2,
            )

        # Combine top-k contributions per token
        return expert_out.view(num_tokens, self.top_k, self.hidden_size).sum(dim=1)


class ModelNew(Model):
    pass


def get_inputs():
    hidden_states = torch.randn(83, 128, dtype=torch.float16, device='cuda')
    router_logits = torch.randn(83, 8, dtype=torch.float32, device='cuda')
    return [hidden_states, router_logits]


def get_init_inputs():
    return [8, 2, 128, 64]
