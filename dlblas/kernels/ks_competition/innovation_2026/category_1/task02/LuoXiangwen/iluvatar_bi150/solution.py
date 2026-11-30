import torch
import torch.nn as nn
import torch.nn.functional as F

import triton
import triton.language as tl


@triton.jit
def _moe_fused_kernel(
    hidden_ptr,                      # *dtype [T, H]
    topk_ids_ptr,                    # *int64 [T, K]
    topk_w_ptr,                      # *dtype [T, K]
    w1_ptr,                          # *dtype [E, 2I, H]
    w2_ptr,                          # *dtype [E, H, I]
    out_ptr,                         # *fp32  [T, H]
    T,                               # int
    # compile-time constants
    K: tl.constexpr,                 # top_k
    H: tl.constexpr,                 # hidden_size
    I: tl.constexpr,                 # intermediate_size
    # strides (in elements)
    stride_hidden_0, stride_hidden_1,
    stride_ids_0, stride_ids_1,
    stride_wgt_0, stride_wgt_1,
    stride_w1_0, stride_w1_1, stride_w1_2,
    stride_w2_0, stride_w2_1, stride_w2_2,
    stride_out_0, stride_out_1,
    # tiling
    BLOCK_H: tl.constexpr,
    TILE_J: tl.constexpr,
    TILE_K: tl.constexpr,
):
    pid_m = tl.program_id(0)  # over rows r in [0, T*K)
    pid_n = tl.program_id(1)  # over output hidden columns blocks
    total_rows = T * K
    if pid_m >= total_rows:
        return

    # Map row id to (token, k-slot)
    t = pid_m // K
    kidx = pid_m % K

    # Load expert id and weight for this (t, kidx)
    eid = tl.load(topk_ids_ptr + t * stride_ids_0 + kidx * stride_ids_1)
    eid = eid.to(tl.int32)
    wgt = tl.load(topk_w_ptr + t * stride_wgt_0 + kidx * stride_wgt_1).to(tl.float32)

    # Base pointers for this token/expert
    base_x_row = hidden_ptr + t * stride_hidden_0
    base_w1_e = w1_ptr + eid * stride_w1_0
    base_w2_e = w2_ptr + eid * stride_w2_0

    # Output columns tile
    cols = pid_n * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < H

    # Accumulator for output slice [BLOCK_H]
    y = tl.zeros([BLOCK_H], dtype=tl.float32)

    j_idx = tl.arange(0, TILE_J)
    k_idx = tl.arange(0, TILE_K)
    # Precompute per-k index offsets for pointer arithmetic
    k_w1_offsets = k_idx * stride_w1_2
    k_x_offsets = k_idx * stride_hidden_1

    # Loop over intermediate dimension tiles
    for j0 in tl.static_range(0, I, TILE_J):
        j_rng = j0 + j_idx
        j_mask = j_rng < I

        # Compute gate(j) and up(j) via matvecs with x
        acc_gate = tl.zeros([TILE_J], dtype=tl.float32)
        acc_up = tl.zeros([TILE_J], dtype=tl.float32)

        # Base pointers for current j-tile (gate and up rows)
        j_gate_base_ptrs = base_w1_e + j_rng[:, None] * stride_w1_1
        j_up_base_ptrs = j_gate_base_ptrs + I * stride_w1_1

        # Reduction over hidden dimension
        for k0 in tl.static_range(0, H, TILE_K):
            k_rng = k0 + k_idx
            k_mask = k_rng < H

            # Load x[t, k_rng]
            x_ptrs = base_x_row + k0 * stride_hidden_1 + k_x_offsets
            x_vals = tl.load(x_ptrs, mask=k_mask, other=0.0).to(tl.float32)

            # Load w1[eid, j_rng, k_rng] for gate part (first I rows)
            w1_gate_ptrs = j_gate_base_ptrs + k0 * stride_w1_2 + k_w1_offsets[None, :]
            w1_gate = tl.load(w1_gate_ptrs, mask=(j_mask[:, None] & k_mask[None, :]), other=0.0).to(tl.float32)
            acc_gate += tl.sum(w1_gate * x_vals[None, :], axis=1)

            # Load w1[eid, j_rng + I, k_rng] for up part (second I rows)
            w1_up_ptrs = j_up_base_ptrs + k0 * stride_w1_2 + k_w1_offsets[None, :]
            w1_up = tl.load(w1_up_ptrs, mask=(j_mask[:, None] & k_mask[None, :]), other=0.0).to(tl.float32)
            acc_up += tl.sum(w1_up * x_vals[None, :], axis=1)

        # act = silu(gate) * up
        gate = acc_gate
        up = acc_up
        silu_gate = gate / (1.0 + tl.exp(-gate))
        act_tile = silu_gate * up
        # Zero out-of-bounds j entries to be safe
        act_tile = tl.where(j_mask, act_tile, 0.0)

        # y[col] += sum_j w2[eid, col, j] * act[j]
        w2_ptrs = (
            base_w2_e
            + cols[:, None] * stride_w2_1
            + j_rng[None, :] * stride_w2_2
        )
        w2_block = tl.load(w2_ptrs, mask=(col_mask[:, None] & j_mask[None, :]), other=0.0).to(tl.float32)
        y += tl.sum(w2_block * act_tile[None, :], axis=1)

    # Apply routing weight and accumulate into output
    y = y * wgt
    out_ptrs = out_ptr + t * stride_out_0 + cols * stride_out_1
    tl.atomic_add(out_ptrs, y, mask=col_mask)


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
        # Compute routing (exactly as reference)
        num_tokens = hidden_states.shape[0]
        dtype = hidden_states.dtype
        scores = torch.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = torch.topk(scores, self.top_k, dim=-1)
        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
        topk_weights = topk_weights.to(dtype)

        # Triton path: fused per-(token, k) computation and accumulation
        device = hidden_states.device
        T = num_tokens
        K = self.top_k
        H = self.hidden_size
        I = self.intermediate_size

        # Cast expert weights to input dtype (as in reference)
        w1 = self.w1.to(dtype)
        w2 = self.w2.to(dtype)

        # Output accumulator in fp32 for numeric stability; final cast to dtype
        out32 = torch.zeros((T, H), dtype=torch.float32, device=device)

        # Strides in elements
        sh0, sh1 = hidden_states.stride()
        si0, si1 = topk_ids.stride()
        sw0, sw1 = topk_weights.stride()
        sw1_0, sw1_1, sw1_2 = w1.stride()
        sw2_0, sw2_1, sw2_2 = w2.stride()
        so0, so1 = out32.stride()

        # Tiling params tuned for H=128/I=64; safe for general sizes via masks
        BLOCK_H = 128
        TILE_J = 32
        TILE_K = 64

        grid = (T * K, triton.cdiv(H, BLOCK_H))
        _moe_fused_kernel[grid](
            hidden_states,
            topk_ids,
            topk_weights,
            w1,
            w2,
            out32,
            T,
            K=K,
            H=H,
            I=I,
            stride_hidden_0=sh0, stride_hidden_1=sh1,
            stride_ids_0=si0, stride_ids_1=si1,
            stride_wgt_0=sw0, stride_wgt_1=sw1,
            stride_w1_0=sw1_0, stride_w1_1=sw1_1, stride_w1_2=sw1_2,
            stride_w2_0=sw2_0, stride_w2_1=sw2_1, stride_w2_2=sw2_2,
            stride_out_0=so0, stride_out_1=so1,
            BLOCK_H=BLOCK_H, TILE_J=TILE_J, TILE_K=TILE_K,
            num_warps=4, num_stages=3
        )

        return out32.to(dtype)


class ModelNew(Model):
    pass


def get_inputs():
    num_tokens, hidden_size, num_experts = 83, 128, 8
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16, device="cuda")
    router_logits = torch.randn(num_tokens, num_experts, dtype=torch.float32, device="cuda")
    return [hidden_states, router_logits]


def get_init_inputs():
    return [8, 2, 128, 64]


if __name__ == "__main__":
    torch.manual_seed(42)
    model = Model(*get_init_inputs()).eval().cuda()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)
