import torch
import torch.nn as nn

import triton
import triton.language as tl


@triton.jit
def moe_row_kernel(
    hidden_ptr, ids_ptr, flat_w_ptr, w1_ptr, w2_ptr, out_ptr,
    N, num_tokens, top_k, H, I, E,
    stride_hidden_n, stride_hidden_h,
    stride_w1_e, stride_w1_m, stride_w1_h,
    stride_w2_e, stride_w2_h, stride_w2_i,
    stride_out_n, stride_out_h,
    BLOCK_H: tl.constexpr, BLOCK_I: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    in_bounds = pid < N

    # Load expert id and weight for this row
    e = tl.load(ids_ptr + pid, mask=in_bounds, other=0).to(tl.int32)
    w = tl.load(flat_w_ptr + pid, mask=in_bounds, other=0).to(tl.float32)

    # Compute token index for this row: token = pid // top_k
    token = pid // top_k

    # Base pointers
    base_x = hidden_ptr + token * stride_hidden_n
    base_out = out_ptr + pid * stride_out_n

    # Expert base pointers
    w1_base_e = w1_ptr + e * stride_w1_e
    w2_base_e = w2_ptr + e * stride_w2_e

    # Tile over hidden/output dimension; accumulate locally to reduce global traffic
    h0 = 0
    while h0 < H:
        cols_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = cols_h < H

        y_tile = tl.zeros([BLOCK_H], dtype=tl.float32)

        # Iterate over intermediate dimension tiles
        m = 0
        while m < I:
            rows_i = m + tl.arange(0, BLOCK_I)
            mask_i = rows_i < I

            # Accumulators for gate and up projections for this tile of I
            gate_acc = tl.zeros([BLOCK_I], dtype=tl.float32)
            up_acc = tl.zeros([BLOCK_I], dtype=tl.float32)

            # Accumulate gate/up = x @ w1[e].T over hidden dimension H
            k = 0
            while k < H:
                offs_h = k + tl.arange(0, BLOCK_H)
                mask_h_k = offs_h < H

                # Load x chunk
                x_chunk = tl.load(base_x + offs_h * stride_hidden_h, mask=(mask_h_k & in_bounds), other=0.0).to(tl.float32)

                # Load w1 tiles for gate and up parts
                w1_gate_ptrs = (
                    w1_base_e
                    + rows_i[:, None] * stride_w1_m
                    + offs_h[None, :] * stride_w1_h
                )
                w1_up_ptrs = (
                    w1_base_e
                    + (rows_i + I)[:, None] * stride_w1_m
                    + offs_h[None, :] * stride_w1_h
                )
                w1_gate_tile = tl.load(w1_gate_ptrs, mask=(mask_i[:, None] & mask_h_k[None, :] & in_bounds), other=0.0).to(tl.float32)
                w1_up_tile = tl.load(w1_up_ptrs, mask=(mask_i[:, None] & mask_h_k[None, :] & in_bounds), other=0.0).to(tl.float32)

                gate_acc += tl.sum(w1_gate_tile * x_chunk[None, :], axis=1)
                up_acc += tl.sum(w1_up_tile * x_chunk[None, :], axis=1)

                k += BLOCK_H

            # act_tile = silu(gate_acc) * up_acc in float32 for stability
            sig = 1.0 / (1.0 + tl.exp(-gate_acc))
            act_tile = (gate_acc * sig) * up_acc  # [BLOCK_I], float32

            # Load w2 tile for current output columns and accumulate contribution
            w2_ptrs = (
                w2_base_e
                + cols_h[:, None] * stride_w2_h
                + rows_i[None, :] * stride_w2_i
            )
            w2_tile = tl.load(w2_ptrs, mask=(mask_h[:, None] & mask_i[None, :] & in_bounds), other=0.0).to(tl.float32)

            y_tile += tl.sum(w2_tile * act_tile[None, :], axis=1)

            m += BLOCK_I

        # Apply weight and write back once per tile
        y_tile = y_tile * w
        tl.store(base_out + cols_h * stride_out_h, y_tile, mask=(mask_h & in_bounds))

        h0 += BLOCK_H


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

        # Router: softmax + topk on float32 for stability
        scores = torch.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = torch.topk(scores, self.top_k, dim=-1)
        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
        topk_weights = topk_weights.to(dtype)

        # Prepare flattened ids and weights in row-major order
        flat_ids = topk_ids.reshape(-1).contiguous()
        flat_w = topk_weights.reshape(-1).contiguous()

        # Cast expert weights to compute dtype
        w1 = self.w1.to(dtype)
        w2 = self.w2.to(dtype)

        # Triton fast path: compute per replicated row in parallel
        device = hidden_states.device
        N = num_tokens * self.top_k
        H = self.hidden_size
        I = self.intermediate_size
        E = self.num_experts

        # Output buffer (float32 accumulate then cast to dtype); no need to zero-init
        out_buf = torch.empty((N, H), dtype=torch.float32, device=device)

        # Ensure contiguous tensors and appropriate dtypes
        hidden = hidden_states.contiguous()
        flat_ids_i32 = flat_ids.to(torch.int32)
        flat_w_contig = flat_w.contiguous()
        w1_c = w1.contiguous()
        w2_c = w2.contiguous()

        # Strides
        shn, shh = hidden.stride()
        sw1_e, sw1_m, sw1_h = w1_c.stride()
        sw2_e, sw2_h, sw2_i = w2_c.stride()
        son, soh = out_buf.stride()

        BLOCK_H = 128
        BLOCK_I = 64

        grid = (N,)
        moe_row_kernel[grid](
            hidden, flat_ids_i32, flat_w_contig, w1_c, w2_c, out_buf,
            N, num_tokens, self.top_k, H, I, E,
            shn, shh,
            sw1_e, sw1_m, sw1_h,
            sw2_e, sw2_h, sw2_i,
            son, soh,
            BLOCK_H=BLOCK_H, BLOCK_I=BLOCK_I,
            num_warps=4, num_stages=3,
        )

        # Cast back to requested dtype and finish aggregation
        out_buf = out_buf.to(dtype)
        return out_buf.view(num_tokens, self.top_k, H).sum(dim=1)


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
    model = Model(*get_init_inputs()).eval().to("cuda")
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)
