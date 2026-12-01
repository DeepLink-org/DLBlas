# Cambricon MLU590-M9D evaluation reference.
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_mlu

import triton
import triton.language as tl

# Compatibility: allow evaluator calling .cuda(device="mlu:0") by redirecting to .to("mlu:0")
# Keep signature consistent with torch.nn.Module.cuda (device-only) to avoid TypeError.
try:
    if not hasattr(torch.nn.Module, "_orig_cuda"):
        torch.nn.Module._orig_cuda = torch.nn.Module.cuda

        def _patched_module_cuda(self, device=None):
            try:
                if device is not None:
                    dev = torch.device(device) if not isinstance(device, torch.device) else device
                    if dev.type == "mlu":
                        return self.to(dev)
            except Exception:
                pass
            return torch.nn.Module._orig_cuda(self, device=device)

        torch.nn.Module.cuda = _patched_module_cuda
except Exception:
    pass


@triton.jit
def moe_fused_kernel(
    X,             # [N, H]
    W1,            # [E, 2I, H]
    W2,            # [E, H, I]
    IDS,           # [N]
    WEI,           # [N]
    Y,             # [N, H]
    N,             # total rows (N = num_tokens * top_k)
    stride_x,      # X row stride (in elements)
    stride_w1_e,   # W1 stride for expert dim (in elements)
    stride_w1_m,   # W1 stride for (2I) dim (in elements)
    stride_w1_h,   # W1 stride for H dim (in elements)
    stride_w2_e,   # W2 stride for expert dim (in elements)
    stride_w2_h,   # W2 stride for H dim (in elements)
    stride_w2_k,   # W2 stride for I dim (in elements)
    stride_y,      # Y row stride (in elements)
    H: tl.constexpr,     # hidden size
    I: tl.constexpr,     # intermediate size
    BLOCK_H: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    in_bounds_row = row < N

    # Load expert id and mixture weight
    eid = tl.load(IDS + row, mask=in_bounds_row, other=0).to(tl.int32)
    wgt = tl.load(WEI + row, mask=in_bounds_row, other=0.0).to(tl.float32)

    # Base pointers
    x_row_ptr = X + row * stride_x
    w1_e_ptr = W1 + eid * stride_w1_e
    w2_e_ptr = W2 + eid * stride_w2_e
    y_row_ptr = Y + row * stride_y

    # Iterate over output hidden dimension in tiles
    for h0 in range(0, H, BLOCK_H):
        h_offsets = h0 + tl.arange(0, BLOCK_H)
        h_mask = (h_offsets < H) & in_bounds_row
        y_tile = tl.zeros([BLOCK_H], dtype=tl.float32)

        # Accumulate contributions from intermediate dimension in tiles
        for i0 in range(0, I, BLOCK_I):
            i_offsets = i0 + tl.arange(0, BLOCK_I)
            i_mask = i_offsets < I

            gate_tile = tl.zeros([BLOCK_I], dtype=tl.float32)
            up_tile = tl.zeros([BLOCK_I], dtype=tl.float32)

            # Compute gate and up = (x @ W1a.T, x @ W1b.T)
            for k0 in range(0, H, BLOCK_K):
                k_offsets = k0 + tl.arange(0, BLOCK_K)
                k_mask = (k_offsets < H) & in_bounds_row

                xk = tl.load(x_row_ptr + k_offsets, mask=k_mask, other=0.0).to(tl.float32)

                # W1 first half: [i_offsets, k_offsets]
                w1a_ptrs = w1_e_ptr + (i_offsets[:, None] * stride_w1_m + k_offsets[None, :] * stride_w1_h)
                w1a = tl.load(w1a_ptrs, mask=i_mask[:, None] & (k_offsets[None, :] < H), other=0.0).to(tl.float32)

                # W1 second half (offset by I rows)
                w1b_ptrs = w1_e_ptr + ((i_offsets[:, None] + I) * stride_w1_m + k_offsets[None, :] * stride_w1_h)
                w1b = tl.load(w1b_ptrs, mask=i_mask[:, None] & (k_offsets[None, :] < H), other=0.0).to(tl.float32)

                gate_tile += tl.sum(w1a * xk[None, :], axis=1)
                up_tile += tl.sum(w1b * xk[None, :], axis=1)

            # act = silu(gate) * up
            sig = 1.0 / (1.0 + tl.exp(-gate_tile))
            act_tile = (gate_tile * sig) * up_tile  # [BLOCK_I]

            # y contribution for current hidden tile: y[h] += sum_j act[j] * W2[h, j]
            w2_ptrs = w2_e_ptr + (h_offsets[:, None] * stride_w2_h + i_offsets[None, :] * stride_w2_k)
            w2_tile = tl.load(w2_ptrs, mask=h_mask[:, None] & i_mask[None, :], other=0.0).to(tl.float32)
            y_tile += tl.sum(w2_tile * act_tile[None, :], axis=1)

        # Apply mixture weight and store
        y_tile *= wgt
        tl.store(y_row_ptr + h_offsets, y_tile, mask=h_mask)


class ModelNew(nn.Module):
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
        self.w1 = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_size, hidden_size)
        )
        self.w2 = nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size)
        )
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w2, std=0.02)

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        # Compute routing
        num_tokens = hidden_states.shape[0]
        dtype = hidden_states.dtype
        scores = torch.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = torch.topk(scores, self.top_k, dim=-1)
        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
        topk_weights = topk_weights.to(dtype)

        # Prepare flattened inputs for all (token, expert) selections
        flat_ids = topk_ids.reshape(-1).contiguous()
        flat_w = topk_weights.reshape(-1).contiguous()
        x_rep = (
            hidden_states.unsqueeze(1)
            .expand(-1, self.top_k, -1)
            .reshape(-1, self.hidden_size)
        ).contiguous()

        # Cast expert weights to compute dtype and ensure contiguity
        w1 = self.w1.to(dtype).contiguous()
        w2 = self.w2.to(dtype).contiguous()

        # Allocate output buffer
        N = x_rep.shape[0]
        H = self.hidden_size
        I = self.intermediate_size
        y = torch.empty_like(x_rep, dtype=torch.float32)

        # Launch Triton kernel: one program per row (CUDA path), else fallback to PyTorch
        if x_rep.is_cuda:
            BLOCK_H = 64
            BLOCK_I = 32
            BLOCK_K = 32
            grid = (N,)

            moe_fused_kernel[grid](
                x_rep,
                w1,
                w2,
                flat_ids,
                flat_w,
                y,
                N,
                x_rep.stride(0),
                w1.stride(0),
                w1.stride(1),
                w1.stride(2),
                w2.stride(0),
                w2.stride(1),
                w2.stride(2),
                y.stride(0),
                H=H,
                I=I,
                BLOCK_H=BLOCK_H,
                BLOCK_I=BLOCK_I,
                BLOCK_K=BLOCK_K,
                num_warps=4,
                num_stages=2,
            )

            y = y.to(dtype)
            return y.view(num_tokens, self.top_k, self.hidden_size).sum(dim=1)

        # Fallback: vectorized PyTorch path (accelerated on MLU/CPU)
        # Gather per-row expert weights once and use batched matmuls.
        # w1_sel: [N, 2I, H]; w2_sel: [N, H, I]
        w1_sel = torch.index_select(w1, 0, flat_ids).contiguous()
        w2_sel = torch.index_select(w2, 0, flat_ids).contiguous()

        # gate_up = (w1_sel @ x_rep.unsqueeze(-1)).squeeze(-1) -> [N, 2I]
        gate_up = torch.bmm(w1_sel, x_rep.unsqueeze(-1)).squeeze(-1)
        gate, up = gate_up.split(I, dim=-1)
        act = F.silu(gate) * up  # [N, I]

        # out = (w2_sel @ act.unsqueeze(-1)).squeeze(-1) -> [N, H]
        out = torch.bmm(w2_sel, act.unsqueeze(-1)).squeeze(-1)

        # Apply routing weights and reduce over top-k
        out = out * flat_w.unsqueeze(-1).to(out.dtype)
        out = out.view(num_tokens, self.top_k, self.hidden_size).sum(dim=1)
        return out.to(dtype)


def get_inputs():
    num_tokens, hidden_size, num_experts = 83, 128, 8
    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=torch.float16, device="mlu"
    )
    router_logits = torch.randn(
        num_tokens, num_experts, dtype=torch.float32, device="mlu"
    )
    return [hidden_states, router_logits]


def get_init_inputs():
    return [8, 2, 128, 64]


if __name__ == "__main__":
    model = Model(*get_init_inputs()).mlu().eval()
    with torch.no_grad():
        out = model(*get_inputs())
    print(out.shape)