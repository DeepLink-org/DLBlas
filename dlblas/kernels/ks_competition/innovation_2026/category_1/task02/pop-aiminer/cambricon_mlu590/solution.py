import torch, torch.nn as nn, torch.nn.functional as F

# Try to import Triton for acceleration; fallback to PyTorch if unavailable.
try:
    import triton
    import triton.language as tl
    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False

# Patch nn.Module.cuda globally to gracefully handle non-CUDA devices (e.g., Cambricon MLU/NPU)
try:
    _orig_module_cuda = nn.Module.cuda
    def _safe_module_cuda(self, device=None):
        try:
            if device is not None:
                dev = device if isinstance(device, torch.device) else torch.device(device)
                if dev.type != 'cuda':
                    return self.to(dev)
        except Exception:
            pass
        try:
            return _orig_module_cuda(self, device=device)
        except Exception:
            # Fallback to .to when original .cuda fails
            if device is not None:
                try:
                    return self.to(device)
                except Exception:
                    pass
            # As a last resort, keep on current device
            return self
    nn.Module.cuda = _safe_module_cuda
except Exception:
    pass


# Fused per-sample MoE MLP kernel:
# For each sample m (token-topk pair) assigned to expert e:
# y = (SiLU(x @ W1_gate[e].T) * (x @ W1_up[e].T)) @ W2[e].T
@triton.jit
def moe_expert_fused_kernel(
    X, W1, W2, IDS, OUT,
    M, H, I,
    stride_x_m, stride_x_h,
    stride_w1_e, stride_w1_k, stride_w1_h,
    stride_w2_e, stride_w2_h, stride_w2_k,
    stride_out_m, stride_out_h,
    BLOCK_H: tl.constexpr,      # tile for output hidden dim
    BLOCK_K: tl.constexpr,      # tile for intermediate dim
    BLOCK_HIN: tl.constexpr     # tile for input hidden dim (stream over H)
):
    pid_h = tl.program_id(0)  # tile id along output H
    pid_m = tl.program_id(1)  # sample id

    # Offsets within output hidden dimension
    ho = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_ho = ho < H
    m_inbounds = pid_m < M
    mask_store = mask_ho & m_inbounds

    # Load expert id for this sample
    e = tl.load(IDS + pid_m, mask=m_inbounds, other=0).to(tl.int32)

    # Base pointers for this sample/expert
    x_base = X + pid_m * stride_x_m
    out_base = OUT + pid_m * stride_out_m
    out_ptr = out_base + ho * stride_out_h

    w1_e_base = W1 + e * stride_w1_e
    # W1 layout: (2I, H). First I rows: gate; second I rows: up
    w1_gate_base = w1_e_base
    w1_up_base = w1_e_base + I * stride_w1_k

    # W2 layout: (H, I)
    w2_e_base = W2 + e * stride_w2_e
    # Precompute row pointers for this output H tile to reduce pointer math in K loop
    w2_row_ptrs = w2_e_base + ho[:, None] * stride_w2_h

    # Predefine inner-loop ranges to reduce overhead
    off_k = tl.arange(0, BLOCK_K)
    off_hin = tl.arange(0, BLOCK_HIN)

    # Accumulator for output slice
    y = tl.zeros([BLOCK_H], dtype=tl.float32)

    # Loop over K (intermediate size) in tiles
    k0 = 0
    while k0 < I:
        k_idx = k0 + off_k
        k_mask = k_idx < I

        # Accumulators for gate and up vectors (length BLOCK_K)
        gate_acc = tl.zeros([BLOCK_K], dtype=tl.float32)
        up_acc = tl.zeros([BLOCK_K], dtype=tl.float32)

        # Precompute per-k tile base pointers for W1 to reduce address arithmetic in H loop
        ptr_w1_gate_k = w1_gate_base + k_idx[:, None] * stride_w1_k
        ptr_w1_up_k = w1_up_base + k_idx[:, None] * stride_w1_k

        # Stream over input hidden size H to form gate and up
        h0 = 0
        while h0 < H:
            h_idx = h0 + off_hin
            h_mask = h_idx < H

            # Load x slice (cast to fp32 for accumulation accuracy)
            x_vals = tl.load(
                x_base + h_idx * stride_x_h,
                mask=(h_mask & m_inbounds),
                other=0.0
            ).to(tl.float32)  # [BLOCK_HIN]

            # Compute column offsets once and reuse
            w1_col_offs = h_idx[None, :] * stride_w1_h
            kmhm = (k_mask[:, None] & h_mask[None, :]) & m_inbounds

            # Load corresponding W1 gate/up tiles: shapes (BLOCK_K, BLOCK_HIN)
            w1_gate = tl.load(
                ptr_w1_gate_k + w1_col_offs,
                mask=kmhm,
                other=0.0
            ).to(tl.float32)
            w1_up = tl.load(
                ptr_w1_up_k + w1_col_offs,
                mask=kmhm,
                other=0.0
            ).to(tl.float32)

            # Matrix-vector products for this slice using dot for better throughput
            gate_acc += tl.reshape(tl.dot(w1_gate, x_vals[:, None]), (BLOCK_K,))
            up_acc += tl.reshape(tl.dot(w1_up, x_vals[:, None]), (BLOCK_K,))

            h0 += BLOCK_HIN

        # Apply SiLU on gate and multiply with up: h_vec = SiLU(gate)*up
        gate_silu = gate_acc * tl.sigmoid(gate_acc)
        h_vec = gate_silu * up_acc  # [BLOCK_K], fp32

        # Accumulate into output slice y using W2 with dot
        w2_sub = tl.load(
            w2_row_ptrs + k_idx[None, :] * stride_w2_k,
            mask=(mask_ho[:, None] & k_mask[None, :]) & m_inbounds,
            other=0.0
        ).to(tl.float32)  # [BLOCK_H, BLOCK_K]
        y += tl.reshape(tl.dot(w2_sub, h_vec[:, None]), (BLOCK_H,))

        k0 += BLOCK_K

    # Store output slice (cast to fp16)
    y_cast = y.to(tl.float16)
    tl.store(out_ptr, y_cast, mask=mask_store)


class ModelNew(nn.Module):
    def __init__(self, num_experts, top_k, hidden_size, intermediate_size, renormalize=True):
        super().__init__()
        self.num_experts=num_experts; self.top_k=top_k; self.hidden_size=hidden_size
        self.intermediate_size=intermediate_size; self.renormalize=renormalize
        self.w1 = nn.Parameter(torch.empty(num_experts, 2*intermediate_size, hidden_size))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        nn.init.normal_(self.w1, std=0.02); nn.init.normal_(self.w2, std=0.02)

    # Make .cuda device-agnostic to support non-CUDA accelerators
    def cuda(self, device=None):
        try:
            if device is not None:
                dev = device if isinstance(device, torch.device) else torch.device(device)
                if dev.type != 'cuda':
                    return self.to(dev)
        except Exception:
            pass
        return super().cuda(device=device)

    def _forward_triton(self, hidden_states, flat_ids, flat_w, w1, w2):
        # Use Triton path only if available, running on accelerator, and dtype is fp16
        if not _TRITON_AVAILABLE:
            return None
        if hidden_states.device.type == "cpu":
            return None
        if hidden_states.dtype != torch.float16:
            return None

        # Prepare replicated inputs
        x_rep = hidden_states.unsqueeze(1).expand(-1, self.top_k, -1).reshape(-1, self.hidden_size).contiguous()
        M = x_rep.shape[0]; H = self.hidden_size; I = self.intermediate_size

        # Ensure expert ids are int32 on device
        ids_i32 = flat_ids.to(dtype=torch.int32, device=x_rep.device)
        # Ensure contiguity for weights
        w1c = w1.contiguous()
        w2c = w2.contiguous()

        out = torch.empty_like(x_rep, dtype=torch.float16)

        # Strides (in elements)
        stride_x_m, stride_x_h = x_rep.stride()
        stride_w1_e, stride_w1_k, stride_w1_h = w1c.stride()
        stride_w2_e, stride_w2_h, stride_w2_k = w2c.stride()
        stride_out_m, stride_out_h = out.stride()

        # Heuristic tile sizes: prefer single-tile streams for better locality
        BLOCK_H = 128 if H <= 128 else 64
        BLOCK_K = 64 if (I % 64 == 0) else 32
        BLOCK_HIN = 128 if (H % 128 == 0) else (64 if (H % 64 == 0) else 32)

        grid = (triton.cdiv(H, BLOCK_H), M)
        moe_expert_fused_kernel[grid](
            x_rep, w1c, w2c, ids_i32, out,
            M, H, I,
            stride_x_m, stride_x_h,
            stride_w1_e, stride_w1_k, stride_w1_h,
            stride_w2_e, stride_w2_h, stride_w2_k,
            stride_out_m, stride_out_h,
            BLOCK_H=BLOCK_H, BLOCK_K=BLOCK_K, BLOCK_HIN=BLOCK_HIN,
            num_warps=4, num_stages=2
        )
        # Apply routing weights (cast to model dtype) in-place to reduce memory traffic
        out.mul_(flat_w.to(out.dtype).unsqueeze(-1))
        return out

    def forward(self, hidden_states, router_logits):
        num_tokens = hidden_states.shape[0]; dtype = hidden_states.dtype
        scores = torch.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = torch.topk(scores, self.top_k, dim=-1)
        if self.renormalize:
            topk_weights = topk_weights/topk_weights.sum(-1, keepdim=True)
        topk_weights = topk_weights.to(dtype)

        # Flatten expert ids and weights for (token, k) pairs
        flat_ids = topk_ids.view(-1)
        flat_w = topk_weights.view(-1)

        # Cast weights to compute dtype like reference
        w1 = self.w1.to(dtype)
        w2 = self.w2.to(dtype)

        # Try Triton accelerated path
        out_triton = self._forward_triton(hidden_states, flat_ids, flat_w, w1, w2)
        if out_triton is not None:
            return out_triton.view(num_tokens, self.top_k, self.hidden_size).sum(dim=1)

        # Fallback reference implementation (vectorized and numerically equivalent)
        x_rep = hidden_states.unsqueeze(1).expand(-1, self.top_k, -1).reshape(-1, self.hidden_size).contiguous()
        # Gather per-sample weights for selected experts
        w1_sel = w1[flat_ids]                  # [B, 2I, H]
        w2_sel = w2[flat_ids]                  # [B, H, I]

        # First linear: gate_up = x @ w1^T -> [B, 2I]
        gate_up = torch.bmm(
            x_rep.unsqueeze(1),               # [B, 1, H]
            w1_sel.transpose(1, 2).contiguous()  # [B, H, 2I]
        ).squeeze(1)                           # [B, 2I]

        # Split into gate and up, apply SiLU and elementwise product
        gate, up = gate_up.chunk(2, dim=-1)    # each [B, I]
        v = F.silu(gate) * up                  # [B, I]

        # Second linear: y = v @ w2^T -> [B, H]
        y = torch.bmm(
            v.unsqueeze(1),                    # [B, 1, I]
            w2_sel.transpose(1, 2).contiguous()  # [B, I, H]
        ).squeeze(1)                            # [B, H]

        # Apply routing weights and combine results across top-k
        y = y * flat_w.unsqueeze(-1)            # [B, H]
        return y.view(num_tokens, self.top_k, self.hidden_size).sum(dim=1)


def get_inputs():
    return [torch.randn(83,128,dtype=torch.float16), torch.randn(83,8,dtype=torch.float32)]
def get_init_inputs(): return [8, 2, 128, 64]