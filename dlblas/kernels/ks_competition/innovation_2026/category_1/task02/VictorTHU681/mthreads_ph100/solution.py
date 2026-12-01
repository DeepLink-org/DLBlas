import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _moe_gate_up_silu_kernel(
    x_ptr,           # [T, K] hidden states
    w1_ptr,          # [E, 2N, K] fused gate/up weights
    ids_ptr,         # [T*TOP_K] expert id per (token, k) pair
    out_ptr,         # [T*TOP_K, N] silu(gate) * up intermediate
    K, N,
    stride_xm, stride_xk,
    stride_we, stride_wn, stride_wk,
    stride_om, stride_on,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)          # (token, k) pair index
    pid_n = tl.program_id(1)          # output-N block index

    token = pid_m // TOP_K
    expert = tl.load(ids_ptr + pid_m)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(x_ptr + token * stride_xm + offs_k * stride_xk,
                    mask=mask_k, other=0.0).to(tl.float32)
        wg = tl.load(w1_ptr + expert * stride_we
                     + offs_n[:, None] * stride_wn
                     + offs_k[None, :] * stride_wk,
                     mask=mask_n[:, None] & mask_k[None, :],
                     other=0.0).to(tl.float32)
        wu = tl.load(w1_ptr + expert * stride_we
                     + (offs_n[:, None] + N) * stride_wn
                     + offs_k[None, :] * stride_wk,
                     mask=mask_n[:, None] & mask_k[None, :],
                     other=0.0).to(tl.float32)
        acc_g += tl.sum(x[None, :] * wg, axis=1)
        acc_u += tl.sum(x[None, :] * wu, axis=1)

    # silu(gate) * up, numerically stable form
    act = acc_g / (1.0 + tl.exp(-acc_g)) * acc_u
    tl.store(out_ptr + pid_m * stride_om + offs_n * stride_on,
             act.to(out_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _moe_down_proj_kernel(
    inter_ptr,       # [T*TOP_K, N] intermediate activations
    w2_ptr,          # [E, H, N] down-projection weights
    ids_ptr,         # [T*TOP_K] expert ids
    w_ptr,           # [T*TOP_K] routing weights
    out_ptr,         # [T, H] output
    N, H,
    stride_im, stride_in,
    stride_we, stride_wh, stride_wn,
    stride_om, stride_oh,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_t = tl.program_id(0)          # token index
    pid_h = tl.program_id(1)          # output-H block index

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for k in range(TOP_K):
        row = pid_t * TOP_K + k
        expert = tl.load(ids_ptr + row)
        wk = tl.load(w_ptr + row).to(tl.float32)
        for n0 in range(0, N, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            a = tl.load(inter_ptr + row * stride_im + offs_n * stride_in,
                        mask=mask_n, other=0.0).to(tl.float32)
            w2 = tl.load(w2_ptr + expert * stride_we
                         + offs_h[:, None] * stride_wh
                         + offs_n[None, :] * stride_wn,
                         mask=mask_h[:, None] & mask_n[None, :],
                         other=0.0).to(tl.float32)
            acc += wk * tl.sum(a[None, :] * w2, axis=1)

    tl.store(out_ptr + pid_t * stride_om + offs_h * stride_oh,
             acc.to(out_ptr.dtype.element_ty), mask=mask_h)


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

        # w1: gate+up fused projection  [E, 2*intermediate, hidden]
        self.w1 = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_size, hidden_size)
        )
        # w2: down projection  [E, hidden, intermediate]
        self.w2 = nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size)
        )
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w2, std=0.02)

    def forward(
        self,
        hidden_states: torch.Tensor,   # [T, H]
        router_logits: torch.Tensor,   # [T, E]  float32
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        dtype = hidden_states.dtype

        # --- routing (identical semantics to the reference implementation) ---
        scores = torch.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = torch.topk(scores, self.top_k, dim=-1)  # [T, top_k]
        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)

        T = num_tokens
        K = self.hidden_size
        N = self.intermediate_size
        top_k = self.top_k
        M = T * top_k

        x = hidden_states.contiguous()
        flat_ids = topk_ids.reshape(-1).contiguous()
        flat_w = topk_weights.reshape(-1).contiguous()

        w1 = self.w1        # [E, 2N, K]
        w2 = self.w2        # [E, K, N]

        inter = torch.empty((M, N), dtype=torch.float32, device=x.device)
        out = torch.empty((T, K), dtype=dtype, device=x.device)

        # Kernel 1: fused gate/up projection + SiLU for every (token, k) pair
        BLOCK_N1, BLOCK_K1 = 32, 64
        grid1 = (M, triton.cdiv(N, BLOCK_N1))
        _moe_gate_up_silu_kernel[grid1](
            x, w1, flat_ids, inter,
            K, N,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1), w1.stride(2),
            inter.stride(0), inter.stride(1),
            TOP_K=top_k, BLOCK_N=BLOCK_N1, BLOCK_K=BLOCK_K1,
            num_warps=4,
        )

        # Kernel 2: down projection + routing-weight accumulation per token
        # (each program owns one token row -> no atomics needed)
        BLOCK_H2, BLOCK_N2 = 64, 64
        grid2 = (T, triton.cdiv(K, BLOCK_H2))
        _moe_down_proj_kernel[grid2](
            inter, w2, flat_ids, flat_w, out,
            N, K,
            inter.stride(0), inter.stride(1),
            w2.stride(0), w2.stride(1), w2.stride(2),
            out.stride(0), out.stride(1),
            TOP_K=top_k, BLOCK_H=BLOCK_H2, BLOCK_N=BLOCK_N2,
            num_warps=4,
        )

        return out




def get_init_inputs():
    # num_experts, top_k, hidden_size, intermediate_size
    return [8, 2, 128, 64]


# ---- 以下输入定义取自官方 reference（打包时自动对齐）----

def get_inputs():
    # hidden_states: [num_tokens, hidden_size], float16
    # router_logits:  [num_tokens, num_experts], float32
    num_tokens, hidden_size, num_experts = 83, 128, 8
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16, device="cuda")
    router_logits = torch.randn(num_tokens, num_experts, dtype=torch.float32, device="cuda")
    return [hidden_states, router_logits]
