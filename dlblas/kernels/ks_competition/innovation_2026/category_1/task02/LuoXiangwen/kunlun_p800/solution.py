import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[],
    generate_configs="mm",
    key=["M", "N", "K"],
)
@triton.jit
def _klx_mm_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    A_ptrs = A + (rm[:, None] * stride_am + rk[None, :] * stride_ak)
    B_ptrs = B + (rk[:, None] * stride_bk + rn[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_remaining = K - k * BLOCK_K
        a = tl.load(A_ptrs, mask=rk[None, :] < k_remaining, other=0.0)
        b = tl.load(B_ptrs, mask=rk[:, None] < k_remaining, other=0.0)
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)
        A_ptrs += BLOCK_K * stride_ak
        B_ptrs += BLOCK_K * stride_bk
    c_mask = (rm[:, None] < M) & (rn[None, :] < N)
    C_ptrs = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    tl.store(C_ptrs, acc.to(C.dtype.element_ty), mask=c_mask)


def _mm_launch(a, b, out):
    M, K = a.shape
    _, N = b.shape
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    _klx_mm_kernel[grid](
        a,
        b,
        out,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        out.stride(0),
        out.stride(1),
    )


@triton.jit
def _silu_mul_kernel(
    gate_up_ptr,
    act_ptr,
    total_rows,
    I: tl.constexpr,
    stride_gu_r,
    stride_act_r,
    BLOCK_R: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_i = tl.program_id(1)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_r = offs_r < total_rows
    mask_i = offs_i < I
    msk = mask_r[:, None] & mask_i[None, :]
    row_base = offs_r[:, None] * stride_gu_r
    gate = tl.load(gate_up_ptr + row_base + offs_i[None, :], mask=msk, other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + row_base + (offs_i[None, :] + I), mask=msk, other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-gate))
    out = gate * sig * up
    tl.store(
        act_ptr + offs_r[:, None] * stride_act_r + offs_i[None, :],
        out.to(act_ptr.dtype.element_ty),
        mask=msk,
    )


@triton.jit
def _gather_weight_sum_kernel(
    down_ptr,
    ids_ptr,
    w_ptr,
    out_ptr,
    R,
    H,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    base_t = pid_t * TOPK
    for k in range(TOPK):
        r = base_t + k
        e = tl.load(ids_ptr + r)
        w = tl.load(w_ptr + r).to(tl.float32)
        d = tl.load(down_ptr + e * R * H + r * H + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        acc += d * w
    tl.store(out_ptr + pid_t * H + offs_h, acc.to(out_ptr.dtype.element_ty), mask=h_mask)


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

        w1 = torch.empty(num_experts, 2 * intermediate_size, hidden_size)
        w2 = torch.empty(num_experts, hidden_size, intermediate_size)
        nn.init.normal_(w1, std=0.02)
        nn.init.normal_(w2, std=0.02)
        self.w1 = nn.Parameter(w1)
        self.w2 = nn.Parameter(w2)
        self._w1_cast = None
        self._w2_cast = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        dtype = hidden_states.dtype
        device = hidden_states.device
        E = self.num_experts
        topk = self.top_k
        H = self.hidden_size
        I = self.intermediate_size
        R = num_tokens * topk

        scores = torch.softmax(router_logits, dim=-1)
        topk_weights, topk_ids = torch.topk(scores, topk, dim=-1)
        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
        topk_weights = topk_weights.to(dtype)

        flat_ids = topk_ids.view(-1)
        flat_w = topk_weights.view(-1)

        x_rep = (
            hidden_states.unsqueeze(1)
            .expand(-1, topk, -1)
            .reshape(-1, H)
        )

        if self._w1_cast is None or self._w1_cast.dtype != dtype or self._w1_cast.device != device:
            self._w1_cast = self.w1.to(dtype).transpose(-1, -2).contiguous()
            self._w2_cast = self.w2.to(dtype).transpose(-1, -2).contiguous()
        w1_t = self._w1_cast
        w2_t = self._w2_cast

        gate_up = torch.empty((E, R, 2 * I), dtype=dtype, device=device)
        for e in range(E):
            _mm_launch(x_rep, w1_t[e], gate_up[e])
        total_rows = E * R
        gate_up_flat = gate_up.reshape(total_rows, 2 * I)

        act = torch.empty((E, R, I), dtype=dtype, device=device)
        act_flat = act.view(total_rows, I)

        BLOCK_R = 16
        BLOCK_I = I
        grid = (triton.cdiv(total_rows, BLOCK_R), triton.cdiv(I, BLOCK_I))
        _silu_mul_kernel[grid](
            gate_up_flat,
            act_flat,
            total_rows,
            I,
            gate_up_flat.stride(0),
            act_flat.stride(0),
            BLOCK_R,
            BLOCK_I,
            num_warps=4,
        )

        down = torch.empty((E, R, H), dtype=dtype, device=device)
        down_2d = down.view(E * R, H)
        for e in range(E):
            act_e = act[e]
            out_e = down_2d[e * R:(e + 1) * R]
            _mm_launch(act_e, w2_t[e], out_e)

        out = torch.empty((num_tokens, H), dtype=dtype, device=device)
        BLOCK_H = H
        grid2 = (num_tokens, triton.cdiv(H, BLOCK_H))
        _gather_weight_sum_kernel[grid2](
            down,
            flat_ids,
            flat_w,
            out,
            R,
            H,
            TOPK=topk,
            BLOCK_H=BLOCK_H,
            num_warps=4,
        )
        return out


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
