import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _moe_row_kernel(
    X,
    EIDS,
    W1,
    W2,
    W_ROW,
    OUT,
    R,
    H: tl.constexpr,
    I: tl.constexpr,
    K: tl.constexpr,
):
    rid = tl.program_id(0)
    in_range = rid < R

    t = rid // K
    e = tl.load(EIDS + rid, mask=in_range, other=0).to(tl.int32)
    w_row = tl.load(W_ROW + rid, mask=in_range, other=0.0).to(tl.float32)

    offs_h = tl.arange(0, H)
    offs_2i = tl.arange(0, 2 * I)
    offs_i = tl.arange(0, I)
    tl.multiple_of(offs_h, 8)
    tl.multiple_of(offs_i, 8)

    x_ptrs = X + t * H + offs_h
    x = tl.load(x_ptrs, mask=(offs_h < H) & in_range, other=0.0).to(tl.float32)

    base_w1_e = W1 + e.to(tl.int64) * (2 * I * H)
    w1_ptrs = base_w1_e + offs_2i[:, None] * H + offs_h[None, :]
    w1_e = tl.load(
        w1_ptrs,
        mask=(offs_2i[:, None] < (2 * I)) & (offs_h[None, :] < H) & in_range,
        other=0.0,
    ).to(tl.float32)
    gate_up = tl.sum(w1_e * x[None, :], axis=1)

    gate = gate_up[0:I]
    up = gate_up[I:2 * I]
    silu_gate = gate * tl.sigmoid(gate)
    act = silu_gate * up
    act = act * w_row

    base_w2_e = W2 + e.to(tl.int64) * (H * I)
    w2_ptrs = base_w2_e + offs_h[:, None] * I + offs_i[None, :]
    w2_e = tl.load(
        w2_ptrs,
        mask=(offs_h[:, None] < H) & (offs_i[None, :] < I) & in_range,
        other=0.0,
    ).to(tl.float32)
    out_vec = tl.sum(w2_e * act[None, :], axis=1)

    out_ptrs = OUT + rid * H + offs_h
    tl.store(out_ptrs, out_vec, mask=in_range & (offs_h < H))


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
        T = hidden_states.shape[0]
        H = self.hidden_size
        I = self.intermediate_size
        K = self.top_k
        dtype = hidden_states.dtype

        scores = torch.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = torch.topk(scores, self.top_k, dim=-1)
        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
        topk_weights = topk_weights.to(dtype)

        R = T * K
        if R == 0:
            return torch.zeros((T, H), dtype=dtype, device=hidden_states.device)

        flat_ids = topk_ids.reshape(-1).to(torch.int32).contiguous()
        flat_w = topk_weights.reshape(-1).contiguous()
        w1 = self.w1.to(dtype).contiguous()
        w2 = self.w2.to(dtype).contiguous()

        out_flat = torch.empty((R, H), dtype=torch.float32, device=hidden_states.device)

        grid = (R,)
        _moe_row_kernel[grid](
            hidden_states.contiguous(),
            flat_ids,
            w1,
            w2,
            flat_w,
            out_flat,
            R,
            H=H,
            I=I,
            K=K,
            num_warps=4,
            num_stages=2,
        )

        out = out_flat.view(T, K, H).sum(dim=1).to(dtype)
        return out


class ModelNew(Model):
    pass


def get_inputs():
    num_tokens, hidden_size, num_experts = 83, 128, 8
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16)
    router_logits = torch.randn(num_tokens, num_experts, dtype=torch.float32)
    return [hidden_states, router_logits]


def get_init_inputs():
    return [8, 2, 128, 64]


if __name__ == "__main__":
    init_inputs = get_init_inputs()
    model = ModelNew(*init_inputs)
    inputs = get_inputs()
    model.eval()
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)
