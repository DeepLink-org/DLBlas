import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _moe_kernel(
    x_ptr, w1_ptr, w2_ptr, ids_ptr, w_ptr, out_ptr,
    T, H, I,
    stride_x_t, stride_x_h,
    stride_w1_e, stride_w1_r, stride_w1_h,
    stride_w2_e, stride_w2_h, stride_w2_i,
    stride_ids_t, stride_ids_k,
    stride_w_t, stride_w_k,
    stride_out_t, stride_out_h,
    E: tl.constexpr, K: tl.constexpr, RENORM: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_I: tl.constexpr,
):
    pid = tl.program_id(0)
    t_offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    h_offs = tl.arange(0, BLOCK_H)
    i_offs = tl.arange(0, BLOCK_I)
    k_offs = tl.arange(0, K)

    x = tl.load(x_ptr + t_offs[:, None] * stride_x_t + h_offs[None, :] * stride_x_h,
                mask=t_mask[:, None], other=0.0)  # [BLOCK_T, H] fp16

    w_tile = tl.load(w_ptr + t_offs[:, None] * stride_w_t + k_offs[None, :] * stride_w_k,
                     mask=t_mask[:, None], other=0.0).to(tl.float32)  # [BLOCK_T, K]
    denom = tl.sum(w_tile, axis=1)  # [BLOCK_T]
    denom = tl.where(denom > 0.0, denom, 1.0)

    acc = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)

    for e in tl.static_range(E):
        # w1[e] layout [2I, H]; load gate [H, I] and up [H, I] pre-transposed
        wg = tl.load(w1_ptr + e * stride_w1_e + i_offs[None, :] * stride_w1_r
                     + h_offs[:, None] * stride_w1_h)                       # [H, I]
        wu = tl.load(w1_ptr + e * stride_w1_e + (I + i_offs[None, :]) * stride_w1_r
                     + h_offs[:, None] * stride_w1_h)                       # [H, I]
        gate = tl.dot(x, wg)                                                # [BLOCK_T, I]
        up = tl.dot(x, wu)                                                  # [BLOCK_T, I]
        act = (gate * tl.sigmoid(gate) * up).to(tl.float16)                 # silu(gate) * up

        wd = tl.load(w2_ptr + e * stride_w2_e + h_offs[None, :] * stride_w2_h
                     + i_offs[:, None] * stride_w2_i)                       # [I, H]
        down = tl.dot(act, wd)                                              # [BLOCK_T, H]

        for k in tl.static_range(K):
            ids_k = tl.load(ids_ptr + t_offs * stride_ids_t + k * stride_ids_k,
                            mask=t_mask, other=-1)
            w_k = tl.load(w_ptr + t_offs * stride_w_t + k * stride_w_k,
                          mask=t_mask, other=0.0).to(tl.float32)
            if RENORM:
                w_k = w_k / denom
            m = (ids_k == e)
            acc += tl.where(m[:, None], down * w_k[:, None], 0.0)

    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + t_offs[:, None] * stride_out_t + h_offs[None, :] * stride_out_h,
             out, mask=t_mask[:, None])


def _moe_forward(x, w1, w2, topk_ids, topk_weights, renormalize):
    T, H = x.shape
    E = w1.shape[0]
    I = w2.shape[2]
    K = topk_ids.shape[1]
    assert w1.shape[1] == 2 * I
    assert H == 128 and I == 64, "kernel specialized for H=128, I=64"
    out = torch.empty((T, H), device=x.device, dtype=x.dtype)

    BLOCK_T = 16
    grid = (triton.cdiv(T, BLOCK_T),)
    _moe_kernel[grid](
        x, w1, w2, topk_ids, topk_weights, out,
        T, H, I,
        x.stride(0), x.stride(1),
        w1.stride(0), w1.stride(1), w1.stride(2),
        w2.stride(0), w2.stride(1), w2.stride(2),
        topk_ids.stride(0), topk_ids.stride(1),
        topk_weights.stride(0), topk_weights.stride(1),
        out.stride(0), out.stride(1),
        E=E, K=K, RENORM=renormalize,
        BLOCK_T=BLOCK_T, BLOCK_H=128, BLOCK_I=64,
        num_warps=4, num_stages=1,
    )
    return out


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

    def forward(self, hidden_states, router_logits):
        dtype = hidden_states.dtype

        scores = torch.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_ids = torch.topk(scores, self.top_k, dim=-1)

        w1 = self.w1.to(dtype)
        w2 = self.w2.to(dtype)

        return _moe_forward(hidden_states, w1, w2, topk_ids, topk_weights,
                            self.renormalize)


def get_inputs():
    num_tokens, hidden_size, num_experts = 83, 128, 8
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16, device="cuda")
    router_logits = torch.randn(num_tokens, num_experts, dtype=torch.float32, device="cuda")
    return [hidden_states, router_logits]


class ModelNew(Model):
    pass


def get_init_inputs():
    return [8, 2, 128, 64]


if __name__ == "__main__":
    init_inputs = get_init_inputs()
    model = Model(*init_inputs).cuda().eval()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)
