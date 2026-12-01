import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

GCU_NUM_GRID = 24

LOG2_E = tl.constexpr(1.4426950408889634)
NEG_INF = tl.constexpr(float("-inf"))


@triton.jit
def moe_fused_kernel(
    hidden_ptr,
    router_ptr,
    w1_ptr,
    w2_ptr,
    out_ptr,
    total_tokens,
    E: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    TOP_K: tl.constexpr,
    RENORM: tl.constexpr,
    NUM_SPC: tl.constexpr,
):
    pid = tl.program_id(0)
    k_offs = tl.arange(0, H)
    i_offs = tl.arange(0, I)
    e_offs = tl.arange(0, E)
    for t in range(pid, total_tokens, NUM_SPC):
        # ---- routing: top-2 experts from raw logits (softmax is monotonic) ----
        r = tl.load(router_ptr + t * E + e_offs)
        l0 = tl.max(r, axis=0)
        i0 = tl.argmax(r, axis=0)
        r2 = tl.where(e_offs == i0, NEG_INF, r)
        l1 = tl.max(r2, axis=0)
        i1 = tl.argmax(r2, axis=0)
        if RENORM:
            w0 = tl.sigmoid(l0 - l1).to(tl.float16)
            w1 = tl.sigmoid(l1 - l0).to(tl.float16)
        else:
            m = l0
            expv = tl.math.exp2((r - m) * LOG2_E)
            p = expv / tl.sum(expv, axis=0)
            v0 = tl.max(p, axis=0)
            p2 = tl.where(e_offs == i0, NEG_INF, p)
            v1 = tl.max(p2, axis=0)
            w0 = v0.to(tl.float16)
            w1 = v1.to(tl.float16)

        # ---- expert compute: SwiGLU FFN for the two selected experts ----
        x_vec = tl.load(hidden_ptr + t * H + k_offs).to(tl.float32)
        acc = tl.zeros([H], dtype=tl.float32)
        for s in range(TOP_K):
            e = i0 if s == 0 else i1
            w = (w0 if s == 0 else w1).to(tl.float32)
            w1_gate = tl.load(
                w1_ptr + e * (2 * I * H) + i_offs[:, None] * H + k_offs[None, :]
            ).to(tl.float32)
            w1_up = tl.load(
                w1_ptr + e * (2 * I * H) + (I + i_offs[:, None]) * H + k_offs[None, :]
            ).to(tl.float32)
            gate = tl.sum(x_vec[None, :] * w1_gate, axis=1)
            up = tl.sum(x_vec[None, :] * w1_up, axis=1)
            act = gate * tl.sigmoid(gate) * up
            w2_tile = tl.load(
                w2_ptr + e * (H * I) + k_offs[:, None] * I + i_offs[None, :]
            ).to(tl.float32)
            down = tl.sum(act[None, :] * w2_tile, axis=1)
            acc += down * w
        tl.store(out_ptr + t * H + k_offs, acc.to(tl.float16))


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

    def forward(self, hidden_states, router_logits):
        num_tokens = hidden_states.shape[0]
        dtype = hidden_states.dtype
        hidden_states = hidden_states.contiguous()
        router_logits = router_logits.contiguous().float()
        w1 = self.w1.to(dtype).contiguous()
        w2 = self.w2.to(dtype).contiguous()
        out = torch.empty((num_tokens, self.hidden_size), dtype=dtype, device=hidden_states.device)
        moe_fused_kernel[(GCU_NUM_GRID,)](
            hidden_states, router_logits, w1, w2, out,
            num_tokens,
            E=self.num_experts,
            H=self.hidden_size,
            I=self.intermediate_size,
            TOP_K=self.top_k,
            RENORM=1 if self.renormalize else 0,
            NUM_SPC=GCU_NUM_GRID,
            num_warps=1,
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
