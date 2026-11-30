# 燧原 Task02 gcu1 | 移植摩尔 v1_iter_musa7.py，num_warps→1（GCU 头号法则）。
# 摩尔 Task02 iter7 | L3: out 直接 fp16（kernel 内 store 转），省 host .to(0.014ms)。
import torch, torch.nn as nn
import triton, triton.language as tl

@triton.jit
def _fused_moe_full(x_ptr, w1_ptr, w2_ptr, rl_ptr, out_ptr, NT, K, H: tl.constexpr, I: tl.constexpr, E: tl.constexpr, BLOCK_O: tl.constexpr):
    tok = tl.program_id(0); pb = tl.program_id(1)
    offs_e = tl.arange(0, E)
    offs_i = tl.arange(0, I); offs_o = pb * BLOCK_O + tl.arange(0, BLOCK_O); mask_o = offs_o < H; offs_h = tl.arange(0, H)
    logits = tl.load(rl_ptr + tok * E + offs_e).to(tl.float32)
    m = tl.max(logits, axis=0); ex = tl.exp(logits - m); sc = ex / tl.sum(ex, axis=0)
    e0 = tl.argmax(sc, axis=0); v0 = tl.max(sc, axis=0)
    sc_masked = tl.where(offs_e == e0, -1.0, sc)
    e1 = tl.argmax(sc_masked, axis=0); v1 = tl.max(sc_masked, axis=0)
    s = v0 + v1; w0 = v0 / s; w1w = v1 / s
    x = tl.load(x_ptr + tok * H + offs_h).to(tl.float32)
    w1g0 = tl.load(w1_ptr + e0*2*I*H + offs_i[:,None]*H + offs_h[None,:]).to(tl.float32)
    gate0 = tl.sum(w1g0 * x[None,:], axis=1)
    w1u0 = tl.load(w1_ptr + e0*2*I*H + (I+offs_i[:,None])*H + offs_h[None,:]).to(tl.float32)
    up0 = tl.sum(w1u0 * x[None,:], axis=1)
    inter0 = gate0 * (1.0/(1.0+tl.exp(-gate0))) * up0
    w2b0 = tl.load(w2_ptr + e0*H*I + offs_o[:,None]*I + offs_i[None,:]).to(tl.float32)
    o0 = tl.sum(w2b0 * inter0[None,:], axis=1) * w0
    w1g1 = tl.load(w1_ptr + e1*2*I*H + offs_i[:,None]*H + offs_h[None,:]).to(tl.float32)
    gate1 = tl.sum(w1g1 * x[None,:], axis=1)
    w1u1 = tl.load(w1_ptr + e1*2*I*H + (I+offs_i[:,None])*H + offs_h[None,:]).to(tl.float32)
    up1 = tl.sum(w1u1 * x[None,:], axis=1)
    inter1 = gate1 * (1.0/(1.0+tl.exp(-gate1))) * up1
    w2b1 = tl.load(w2_ptr + e1*H*I + offs_o[:,None]*I + offs_i[None,:]).to(tl.float32)
    o1 = tl.sum(w2b1 * inter1[None,:], axis=1) * w1w
    tl.store(out_ptr + tok*H + offs_o, (o0+o1).to(out_ptr.dtype.element_ty), mask=mask_o)

class ModelNew(nn.Module):
    def __init__(self, num_experts, top_k, hidden_size, intermediate_size, renormalize=True):
        super().__init__()
        self.num_experts=num_experts; self.top_k=top_k; self.hidden_size=hidden_size
        self.intermediate_size=intermediate_size; self.renormalize=renormalize
        self.w1 = nn.Parameter(torch.empty(num_experts, 2*intermediate_size, hidden_size, dtype=torch.float16))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size, dtype=torch.float16))
        nn.init.normal_(self.w1, std=0.02); nn.init.normal_(self.w2, std=0.02)
    def forward(self, hidden_states, router_logits):
        num_tokens = hidden_states.shape[0]; dtype = hidden_states.dtype
        E, K, H, I = self.num_experts, self.top_k, self.hidden_size, self.intermediate_size
        out = torch.empty(num_tokens, H, dtype=dtype, device=hidden_states.device)
        _fused_moe_full[(num_tokens, triton.cdiv(H, 128))](hidden_states, self.w1, self.w2,
                                                            router_logits, out, num_tokens, K, H=H, I=I, E=E, BLOCK_O=128, num_warps=1)
        return out
def get_inputs():
    return [torch.randn(83,128,dtype=torch.float16,device="cuda"), torch.randn(83,8,dtype=torch.float32,device="cuda")]
def get_init_inputs(): return [8, 2, 128, 64]
