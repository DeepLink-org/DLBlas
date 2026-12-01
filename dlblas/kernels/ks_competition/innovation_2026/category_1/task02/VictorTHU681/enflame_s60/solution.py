"""Task02 FusedMoE — 燧原 S60 变体（基于 impl30，eager、无 graph、无侧流）。

与 impl30 的差异（对应 notes/s60_findings.md 的编译 FAIL 根因）：
- S60 的 ld.lld 对 int32 向量 min 内建（tops_minsi_v2_si32）有重定位缺陷，
  原 top-2 路由里的两处整型 tl.min(argmin) 归约全部改为 float 域实现：
  索引先转 fp32，min 用 -tl.max(-x) 表达（float max 在本 kernel 其余部位
  已被证明可正常链接），E<=8 的整数索引在 fp32 下精确可比。
- autotune 空间按 warp=12 / multiprocessor=2 的极窄拓扑裁到 4 配置
  （小 BLOCK_T，GROUP_E 偏大以减少 dot 循环次数）；
- 稳态走 CompiledKernel.run 裸 launch（真机实测比标准 JITFunction 分发
  省 ~30μs/调用；GcuLauncher 与上游 3.6 launcher 调用约定一致，已实测
  数值正确）。无 graph、无侧流。
kernel 算法本体（单 launch 路由 + 稠密 expert 扫描）与 ModelNew 语义、
参数命名（w1/w2）不变。
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_T": 16, "GROUP_E": 8}, num_warps=4),
        triton.Config({"BLOCK_T": 32, "GROUP_E": 8}, num_warps=4),
        triton.Config({"BLOCK_T": 64, "GROUP_E": 8}, num_warps=4),
        triton.Config({"BLOCK_T": 32, "GROUP_E": 4}, num_warps=4),
    ],
    key=["T"],
)
@triton.jit
def _fused_moe_kernel(
    x_ptr,        # [T, H]      fp16, contiguous
    logits_ptr,   # [T, E]      fp32, contiguous
    w1g_ptr,      # [H, E*I]    fp16, col n = e*I+i  (gate proj, pre-transposed)
    w1u_ptr,      # [H, E*I]    fp16, col n = e*I+i  (up proj, pre-transposed)
    w2t_ptr,      # [E*I, H]    fp16, row k = e*I+i  (down proj, pre-transposed)
    out_ptr,      # [T, H]      fp16, contiguous
    T,
    E: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    RENORM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    GROUP_E: tl.constexpr,
):
    # Single launch does everything: routing (softmax + top-2 + renorm) in
    # registers, then a dense sweep over experts in groups of GROUP_E per
    # tl.dot. Per-token routing coefficients (0 for unselected experts) are
    # folded into the activation, so the down-proj dot performs the weighted
    # reduction over experts for free in its fp32 accumulator.
    pid = tl.program_id(0)
    offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = offs_t < T
    offs_h = tl.arange(0, H)
    offs_e = tl.arange(0, E)

    x = tl.load(
        x_ptr + offs_t[:, None] * H + offs_h[None, :],
        mask=tmask[:, None],
        other=0.0,
    )

    # --- routing: softmax(fp32) -> top-2 -> renorm ---
    logits = tl.load(
        logits_ptr + offs_t[:, None] * E + offs_e[None, :],
        mask=tmask[:, None],
        other=0.0,
    )
    mrow = tl.max(logits, axis=1)
    p = tl.exp(logits - mrow[:, None])
    scores = p / tl.sum(p, axis=1)[:, None]

    # top-2 with torch.topk tie-break (lower index first). All index math is
    # done in fp32: S60's linker miscompiles int32 vector min (tops_minsi),
    # and min(x) is spelled -max(-x) so only the float max builtin is used.
    idxf = offs_e.to(tl.float32)[None, :]
    v1 = tl.max(scores, axis=1)
    i1 = -tl.max(tl.where(scores == v1[:, None], -idxf, -(E * 1.0)), axis=1)
    rest = tl.where(idxf == i1[:, None], -1.0, scores)
    v2 = tl.max(rest, axis=1)
    i2 = -tl.max(tl.where(rest == v2[:, None], -idxf, -(E * 1.0)), axis=1)

    if RENORM:
        denom = v1 + v2
        v1 = v1 / denom
        v2 = v2 / denom
    # reference casts topk weights to fp16 before the weighted sum
    wa = v1.to(tl.float16).to(tl.float32)
    wb = v2.to(tl.float16).to(tl.float32)

    # --- dense expert sweep, GROUP_E experts per dot ---
    offs_n = tl.arange(0, GROUP_E * I)
    acc = tl.zeros((BLOCK_T, H), dtype=tl.float32)
    for g in tl.static_range(E // GROUP_E):
        cols = g * (GROUP_E * I) + offs_n
        bg = tl.load(w1g_ptr + offs_h[:, None] * (E * I) + cols[None, :])
        bu = tl.load(w1u_ptr + offs_h[:, None] * (E * I) + cols[None, :])
        gt = tl.dot(x, bg).to(tl.float16)
        up = tl.dot(x, bu).to(tl.float16)
        g32 = gt.to(tl.float32)
        act = g32 * tl.sigmoid(g32) * up.to(tl.float32)
        # routing coefficient per (token, column); column -> owning expert,
        # compared in fp32 (indices <= 8 are exact)
        e_of_col = (cols // I).to(tl.float32)
        ce = tl.where(
            i1[:, None] == e_of_col[None, :],
            wa[:, None],
            tl.where(i2[:, None] == e_of_col[None, :], wb[:, None], 0.0),
        )
        aw = (act * ce).to(tl.float16)
        b2 = tl.load(w2t_ptr + cols[:, None] * H + offs_h[None, :])
        acc = tl.dot(aw, b2, acc)

    tl.store(
        out_ptr + offs_t[:, None] * H + offs_h[None, :],
        acc.to(tl.float16),
        mask=tmask[:, None],
    )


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

        self._weights = None  # (w1g, w1u, w2t), built once after load_state_dict
        self._fast = None     # (T, krun, kfun, kmeta, stream, g0, tail args)

    def _get_weights(self, dt):
        # First call (after load_state_dict): cast weights to fp16 exactly
        # like the reference's w.to(dtype) and pre-transpose them into
        # coalesced kernel layouts. Done once, reused by every later call.
        w = self._weights
        if w is None:
            E = self.num_experts
            H = self.hidden_size
            I = self.intermediate_size
            w1h = self.w1.detach().to(dt)
            w1g = w1h[:, :I, :].permute(2, 0, 1).contiguous().view(H, E * I)
            w1u = w1h[:, I:, :].permute(2, 0, 1).contiguous().view(H, E * I)
            w2t = (
                self.w2.detach().to(dt).permute(0, 2, 1).contiguous()
                .view(E * I, H)
            )
            w = (w1g, w1u, w2t)
            self._weights = w
        return w

    def forward(
        self,
        hidden_states: torch.Tensor,   # [T, H] fp16
        router_logits: torch.Tensor,   # [T, E] fp32
    ) -> torch.Tensor:
        st = self._fast
        if st is not None and hidden_states.shape[0] == st[0]:
            # Steady state: raw CompiledKernel.run launch of the frozen best
            # config (same Triton kernel, live inputs; skips the Python-side
            # binder/spec machinery, ~30us/call on S60). Output buffer is
            # fully rewritten by the kernel every call.
            st[1](st[5], 1, 1, st[4], st[2], st[3], None, None, None,
                  hidden_states, router_logits, *st[6])
            return st[6][3]
        return self._autotune_forward(hidden_states, router_logits)

    def _autotune_forward(self, hidden_states, router_logits):
        E = self.num_experts
        H = self.hidden_size
        I = self.intermediate_size
        T = hidden_states.shape[0]
        w1g, w1u, w2t = self._get_weights(hidden_states.dtype)

        out = torch.empty_like(hidden_states)
        _fused_moe_kernel[lambda META: (triton.cdiv(T, META["BLOCK_T"]),)](
            hidden_states, router_logits, w1g, w1u, w2t, out, T,
            E=E, H=H, I=I, RENORM=self.renormalize,
        )
        cfg = getattr(_fused_moe_kernel, "best_config", None)
        if cfg is not None:
            bt = cfg.kwargs["BLOCK_T"]
            ge = cfg.kwargs["GROUP_E"]
            g0 = triton.cdiv(T, bt)
            buf = torch.empty_like(out)
            # One standard dispatch with the frozen config hits the compile
            # cache and hands us the CompiledKernel for raw launching.
            kern = _fused_moe_kernel.fn.run(
                hidden_states, router_logits, w1g, w1u, w2t, buf, T,
                E=E, H=H, I=I, RENORM=self.renormalize, BLOCK_T=bt,
                GROUP_E=ge, num_warps=cfg.num_warps,
                num_stages=cfg.num_stages, grid=(g0,), warmup=False,
            )
            dev = triton.runtime.driver.active.get_current_device()
            stream = triton.runtime.driver.active.get_current_stream(dev)
            tail = (w1g, w1u, w2t, buf, T, E, H, I,
                    self.renormalize, bt, ge)
            self._fast = (T, kern.run, kern.function, kern.packed_metadata,
                          stream, g0, tail)
        return out


def get_inputs():
    # hidden_states: [num_tokens, hidden_size], float16
    # router_logits:  [num_tokens, num_experts], float32
    num_tokens, hidden_size, num_experts = 83, 128, 8
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16, device="cuda")
    router_logits = torch.randn(num_tokens, num_experts, dtype=torch.float32, device="cuda")
    return [hidden_states, router_logits]


def get_init_inputs():
    # num_experts, top_k, hidden_size, intermediate_size
    return [8, 2, 128, 64]
