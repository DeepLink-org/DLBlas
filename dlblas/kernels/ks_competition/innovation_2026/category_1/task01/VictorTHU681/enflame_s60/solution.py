"""Task01 GroupedTopk — 燧原 S60 变体（基于 impl30，eager、无 graph、无侧流）。

与 impl30 的差异（配方来自 notes/s60_findings.md 三点五节，task02 已实证）：
- 稳态从标准 JITFunction 分发换成 CompiledKernel.run 裸 launch
  （GcuLauncher 与上游 3.6 launcher 调用约定一致，实测省 ~25-30μs/调用）；
- autotune 空间维持 4 个 num_warps 档位；本 kernel 含 argmax/max 归约，
  nw=1 在 S60 有静默算错前科（task10 形态），全部 4 档已在真机逐配置
  数值审计通过（probe_wave2_audit.py）后保留。
kernel 算法本体（每 token 一 program、softmax 单调性免 softmax 选择）
与 ModelNew 语义不变。
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=1),
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["E", "TOPK", "RENORM"],
)
@triton.jit
def _grouped_topk_kernel(
    gating_ptr,
    weights_ptr,
    ids_ptr,
    scaling,
    E: tl.constexpr,
    NG: tl.constexpr,
    EPG: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    TOPK: tl.constexpr,
    RENORM: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, E)
    x = tl.load(gating_ptr + pid * E + offs)

    # Softmax is monotonic, so all top-k selection runs on raw logits.
    x2 = tl.reshape(x, (NG, EPG))
    gmax = tl.max(x2, axis=1)

    garange = tl.arange(0, NG)
    gsel = tl.zeros((NG,), dtype=tl.int1)
    for _ in tl.static_range(TOPK_GROUP):
        gi = tl.argmax(gmax, axis=0)
        gsel = gsel | (garange == gi)
        gmax = tl.where(garange == gi, float("-inf"), gmax)

    xm = tl.reshape(tl.where(gsel[:, None], x2, float("-inf")), (E,))

    karange = tl.arange(0, TOPK)
    vals = tl.zeros((TOPK,), dtype=tl.float32)
    idxs = tl.zeros((TOPK,), dtype=tl.int32)
    for k in tl.static_range(TOPK):
        # Two reductions instead of tl.max(return_indices=True): identical
        # leftmost tie-break semantics, works on vendor forks.
        v = tl.max(xm, axis=0)
        i = tl.argmax(xm, axis=0)
        vals = tl.where(karange == k, v, vals)
        idxs = tl.where(karange == k, i.to(tl.int32), idxs)
        xm = tl.where(offs == i, float("-inf"), xm)

    if RENORM:
        # Global softmax denominator cancels: weights are the softmax of
        # just the TOPK selected logits.
        e = tl.exp(vals - tl.max(vals, axis=0))
        w = e / tl.sum(e, axis=0)
    else:
        m = tl.max(x, axis=0)
        z = tl.sum(tl.exp(x - m), axis=0)
        w = tl.exp(vals - m) / z
    w = w * scaling

    tl.store(weights_ptr + pid * TOPK + karange, w)
    tl.store(ids_ptr + pid * TOPK + karange, idxs)


class ModelNew(nn.Module):
    def __init__(
        self,
        topk: int,
        renormalize: bool,
        num_expert_group: int,
        topk_group: int,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
    ):
        super().__init__()
        self.topk = topk
        self.renormalize = renormalize
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor
        # (T, krun, kfun, kmeta, stream, tail args, outs)
        self._fast = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        st = self._fast
        if st is not None and st[0] == gating_output.shape[0]:
            # Steady state: raw CompiledKernel.run of the frozen best config
            # (same Triton kernel, live gating input; skips the Python-side
            # binder/spec machinery). Output buffers are fully rewritten by
            # the kernel every call.
            st[1](st[0], 1, 1, st[4], st[2], st[3], None, None, None,
                  gating_output, *st[5])
            return st[6]
        return self._autotune_forward(hidden_states, gating_output)

    def _autotune_forward(self, hidden_states, gating_output):
        if self.scoring_func != "softmax":
            raise ValueError(f"Unsupported scoring_func: {self.scoring_func}")
        t = gating_output.size(0)
        assert hidden_states.size(0) == t

        T, E = gating_output.shape
        ng = self.num_expert_group
        epg = E // ng
        topk_weights = torch.empty(
            (T, self.topk), dtype=torch.float32, device=gating_output.device
        )
        topk_ids = torch.empty(
            (T, self.topk), dtype=torch.int32, device=gating_output.device
        )
        _grouped_topk_kernel[(T,)](
            gating_output,
            topk_weights,
            topk_ids,
            self.routed_scaling_factor,
            E=E,
            NG=ng,
            EPG=epg,
            TOPK_GROUP=self.topk_group,
            TOPK=self.topk,
            RENORM=self.renormalize,
        )
        cfg = getattr(_grouped_topk_kernel, "best_config", None)
        if cfg is not None:
            # One standard dispatch with the frozen config hits the compile
            # cache and hands us the CompiledKernel for raw launching (it
            # rewrites the buffers with identical values, harmless).
            kern = _grouped_topk_kernel.fn.run(
                gating_output, topk_weights, topk_ids,
                self.routed_scaling_factor,
                E=E, NG=ng, EPG=epg, TOPK_GROUP=self.topk_group,
                TOPK=self.topk, RENORM=self.renormalize,
                num_warps=cfg.num_warps, num_stages=cfg.num_stages,
                grid=(T,), warmup=False,
            )
            dev = triton.runtime.driver.active.get_current_device()
            stream = triton.runtime.driver.active.get_current_stream(dev)
            tail = (topk_weights, topk_ids, self.routed_scaling_factor,
                    E, ng, epg, self.topk_group, self.topk, self.renormalize)
            self._fast = (T, kern.run, kern.function, kern.packed_metadata,
                          stream, tail, (topk_weights, topk_ids))
        return topk_weights, topk_ids


def get_inputs():
    # hidden_states: [num_tokens, hidden_size], float16 — only used for batch-size check
    # gating_output: [num_tokens, num_experts], float32
    num_tokens, hidden_size, num_experts = 83, 7168, 256
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16)
    gating_output = torch.randn(num_tokens, num_experts, dtype=torch.float32)
    return [hidden_states, gating_output]


def get_init_inputs():
    # topk=8, renormalize=True, num_expert_group=8, topk_group=4
    return [8, True, 8, 4]
