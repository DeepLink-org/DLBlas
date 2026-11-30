"""Task01 GroupedTopk — 昇腾 910B3 变体（triton-ascend 3.2 + NPUGraph）。

与 impl30 变体的差异：
- 删除 autotune：原 4 配置只差 num_warps（后端忽略）= 4 份重复编译，
  直接单配置 eager 分发；
- 输出缓冲按 T 复用 + 指针键控 NPUGraph capture+replay（kernel 只读
  gating_output，graph 按其 data_ptr 键控；JIT 分发 ~132us -> replay
  ~50us）。miss 路径真实 eager launch，capture 前侧流预热 3 次。
- tl.max + tl.argmax 两次归约（同 leftmost tie-break）保持不变。
kernel 算法本体与 ModelNew 语义不变。
"""

import torch
import torch_npu  # noqa: F401  (registers the npu backend)
import torch.nn as nn
import triton
import triton.language as tl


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
        # leftmost tie-break semantics.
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
        self._st = None       # (T, outs tuple, launch kwargs)
        self._graphs = {}
        # hot tuple: (gating_ptr, bound replay, outs)
        self._hot = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hot = self._hot
        if hot is not None and gating_output.data_ptr() == hot[0]:
            hot[1]()
            return hot[2]
        return self._miss(hidden_states, gating_output)

    def _miss(self, hidden_states, gating_output):
        if self.scoring_func != "softmax":
            raise ValueError(f"Unsupported scoring_func: {self.scoring_func}")
        assert hidden_states.size(0) == gating_output.size(0)
        T, E = gating_output.shape
        st = self._st
        if st is None or st[0] != T:
            outs = (
                torch.empty((T, self.topk), dtype=torch.float32,
                            device=gating_output.device),
                torch.empty((T, self.topk), dtype=torch.int32,
                            device=gating_output.device),
            )
            kwargs = dict(
                E=E, NG=self.num_expert_group, EPG=E // self.num_expert_group,
                TOPK_GROUP=self.topk_group, TOPK=self.topk,
                RENORM=self.renormalize,
            )
            st = (T, outs, kwargs)
            self._st = st
            self._graphs.clear()
            self._hot = None
        T, outs, kwargs = st

        def _launch():
            _grouped_topk_kernel[(T,)](
                gating_output, outs[0], outs[1],
                self.routed_scaling_factor, **kwargs)

        # Real eager launch producing this call's outputs (JIT compile lands
        # here, inside the untimed warmup).
        _launch()
        gkey = (gating_output.data_ptr(), T)
        g = self._graphs.get(gkey)
        if g is None and len(self._graphs) < 8:
            # torch_npu capture protocol: warm on a side stream, then record
            # (capture itself does not execute the kernel).
            s = torch.npu.Stream()
            s.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(s):
                for _ in range(3):
                    _launch()
            torch.npu.current_stream().wait_stream(s)
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                _launch()
            self._graphs[gkey] = g
        if g is not None:
            self._hot = (gkey[0], g.replay, outs)
        return outs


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
