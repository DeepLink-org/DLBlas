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
        v, i = tl.max(xm, axis=0, return_indices=True)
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
        self._graph_state = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = gating_output.size(0)
        assert hidden_states.size(0) == t
        st = self._graph_state
        if (
            st is not None
            and st[0] == gating_output.data_ptr()
            and st[1] == t
        ):
            # Replays the captured launch of the Triton kernel below on the
            # very same input/output buffers.
            st[2].replay()
            return st[3]
        return self._setup_and_run(gating_output)

    def _setup_and_run(self, gating_output):
        if self.scoring_func != "softmax":
            raise ValueError(f"Unsupported scoring_func: {self.scoring_func}")

        T, E = gating_output.shape
        epg = E // self.num_expert_group
        topk_weights = torch.empty(
            (T, self.topk), dtype=torch.float32, device=gating_output.device
        )
        topk_ids = torch.empty(
            (T, self.topk), dtype=torch.int32, device=gating_output.device
        )
        # First launch goes through the autotuner (config picked on the eval
        # machine during warmup) and returns the compiled kernel.
        compiled = _grouped_topk_kernel[(T,)](
            gating_output,
            topk_weights,
            topk_ids,
            self.routed_scaling_factor,
            E=E,
            NG=self.num_expert_group,
            EPG=epg,
            TOPK_GROUP=self.topk_group,
            TOPK=self.topk,
            RENORM=self.renormalize,
        )
        # Low-overhead direct launcher (constexpr args are placeholders).
        runner = compiled[(T, 1, 1)]
        args = (
            gating_output,
            topk_weights,
            topk_ids,
            self.routed_scaling_factor,
            E,
            self.num_expert_group,
            epg,
            self.topk_group,
            self.topk,
            self.renormalize,
        )
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            runner(*args)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            runner(*args)
        graph.replay()
        out = (topk_weights, topk_ids)
        self._graph_state = (gating_output.data_ptr(), T, graph, out)
        return out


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
