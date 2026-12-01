import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.runtime import driver

@triton.jit
def _grouped_topk_kernel(
    gating_ptr,
    out_w_ptr,
    out_ids_ptr,
    E,
    USE_SIGMOID: tl.constexpr,
    N_GROUP: tl.constexpr,
    EPG: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr,
    RENORM: tl.constexpr,
    SCALE: tl.constexpr,
):
    NEG_INF: tl.constexpr = -1e20

    tok = tl.program_id(0)
    cols = tl.arange(0, BLOCK_E)
    in_range = cols < E

    x = tl.load(gating_ptr + tok * E + cols, mask=in_range, other=NEG_INF).to(tl.float32)

    if USE_SIGMOID:
        scores = tl.sigmoid(x)
    else:
        xmax = tl.max(x, axis=0)
        e = tl.exp(x - xmax)
        denom = tl.sum(e, axis=0)
        scores = e / denom

    scores2d = tl.reshape(scores, (N_GROUP, EPG))
    group_scores = tl.max(scores2d, axis=1)

    g_work = group_scores
    g_ids = tl.arange(0, N_GROUP)
    sel = tl.zeros((N_GROUP,), dtype=tl.int32)
    for _ in tl.static_range(TOPK_GROUP):
        g = tl.argmax(g_work, axis=0)
        hit = (g_ids == g).to(tl.int32)
        sel = sel | hit
        g_work = tl.where(hit != 0, NEG_INF, g_work)

    keep = tl.reshape(sel, (N_GROUP, 1))
    masked2d = tl.where(keep != 0, scores2d, NEG_INF)
    masked = tl.reshape(masked2d, (BLOCK_E,))
    masked = tl.where(in_range, masked, NEG_INF)

    work = masked
    k_ids = tl.arange(0, TOPK)
    weights = tl.zeros((TOPK,), dtype=tl.float32)
    ids = tl.zeros((TOPK,), dtype=tl.int32)
    for k in tl.static_range(TOPK):
        i = tl.argmax(work, axis=0)
        val = tl.max(work, axis=0)
        ihit = cols == i
        work = tl.where(ihit, NEG_INF, work)
        khit = k_ids == k
        weights = tl.where(khit, val, weights)
        ids = tl.where(khit, i.to(tl.int32), ids)

    if RENORM:
        wsum = tl.sum(weights, axis=0)
        wsum = tl.maximum(wsum, 1e-12)
        weights = weights / wsum
    if SCALE != 1.0:
        weights = weights * SCALE

    tl.store(out_w_ptr + tok * TOPK + k_ids, weights)
    tl.store(out_ids_ptr + tok * TOPK + k_ids, ids)


class Model(nn.Module):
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
        self._use_sigmoid = 1 if scoring_func == "sigmoid" else 0
        self._renorm = 1 if renormalize else 0
        self._scale = float(routed_scaling_factor)
        self._kernel = None
        self._out_w = None
        self._out_ids = None
        self._E = 0
        self._g0 = 0
        self._grid3 = (0, 1, 1)
        self._gp = 0
        self._h0 = 0
        self._stream = None
        self._enter = None
        self._exit = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kernel = self._kernel
        T = gating_output.shape[0]
        E = gating_output.shape[1]
        if (
            kernel is not None
            and self._E == E
            and self._g0 == T
            and self._gp == gating_output.data_ptr()
            and self._h0 == hidden_states.shape[0]
        ):
            ow = self._out_w
            oid = self._out_ids
            ncv = (gating_output, ow, oid, self._E)
            stream = self._stream
            lm = self._klm(self._grid3, stream, *ncv)
            self._krun(
                self._g0, 1, 1, stream,
                self._kfn, self._kmeta, lm,
                self._enter, self._exit, *ncv,
            )
            return ow, oid

        epg = triton.next_power_of_2(E // self.num_expert_group)
        block_e = self.num_expert_group * epg
        if block_e >= 1024:
            nw = 8
        elif block_e >= 256:
            nw = 4
        else:
            nw = 2
        out_w = torch.empty((T, self.topk), dtype=torch.float32, device=gating_output.device)
        out_ids = torch.empty((T, self.topk), dtype=torch.int32, device=gating_output.device)
        _grouped_topk_kernel[(T,)](
            gating_output,
            out_w,
            out_ids,
            E,
            USE_SIGMOID=self._use_sigmoid,
            N_GROUP=self.num_expert_group,
            EPG=epg,
            TOPK_GROUP=self.topk_group,
            TOPK=self.topk,
            BLOCK_E=block_e,
            RENORM=self._renorm,
            SCALE=self._scale,
            num_warps=nw,
        )
        self._out_w = out_w
        self._out_ids = out_ids
        self._E = E
        self._g0 = T
        self._grid3 = (T, 1, 1)
        self._gp = gating_output.data_ptr()
        self._h0 = hidden_states.shape[0]
        dev = driver.active.get_current_device()
        kernel = list(_grouped_topk_kernel.cache[dev].values())[-1]
        self._kernel = kernel
        self._stream = driver.active.get_current_stream(dev)
        ck = type(kernel)
        self._enter = ck.launch_enter_hook
        self._exit = ck.launch_exit_hook
        self._krun = kernel.run
        self._klm = kernel.launch_metadata
        self._kfn = kernel.function
        self._kmeta = kernel.packed_metadata
        return out_w, out_ids


class ModelNew(Model):
    pass


def get_inputs():
    num_tokens, hidden_size, num_experts = 83, 7168, 256
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16, device="npu")
    gating_output = torch.randn(num_tokens, num_experts, dtype=torch.float32, device="npu")
    return [hidden_states, gating_output]


def get_init_inputs():
    return [8, True, 8, 4]


if __name__ == "__main__":
    torch.manual_seed(42)
    init_inputs = get_init_inputs()
    model = Model(*init_inputs).eval()
    inputs = get_inputs()
    with torch.no_grad():
        topk_weights, topk_ids = model(*inputs)
    print(topk_weights.shape)
    print(topk_ids.shape)
