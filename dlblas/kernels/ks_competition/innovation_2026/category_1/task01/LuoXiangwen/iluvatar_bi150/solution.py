import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.runtime.driver as _drv

@triton.jit
def _grouped_topk_kernel(
    gating_ptr,
    out_w_ptr,
    out_ids_ptr,
    E: tl.constexpr,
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
    masked2d = tl.where(keep, scores2d, NEG_INF)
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
        self._ck = None
        self._stream = None
        self._out_w = None
        self._out_ids = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_token = gating_output.shape[0]
        grid = (num_token,)

        if self._out_w is None or self._out_w.shape[0] != num_token:
            self._out_w = torch.empty((num_token, self.topk), dtype=torch.float32, device=gating_output.device)
            self._out_ids = torch.empty((num_token, self.topk), dtype=torch.int32, device=gating_output.device)
        out_w = self._out_w
        out_ids = self._out_ids

        if self._ck is None:
            num_experts = gating_output.shape[1]
            epg_actual = num_experts // self.num_expert_group
            epg = triton.next_power_of_2(epg_actual)
            block_e = self.num_expert_group * epg
            num_warps = 1
            compiled = _grouped_topk_kernel.warmup(
                gating_output, out_w, out_ids,
                E=num_experts,
                USE_SIGMOID=1 if self.scoring_func == "sigmoid" else 0,
                N_GROUP=self.num_expert_group,
                EPG=epg,
                TOPK_GROUP=self.topk_group,
                TOPK=self.topk,
                BLOCK_E=block_e,
                RENORM=1 if self.renormalize else 0,
                SCALE=float(self.routed_scaling_factor),
                num_warps=num_warps,
                grid=grid,
            )
            dev = _drv.active.get_current_device()
            self._stream = _drv.active.get_current_stream(dev)
            self._ck = compiled

        compiled = self._ck
        stream = self._stream
        nc = [gating_output, out_w, out_ids]
        md = compiled.launch_metadata(grid, stream, *nc)
        compiled.run(grid[0], 1, 1, stream, compiled.function,
                     compiled.packed_metadata, md,
                     compiled.launch_enter_hook, compiled.launch_exit_hook, *nc)
        return out_w, out_ids

class ModelNew(Model):
    pass

def get_inputs():
    num_tokens, hidden_size, num_experts = 83, 7168, 256
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16, device=device)
    gating_output = torch.randn(num_tokens, num_experts, dtype=torch.float32, device=device)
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
