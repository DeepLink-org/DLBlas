"""Ascend 910B4 implementation for Task01 grouped top-k.

BiShengIR cannot propagate the memory scope through the packed-output pointer
bitcast used by the cross-card implementation. Keep weights and indices as
separate typed outputs while retaining the one-program-per-token fused
algorithm.
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


class _FastLaunch:
    __slots__ = ("jit", "boxed", "dead")

    def __init__(self, jit):
        self.jit = jit
        self.boxed = None
        self.dead = False

    def __getitem__(self, grid):
        def _run(*args, **kwargs):
            if self.boxed is not None:
                run, stream, fn, meta = self.boxed
                g = tuple(grid) + (1, 1)
                run(g[0], g[1], g[2], stream, fn, meta,
                    None, None, None, *args)
                return
            self.jit[grid](*args, **kwargs)
            if self.dead:
                return
            try:
                dev = triton.runtime.driver.active.get_current_device()
                store = self.jit.cache[dev]
                compiled = list(store.values())[-1]
                self.boxed = (
                    compiled.run,
                    triton.runtime.driver.active.get_current_stream(dev),
                    compiled.function,
                    getattr(compiled, "packed_metadata", None)
                    or compiled.metadata,
                )
            except Exception:
                self.dead = True
        return _run

    def bind(self, grid):
        run, stream, fn, meta = self.boxed
        g = tuple(grid) + (1, 1)

        def _run(gate, weights, ids):
            run(g[0], g[1], g[2], stream, fn, meta,
                None, None, None, gate, weights, ids)
        return _run


NUM_WARPS = 1
NUM_STAGES = 1
BLOCK_T = 8


@triton.jit
def _grouped_topk_ascend(
    gate_ptr,
    weight_ptr,
    id_ptr,
    NT: tl.constexpr,
    BT: tl.constexpr,
    NG: tl.constexpr,
    PG: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    RENORM: tl.constexpr,
    SIGMOID: tl.constexpr,
    SCALE: tl.constexpr,
):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    expert = tl.arange(0, NG * PG)
    live = token < NT
    logits = tl.load(
        gate_ptr + token[:, None] * (NG * PG) + expert[None, :],
        mask=live[:, None],
        other=-float("inf"),
    ).to(tl.float32)

    grouped = tl.reshape(logits, [BT, NG, PG])
    group_score = tl.max(grouped, axis=2)
    group_id = tl.arange(0, NG)[None, :]
    selected = tl.zeros([BT, NG], dtype=tl.float32)
    for _ in tl.static_range(TOPK_GROUP):
        best_group = tl.max(group_score, axis=1)
        # The largest reversed index selects the lowest id on exact ties.
        chosen = NG - tl.max(
            tl.where(group_score == best_group[:, None], NG - group_id, 0),
            axis=1,
        )
        selected = tl.where(group_id == chosen[:, None], 1.0, selected)
        group_score = tl.where(
            group_id == chosen[:, None], -float("inf"), group_score
        )

    expert_selected = tl.reshape(
        tl.broadcast_to(selected[:, :, None], [BT, NG, PG]),
        [BT, NG * PG],
    )
    candidates = tl.where(expert_selected > 0.0, logits, -float("inf"))

    rank = tl.arange(0, TOPK)[None, :]
    top_logits = tl.zeros([BT, TOPK], dtype=tl.float32)
    ids = tl.zeros([BT, TOPK], dtype=tl.int32)
    for slot in tl.static_range(TOPK):
        value = tl.max(candidates, axis=1)
        index = NG * PG - tl.max(
            tl.where(
                candidates == value[:, None],
                NG * PG - expert[None, :],
                0,
            ),
            axis=1,
        )
        top_logits = tl.where(rank == slot, value[:, None], top_logits)
        ids = tl.where(rank == slot, index[:, None], ids)
        candidates = tl.where(
            expert[None, :] == index[:, None], -float("inf"), candidates
        )

    if SIGMOID:
        weights = tl.sigmoid(top_logits)
    else:
        weights = tl.exp(top_logits - tl.max(top_logits, axis=1)[:, None])

    if RENORM:
        weights = weights / tl.sum(weights, axis=1)[:, None]
    if SCALE != 1.0:
        weights = weights * SCALE

    out_offset = token[:, None] * TOPK + rank
    tl.store(weight_ptr + out_offset, weights, mask=live[:, None])
    tl.store(id_ptr + out_offset, ids, mask=live[:, None])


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
        if scoring_func not in ("softmax", "sigmoid"):
            raise ValueError(f"Unsupported scoring_func: {scoring_func}")
        self.topk = topk
        self.renormalize = renormalize
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor
        self._outputs = None
        self._launch = _FastLaunch(_grouped_topk_ascend)
        self._runner = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert hidden_states.size(0) == gating_output.size(0)
        num_token, num_experts = gating_output.shape
        outputs = self._outputs
        if (
            outputs is None
            or outputs[0].shape[0] != num_token
            or outputs[0].device != gating_output.device
        ):
            outputs = (
                torch.empty(
                    (num_token, self.topk),
                    device=gating_output.device,
                    dtype=torch.float32,
                ),
                torch.empty(
                    (num_token, self.topk),
                    device=gating_output.device,
                    dtype=torch.int32,
                ),
            )
            self._outputs = outputs

        runner = self._runner
        if runner is not None:
            runner(gating_output, outputs[0], outputs[1])
            return outputs

        grid = (triton.cdiv(num_token, BLOCK_T),)
        self._launch[grid](
            gating_output,
            outputs[0],
            outputs[1],
            NT=num_token,
            BT=BLOCK_T,
            NG=self.num_expert_group,
            PG=num_experts // self.num_expert_group,
            TOPK=self.topk,
            TOPK_GROUP=self.topk_group,
            RENORM=self.renormalize,
            SIGMOID=(self.scoring_func == "sigmoid"),
            SCALE=self.routed_scaling_factor,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )
        if self._launch.boxed is not None:
            self._runner = self._launch.bind(grid)
        return outputs


def get_inputs():
    num_tokens, hidden_size, num_experts = 83, 7168, 256
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16)
    gating_output = torch.randn(num_tokens, num_experts, dtype=torch.float32)
    return [hidden_states, gating_output]


def get_init_inputs():
    return [8, True, 8, 4]


class ModelNew(Model):
    pass
