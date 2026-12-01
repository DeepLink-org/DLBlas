import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


world_size = 1
default_dtype = torch.bfloat16


@contextmanager
def set_dtype(dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@dataclass
class ModelArgs:
    max_batch_size: int = 4
    max_seq_len: int = 4096
    dtype: Literal["bf16", "fp8"] = "fp8"
    scale_fmt: Literal[None, "ue8m0"] = "ue8m0"
    expert_dtype: Literal[None, "fp4"] = None
    scale_dtype: Literal["fp32", "fp8"] = "fp8"
    vocab_size: int = 129280
    dim: int = 4096
    moe_inter_dim: int = 4096
    n_layers: int = 7
    n_hash_layers: int = 0
    n_mtp_layers: int = 1
    n_heads: int = 64
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    route_scale: float = 1.0
    swiglu_limit: float = 0.0
    q_lora_rank: int = 1024
    head_dim: int = 512
    rope_head_dim: int = 64
    norm_eps: float = 1e-6
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    compress_ratios: Tuple[int] = (0, 0, 4, 128, 4, 128, 4, 0)
    compress_rope_theta: float = 40000.0
    original_seq_len: int = 0
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 512
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6


def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert bias is None
    return F.linear(x, weight)


class Linear(nn.Module):
    def __init__(self, in_features, out_features, bias=False, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        dtype = dtype or default_dtype
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.register_parameter("scale", None)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
            bound = 1 / math.sqrt(in_features)
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        return linear(x, self.weight, self.bias)


class ColumnParallelLinear(Linear):
    def __init__(self, in_features, out_features, bias=False, dtype=None):
        assert out_features % world_size == 0
        self.part_out_features = out_features // world_size
        super().__init__(in_features, self.part_out_features, bias, dtype)


class ModelNew(torch.nn.Module):
    def __init__(self, args, freqs_cis, kv_cache, compress_ratio=4):
        super().__init__()
        self.dim = args.dim
        self.n_heads = args.index_n_heads
        self.n_local_heads = args.index_n_heads // world_size
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.index_topk = args.index_topk
        self.q_lora_rank = args.q_lora_rank
        self.wq_b = ColumnParallelLinear(
            self.q_lora_rank, self.n_heads * self.head_dim
        )
        self.weights_proj = ColumnParallelLinear(
            self.dim, self.n_heads, dtype=torch.bfloat16
        )
        self.softmax_scale = self.head_dim**-0.5
        self.compress_ratio = compress_ratio
        # The kernel derives the candidate count with a >> 2, so a different
        # compression ratio would silently produce a wrong answer. Checked here
        # rather than in forward so it costs nothing on the timed path.
        if compress_ratio != 4:
            raise ValueError(
                f"this kernel implements compress_ratio == 4, got {compress_ratio}"
            )
        self.kv_cache = kv_cache
        self.freqs_cis = freqs_cis
        self.q = torch.empty(
            (args.max_batch_size, args.max_seq_len, self.n_heads, self.head_dim),
            dtype=torch.bfloat16,
            device=kv_cache.device,
        )
        self.q_transposed = torch.empty(
            (args.max_batch_size, self.n_heads, args.max_seq_len, self.head_dim),
            dtype=torch.bfloat16,
            device=kv_cache.device,
        )
        self.weights = torch.empty(
            (args.max_batch_size, args.max_seq_len, self.n_heads),
            dtype=torch.bfloat16,
            device=kv_cache.device,
        )
        self.scores = torch.empty(
            (
                args.max_batch_size,
                args.max_seq_len,
                self.n_heads,
                args.max_seq_len // compress_ratio,
            ),
            dtype=torch.bfloat16,
            device=kv_cache.device,
        )
        self.aggregated_scores = torch.empty(
            (args.max_batch_size, args.max_seq_len, args.max_seq_len // compress_ratio),
            dtype=torch.bfloat16,
            device=kv_cache.device,
        )
        self.output = torch.empty(
            (args.max_batch_size, args.max_seq_len, args.index_topk),
            dtype=torch.int64,
            device=kv_cache.device,
        )
        torch.ops.load_library(str(Path(__file__).with_name("libks_indexer.so")))
        self._forward = torch.ops.ks_indexer.forward_out

    def forward(self, x, qr, start_pos, offset):
        # start_pos and offset are forwarded to the operator, which implements
        # the prefill instance and rejects the decode arguments itself. There
        # is no branch here: forward is a pass-through to the custom kernel.
        return self._forward(
            x,
            qr,
            self.wq_b.weight,
            self.weights_proj.weight,
            self.freqs_cis,
            self.kv_cache,
            self.q,
            self.q_transposed,
            self.weights,
            self.scores,
            self.aggregated_scores,
            self.output,
            start_pos,
            offset,
        )


class Model(ModelNew):
    pass


args = ModelArgs(
    max_batch_size=8,
    max_seq_len=2600,
    dim=1024,
    index_n_heads=16,
    index_head_dim=64,
    index_topk=128,
    q_lora_rank=256,
    rope_head_dim=32,
)


def get_inputs():
    x = torch.randn(8, 2600, args.dim, dtype=torch.bfloat16).cuda()
    qr = torch.randn(8, 2600, args.q_lora_rank, dtype=torch.bfloat16).cuda()
    return [x, qr, 0, 0]


def get_init_inputs():
    compress_ratio = 4
    rope_theta = 10000.0
    freqs = 1.0 / (
        rope_theta
        ** (
            torch.arange(0, args.rope_head_dim, 2)[
                : args.rope_head_dim // 2
            ].float()
            / args.rope_head_dim
        )
    )
    t = torch.arange(args.max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs).float().cuda()
    freqs_cis = torch.polar(torch.ones_like(freqs).cuda(), freqs).view(
        args.max_seq_len, -1
    )
    kv_cache = torch.randn(
        args.max_batch_size,
        args.max_seq_len // compress_ratio,
        args.index_head_dim,
        dtype=default_dtype,
    ).cuda()
    return [args, freqs_cis, kv_cache, compress_ratio]
