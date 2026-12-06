import os
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """Indexer via custom AscendC kernels (indexer_v1).

    Device pipeline (no PyTorch fallback): q_lin matmul -> RoPE ->
    weights matmul + 1/32 scale -> einsum scores -> relu*w reduce + causal
    mask -> topk + post-mask -> int64 indices. All dispatched to
    torch.ops.npu.indexer_v1 implemented by libindexer.so.
    """

    def __init__(self, args, freqs_cis, kv_cache, compress_ratio=4):
        super().__init__()
        self.dim = args.dim
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.index_topk = args.index_topk
        self.q_lora_rank = args.q_lora_rank
        self.compress_ratio = compress_ratio
        # Same params / init order as the reference (wq_b first, then weights_proj)
        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim,
                              bias=False, dtype=torch.bfloat16)
        self.weights_proj = nn.Linear(self.dim, self.n_heads,
                                      bias=False, dtype=torch.bfloat16)
        self.kv_cache = kv_cache
        self.freqs_cis = freqs_cis
        self._freqs_float = freqs_cis.view(torch.float32)
        torch.ops.load_library(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            "libindexer.so"))
        self.register_buffer(
            "_indexer_out", torch.empty(8, 2600, 128, dtype=torch.int64),
            persistent=False,
        )

    def forward(self, x, qr, start_pos, offset):
        bsz, seqlen, _ = x.size()
        if start_pos == 0 and seqlen == self._freqs_float.size(0):
            freqs = self._freqs_float
        else:
            freqs = self._freqs_float[start_pos:start_pos + seqlen]
        return torch.ops.npu.indexer_v1_out(
            x, qr, freqs, self.kv_cache, self.wq_b.weight, self.weights_proj.weight,
            self._indexer_out, start_pos, offset)


def get_inputs():
    batch_size = 8
    seq_len = 2600
    x = torch.randn(batch_size, seq_len, 1024, dtype=torch.bfloat16).npu()
    qr = torch.randn(batch_size, seq_len, 256, dtype=torch.bfloat16).npu()
    start_pos = 0
    offset = 0
    return [x, qr, start_pos, offset]


def get_init_inputs():
    compress_ratio = 4
    max_seq_len = 2600
    rope_theta = 10000.0
    args = ModelArgs(dim=1024, index_n_heads=16, index_head_dim=64,
                     index_topk=128, q_lora_rank=256, rope_head_dim=32,
                     max_batch_size=8, max_seq_len=2600)
    freqs = 1.0 / (rope_theta ** (torch.arange(0, args.rope_head_dim, 2)[
        :args.rope_head_dim // 2].float() / args.rope_head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs).float().npu()
    freqs_cis = torch.polar(torch.ones_like(freqs).npu(), freqs).view(max_seq_len, -1)
    kv_cache = torch.randn(args.max_batch_size, max_seq_len // compress_ratio,
                           args.index_head_dim, dtype=torch.bfloat16).npu()
    return [args, freqs_cis, kv_cache, compress_ratio]


from dataclasses import dataclass


@dataclass
class ModelArgs:
    """Model hyperparameters (indexer-relevant subset)."""
    max_batch_size: int = 8
    max_seq_len: int = 2600
    dim: int = 1024
    n_heads: int = 64
    n_routed_experts: int = 8
    n_activated_experts: int = 2
    q_lora_rank: int = 1024
    head_dim: int = 512
    rope_head_dim: int = 64
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 512
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
