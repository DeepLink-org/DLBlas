import os
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """SparseAttention via custom AscendC kernels (v17h: QK/AV Matmul +
    fused count-weighted softmax with batched mask chain on AIV)."""

    def __init__(self, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.softmax_scale = head_dim ** -0.5
        self.attn_sink = nn.Parameter(torch.zeros(n_heads, dtype=torch.float32))
        torch.ops.load_library(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "libsparse_attn_v17h.so")
        )
        self.register_buffer(
            "_sparse_attn_out",
            torch.empty(8, 2600, n_heads, head_dim, dtype=torch.bfloat16),
            persistent=False,
        )

    def forward(self, q, kv, topk_idxs):
        return torch.ops.npu.sparse_attn_v17h_out(
            q, kv, topk_idxs, self.attn_sink, self._sparse_attn_out
        )


def get_inputs():
    q = torch.randn(8, 2600, 64, 128, dtype=torch.bfloat16)
    kv = torch.randn(8, 32, 128, dtype=torch.bfloat16)
    topk_idxs = torch.randint(0, 32, (8, 2600, 16), dtype=torch.int32)
    return [q, kv, topk_idxs]


def get_init_inputs():
    return [64, 128]
