"""KernelSwift 平台生成实现，适配正式赛题的列表输出接口。"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_mlu
import triton
import triton.language as tl


# 平台评测器会调用 .cuda()，寒武纪环境需要将模型迁移到 MLU。
try:
    if not torch.cuda.is_available():
        def _cuda_redirect(self, device=None, *args, **kwargs):
            return self.mlu()
        nn.Module.cuda = _cuda_redirect
except Exception:
    pass


@triton.jit
def seg_reduce_kernel(
    x_ptr,
    offs_ptr,
    lens_ptr,
    out_ptr,
    V,
    stride_xm,
    stride_xv,
    stride_os,
    MAX_LEN: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_T: tl.constexpr,
    MODE: tl.constexpr,
):
    pid_v = tl.program_id(0)
    sid = tl.program_id(1)

    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = offs_v < V
    tl.multiple_of(offs_v, BLOCK_V)
    tl.max_contiguous(offs_v, BLOCK_V)

    seg_off = tl.load(offs_ptr + sid)
    seg_len = tl.load(lens_ptr + sid)

    if MODE == 0:
        acc = tl.full((BLOCK_V,), -float("inf"), dtype=tl.float32)
        other_val = -float("inf")
    else:
        acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        other_val = 0.0

    col_ptrs = offs_v * stride_xv
    for t0 in tl.static_range(0, MAX_LEN, BLOCK_T):
        rel_t = t0 + tl.arange(0, BLOCK_T)
        t_mask = rel_t < seg_len
        row_ptrs = (seg_off + rel_t) * stride_xm
        ptrs = x_ptr + row_ptrs[:, None] + col_ptrs[None, :]
        x_tile = tl.load(
            ptrs,
            mask=t_mask[:, None] & v_mask[None, :],
            other=other_val,
        )

        if MODE == 0:
            tile_max = tl.max(x_tile, axis=0)
            acc = tl.maximum(acc, tile_max)
        else:
            tile_sum = tl.sum(x_tile, axis=0)
            acc = acc + tile_sum

    tl.store(out_ptr + sid * stride_os + offs_v, acc, mask=v_mask)


class Model(nn.Module):
    def __init__(
        self,
        hidden_size: int = 768,
        vocab_size: int = 30522,
        pooling: str = "max",
    ):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.decoder = nn.Linear(hidden_size, vocab_size, bias=True)
        self.pooling = pooling

    def cuda(self, device=None, *args, **kwargs):
        return self.mlu()

    def forward(
        self, hidden_states: torch.Tensor, seq_lens: torch.Tensor
    ) -> list:
        y = self.layer_norm(self.act(self.dense(hidden_states)))
        x_raw = self.decoder(y)

        S = int(seq_lens.numel())
        _, V = x_raw.shape
        if S == 0:
            return []

        offsets = torch.zeros_like(seq_lens)
        if S > 1:
            offsets[1:] = torch.cumsum(seq_lens[:-1], dim=0)

        if self.pooling == "max":
            mode = 0
            x_in = x_raw.contiguous()
        else:
            mode = 1
            x_in = torch.log1p(F.relu(x_raw)).contiguous()

        lens_contig = seq_lens.contiguous()
        offsets_contig = offsets.contiguous()
        out = torch.empty((S, V), device=x_in.device, dtype=x_in.dtype)

        BLOCK_V = 256
        BLOCK_T = 32
        MAX_LEN = int(seq_lens.max().item()) if S > 0 else 0

        if MAX_LEN == 0:
            out.zero_()
            return [out[i] for i in range(S)]

        grid = (triton.cdiv(V, BLOCK_V), S)
        seg_reduce_kernel[grid](
            x_in,
            offsets_contig,
            lens_contig,
            out,
            V,
            x_in.stride(0),
            x_in.stride(1),
            out.stride(0),
            MAX_LEN=MAX_LEN,
            BLOCK_V=BLOCK_V,
            BLOCK_T=BLOCK_T,
            MODE=mode,
            num_warps=4,
            num_stages=2,
        )

        if self.pooling == "max":
            out = torch.log1p(F.relu(out))
        return [out[i] for i in range(S)]


def get_inputs():
    seq_lens = torch.tensor(
        [20, 25, 18, 20], dtype=torch.int32, device="mlu"
    )
    hidden_states = torch.randn(83, 768, device="mlu")
    return [hidden_states, seq_lens]


def get_init_inputs():
    return [768, 30522, "max"]


class ModelNew(Model):
    pass
