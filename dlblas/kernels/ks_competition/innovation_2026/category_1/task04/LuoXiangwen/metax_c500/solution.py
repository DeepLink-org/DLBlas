import torch
import torch.nn as nn
import torch.nn.functional as F

import triton
import triton.language as tl


@triton.jit
def seq_pool_kernel(
    x_ptr,
    starts_ptr,
    lens_ptr,
    y_ptr,
    stride_x_m,
    stride_x_n,
    stride_y_m,
    stride_y_n,
    vocab,
    pooling_max: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    off_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = off_n < vocab
    off_n = off_n.to(tl.int64)

    start = tl.load(starts_ptr + pid_m, mask=True).to(tl.int64)
    length = tl.load(lens_ptr + pid_m, mask=True).to(tl.int64)

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    if pooling_max:
        acc = tl.full([BLOCK_N], -float("inf"), dtype=tl.float32)

    base_ptrs = x_ptr + start * stride_x_m + off_n * stride_x_n

    neutral = -float("inf") if pooling_max else 0.0

    i = tl.zeros((), dtype=tl.int64)
    while (i + 3) < length:
        p0 = base_ptrs + i * stride_x_m
        v0 = tl.load(p0, mask=n_mask, other=neutral)
        v1 = tl.load(p0 + stride_x_m, mask=n_mask, other=neutral)
        v2 = tl.load(p0 + 2 * stride_x_m, mask=n_mask, other=neutral)
        v3 = tl.load(p0 + 3 * stride_x_m, mask=n_mask, other=neutral)
        if pooling_max:
            acc = tl.maximum(acc, v0)
            acc = tl.maximum(acc, v1)
            acc = tl.maximum(acc, v2)
            acc = tl.maximum(acc, v3)
        else:
            acc = acc + v0 + v1 + v2 + v3
        i += 4

    while i < length:
        p = base_ptrs + i * stride_x_m
        v = tl.load(p, mask=n_mask, other=neutral)
        if pooling_max:
            acc = tl.maximum(acc, v)
        else:
            acc = acc + v
        i += 1

    y_idx = pid_m * stride_y_m + off_n * stride_y_n
    tl.store(y_ptr + y_idx, acc, mask=n_mask)


class Model(nn.Module):
    def __init__(self, hidden_size: int = 768, vocab_size: int = 30522, pooling: str = "max"):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.decoder = nn.Linear(hidden_size, vocab_size, bias=True)
        self.pooling = pooling

    def forward(self, hidden_states: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        x = self.decoder(self.layer_norm(self.act(self.dense(hidden_states))))
        x = torch.log1p(F.relu(x))

        num_seqs = seq_lens.shape[0]
        device = x.device
        dtype = x.dtype

        sl = seq_lens.to(torch.int64)
        cum = torch.cumsum(sl, dim=0)
        starts = torch.cat(
            [torch.zeros(1, device=device, dtype=torch.int64), cum[:-1]], dim=0
        )
        x_c = x.contiguous()
        pooled = torch.empty((num_seqs, x_c.shape[1]), device=device, dtype=dtype)

        BLOCK_N = 512
        grid = (num_seqs, triton.cdiv(x_c.shape[1], BLOCK_N))
        pooling_max = 1 if self.pooling == "max" else 0

        seq_pool_kernel[grid](
            x_c,
            starts,
            sl,
            pooled,
            x_c.stride(0),
            x_c.stride(1),
            pooled.stride(0),
            pooled.stride(1),
            x_c.shape[1],
            pooling_max=pooling_max,
            BLOCK_N=BLOCK_N,
            num_warps=8,
            num_stages=3,
        )
        return pooled


class ModelNew(Model):
    pass


def get_inputs():
    seq_lens = torch.tensor([20, 25, 18, 20], dtype=torch.int32, device="cuda")
    hidden_states = torch.randn(83, 768, device="cuda")
    return [hidden_states, seq_lens]


def get_init_inputs():
    return [768, 30522, "max"]


if __name__ == "__main__":
    model = Model(*get_init_inputs()).cuda().eval()
    with torch.no_grad():
        out = model(*get_inputs())
    for o in out:
        print(o.shape)
