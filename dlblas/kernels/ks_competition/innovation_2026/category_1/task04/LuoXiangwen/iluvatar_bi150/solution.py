import torch
import torch.nn as nn
import torch.nn.functional as F

import triton
import triton.language as tl


@triton.jit
def varlen_pool_relu_log1p_kernel(
    x_ptr,
    starts_ptr,
    ends_ptr,
    out_ptr,
    V,
    TOTAL,
    BLOCK_N: tl.constexpr,
    IS_MAX: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)

    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_col = cols < V

    start = tl.load(starts_ptr + pid_s)
    end = tl.load(ends_ptr + pid_s)

    if IS_MAX == 1:
        acc = tl.full([BLOCK_N], -float("inf"), dtype=tl.float32)
    else:
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    base_ptr = x_ptr + start * V + cols

    row = start
    if IS_MAX == 1:
        while row + 1 < end:
            x0 = tl.load(base_ptr, mask=mask_col, other=-float("inf"))
            x1 = tl.load(base_ptr + V, mask=mask_col, other=-float("inf"))
            acc = tl.maximum(acc, x0)
            acc = tl.maximum(acc, x1)
            base_ptr += 2 * V
            row += 2
        if row < end:
            xi = tl.load(base_ptr, mask=mask_col, other=-float("inf"))
            acc = tl.maximum(acc, xi)
        acc = tl.maximum(acc, 0.0)
        acc = tl.log(acc + 1.0)
    else:
        while row + 1 < end:
            x0 = tl.load(base_ptr, mask=mask_col, other=0.0)
            x0 = tl.maximum(x0, 0.0)
            x0 = tl.log(x0 + 1.0)
            x1 = tl.load(base_ptr + V, mask=mask_col, other=0.0)
            x1 = tl.maximum(x1, 0.0)
            x1 = tl.log(x1 + 1.0)
            acc = acc + x0 + x1
            base_ptr += 2 * V
            row += 2
        if row < end:
            xi = tl.load(base_ptr, mask=mask_col, other=0.0)
            xi = tl.maximum(xi, 0.0)
            xi = tl.log(xi + 1.0)
            acc = acc + xi

    out_base = pid_s * V + cols
    tl.store(out_ptr + out_base, acc, mask=mask_col)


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

    def forward(self, hidden_states: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        hs = self.dense(hidden_states)
        hs = self.act(hs)
        hs = self.layer_norm(hs)
        x = self.decoder(hs)

        total = x.shape[0]
        num_seqs = seq_lens.shape[0]
        device = x.device
        dtype = x.dtype

        sl = seq_lens.to(device=device, dtype=torch.int32)
        cum = torch.cumsum(sl, dim=0)
        starts = torch.cat([torch.zeros(1, device=device, dtype=torch.int32), cum[:-1]], dim=0)
        ends = cum

        V = x.shape[1]
        BLOCK_N = 256
        grid = (triton.cdiv(V, BLOCK_N), num_seqs)
        pooled = torch.empty((num_seqs, V), device=device, dtype=dtype)
        IS_MAX = 1 if self.pooling == "max" else 0
        varlen_pool_relu_log1p_kernel[grid](
            x, starts, ends, pooled,
            V, total,
            BLOCK_N=BLOCK_N,
            IS_MAX=IS_MAX,
            num_warps=4,
            num_stages=2,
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
