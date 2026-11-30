import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _splade_pool_1seq_kernel(
    x_ptr,
    out_ptr,
    start_row,
    V,
    BLOCK_V: tl.constexpr,
    L: tl.constexpr,
    DO_MAX: tl.constexpr,
):
    pid_v = tl.program_id(0)
    cols = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    mask_cols = cols < V
    base = start_row * V + cols
    if DO_MAX:
        acc = tl.full([BLOCK_V], -float("inf"), dtype=tl.float32)
    else:
        acc = tl.zeros([BLOCK_V], dtype=tl.float32)
    for r in range(0, L):
        ptr = x_ptr + base + r * V
        val = tl.load(ptr, mask=mask_cols, other=0.0).to(tl.float32)
        val = tl.maximum(val, 0.0)
        val = tl.log(1.0 + val)
        if DO_MAX:
            acc = tl.maximum(acc, val)
        else:
            acc += val
    tl.store(out_ptr + cols, acc, mask=mask_cols)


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

    def _splade_pool_triton(self, x: torch.Tensor, seq_lens: torch.Tensor):
        B = seq_lens.numel()
        N, V = x.shape
        lens_i32 = seq_lens.to(torch.int32).contiguous()
        starts = torch.empty_like(lens_i32)
        if B > 0:
            starts[0] = 0
        if B > 1:
            starts[1:] = torch.cumsum(lens_i32, dim=0)[:-1]
        out = torch.empty((B, V), dtype=x.dtype, device=x.device)
        BLOCK_V = 128
        do_max = (self.pooling != "sum")
        for b in range(B):
            L = int(lens_i32[b].item())
            if L <= 0:
                if do_max:
                    out[b].fill_(-float("inf"))
                else:
                    out[b].zero_()
                continue
            start_row = int(starts[b].item())
            grid = (triton.cdiv(V, BLOCK_V),)
            _splade_pool_1seq_kernel[grid](
                x, out[b],
                start_row, V,
                BLOCK_V=BLOCK_V,
                L=L,
                DO_MAX=do_max,
                num_warps=4,
                num_stages=2,
            )
        return tuple(out[i] for i in range(B))

    def forward(self, hidden_states: torch.Tensor, seq_lens: torch.Tensor) -> tuple[torch.Tensor, ...]:
        dev = next(self.parameters()).device
        hidden_states = hidden_states.to(dev)
        seq_lens = seq_lens.to(dev)
        x = self.decoder(self.layer_norm(self.act(self.dense(hidden_states))))
        x = x.contiguous()
        return self._splade_pool_triton(x, seq_lens)


class ModelNew(Model):
    pass


def get_inputs():
    seq_lens = torch.tensor([20, 25, 18, 20], dtype=torch.int32)
    hidden_states = torch.randn(83, 768)
    return [hidden_states, seq_lens]


def get_init_inputs():
    return [768, 30522, "max"]


if __name__ == "__main__":
    model = Model(*get_init_inputs())
    inputs = get_inputs()
    if torch.cuda.is_available():
        model = model.cuda()
        inputs = [t.cuda() for t in inputs]
    model.eval()
    with torch.no_grad():
        out = model(*inputs)
    for o in out:
        print(o.shape)
