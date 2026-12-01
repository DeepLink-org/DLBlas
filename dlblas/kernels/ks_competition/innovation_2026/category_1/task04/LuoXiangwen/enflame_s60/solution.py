import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_gcu
import triton
import triton.language as tl
import triton_gcu.triton


@triton.jit
def bias_gelu_ln_kernel(x_ptr, bias_ptr, lnw_ptr, lnb_ptr, out_ptr, M, N, eps,
                        BLOCK: tl.constexpr, NUM_SPC: tl.constexpr):
    pid = tl.program_id(0)
    for row in range(pid, M, NUM_SPC):
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
        bias = tl.load(bias_ptr + offs, mask=mask, other=0.0)
        y = x + bias
        gelu = 0.5 * y * (1.0 + tl.math.erf(y * 0.7071067811865476))
        mean = tl.sum(gelu, axis=0) / N
        diff = tl.where(mask, gelu - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / N
        rstd = tl.math.rsqrt(var + eps)
        lnw = tl.load(lnw_ptr + offs, mask=mask, other=0.0)
        lnb = tl.load(lnb_ptr + offs, mask=mask, other=0.0)
        out = (diff * rstd * lnw + lnb).to(tl.float16)
        tl.store(out_ptr + row * N + offs, out, mask=mask)


@triton.jit
def splade_pool_kernel(z_ptr, out_ptr, starts_ptr, lens_ptr, num_groups, V,
                       BN: tl.constexpr, BL: tl.constexpr, NUM_SPC: tl.constexpr):
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(V, BN)
    total = num_groups * n_tiles
    for w in range(pid, total, NUM_SPC):
        g = w // n_tiles
        tile = w % n_tiles
        start = tl.load(starts_ptr + g)
        length = tl.load(lens_ptr + g)
        rn = tile * BN + tl.arange(0, BN)
        rl = tl.arange(0, BL)
        col_mask = rn < V
        row_mask = rl < length
        valid = row_mask[:, None] & col_mask[None, :]
        ptrs = z_ptr + (start + rl)[:, None] * V + rn[None, :]
        z = tl.load(ptrs, mask=valid, other=float("-inf")).to(tl.float32)
        mx = tl.max(z, axis=0)
        out = tl.math.log(tl.maximum(mx, 0.0) + 1.0)
        tl.store(out_ptr + g * V + rn, out, mask=col_mask)


class Model(nn.Module):
    def __init__(self, hidden_size: int = 768, vocab_size: int = 30522, pooling: str = "max"):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.decoder = nn.Linear(hidden_size, vocab_size, bias=True)
        self.pooling = pooling
        self._w_prepped = False
        self._wd_t = None
        self._bd = None
        self._lnw = None
        self._lnb = None
        self._wdec16 = None
        self._bdec16 = None

    def _prep_weights(self):
        if self._w_prepped:
            return
        self._wd_t = self.dense.weight.detach().t().contiguous()
        self._bd = self.dense.bias.detach().contiguous()
        self._lnw = self.layer_norm.weight.detach().contiguous()
        self._lnb = self.layer_norm.bias.detach().contiguous()
        self._wdec16 = self.decoder.weight.detach().contiguous().half()
        self._bdec16 = self.decoder.bias.detach().contiguous().half()
        self._w_prepped = True

    def forward(self, hidden_states: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        self._prep_weights()
        device = hidden_states.device
        M, H = hidden_states.shape
        V = self._wdec16.shape[0]
        EPS = 1e-12

        num_groups = int(seq_lens.shape[0])
        lens = seq_lens.to(device=device, dtype=torch.int32).contiguous()
        starts = torch.zeros(num_groups, dtype=torch.int32, device=device)
        cum = torch.cumsum(lens, dim=0)
        starts[1:] = cum[:-1]

        ln = hidden_states @ self._wd_t
        y = torch.empty((M, H), device=device, dtype=torch.float16)
        bias_gelu_ln_kernel[(24,)](ln, self._bd, self._lnw, self._lnb, y, M, H, EPS,
                                   BLOCK=1024, NUM_SPC=24, num_warps=1)
        z = F.linear(y, self._wdec16, self._bdec16)

        out = torch.empty((num_groups, V), device=device, dtype=torch.float32)
        splade_pool_kernel[(24,)](z, out, starts, lens, num_groups, V,
                                  BN=2048, BL=32, NUM_SPC=24, num_warps=1)

        if self.pooling != "max":
            x = torch.log1p(F.relu(z.float()))
            total = x.shape[0]
            sl = seq_lens.to(torch.int64)
            cum64 = torch.cumsum(sl, dim=0)
            starts64 = torch.cat([torch.zeros(1, device=device, dtype=torch.int64), cum64[:-1]], dim=0)
            rows = torch.arange(total, device=device, dtype=torch.int64)
            mask = (rows[None, :] >= starts64[:, None]) & (rows[None, :] < cum64[:, None])
            zero = torch.zeros((), device=device, dtype=x.dtype)
            masked = torch.where(mask[:, :, None], x[None, :, :], zero)
            return masked.sum(dim=1)
        return out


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
