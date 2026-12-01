import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _splade_pool_kernel(
    h_ptr,
    seq_lens_ptr,
    bias_ptr,
    out_ptr,
    vocab_size,
    IS_MAX: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    seq_id = tl.program_id(0)
    v_id = tl.program_id(1)
    start = 0
    for j in range(seq_id):
        start += tl.load(seq_lens_ptr + j)
    length = tl.load(seq_lens_ptr + seq_id)
    cols = v_id * BLOCK_V + tl.arange(0, BLOCK_V)
    mask_v = cols < vocab_size
    if IS_MAX:
        neg_inf = -1.0e20
        acc = tl.full([BLOCK_V], neg_inf, dtype=tl.float32)
        for i in range(length):
            x = tl.load(
                h_ptr + (start + i) * vocab_size + cols,
                mask=mask_v,
                other=neg_inf,
            ).to(tl.float32)
            acc = tl.maximum(acc, x)
        bias = tl.load(bias_ptr + cols, mask=mask_v, other=0.0).to(tl.float32)
        relu_acc = tl.maximum(acc + bias, 0.0)
        out = tl.log(1.0 + relu_acc)
    else:
        acc = tl.zeros([BLOCK_V], dtype=tl.float32)
        for i in range(length):
            x = tl.load(
                h_ptr + (start + i) * vocab_size + cols,
                mask=mask_v,
                other=0.0,
            ).to(tl.float32)
            relu_x = tl.maximum(x, 0.0)
            acc += tl.log(1.0 + relu_x)
        bias = tl.load(bias_ptr + cols, mask=mask_v, other=0.0).to(tl.float32)
        out = acc + tl.log(1.0 + tl.maximum(bias, 0.0))
    tl.store(out_ptr + seq_id * vocab_size + cols, out, mask=mask_v)


_POOL_CACHE = {}


def _splade_pool(logits, seq_lens, dec_bias, pooling="max"):
    n_seqs = seq_lens.shape[0]
    vocab_size = logits.shape[1]
    key = (n_seqs, vocab_size, logits.dtype, logits.device)
    cache = _POOL_CACHE.get(key)
    if cache is None:
        out = torch.empty((n_seqs, vocab_size), dtype=logits.dtype, device=logits.device)
        views = list(out.unbind(0))
        cache = (out, views)
        _POOL_CACHE[key] = cache
    out = cache[0]
    BLOCK_V = 1024
    num_v_tiles = triton.cdiv(vocab_size, BLOCK_V)
    _splade_pool_kernel[(n_seqs, num_v_tiles)](
        logits,
        seq_lens,
        dec_bias,
        out,
        vocab_size,
        IS_MAX=(pooling == "max"),
        BLOCK_V=BLOCK_V,
        num_warps=2,
    )
    return cache[1]


class Model(nn.Module):

    def __init__(self, hidden_size=768, vocab_size=30522, pooling="max"):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.decoder = nn.Linear(hidden_size, vocab_size, bias=True)
        self.pooling = pooling
        self._npu = False

    def _prep_npu(self):
        self._decwt = self.decoder.weight.t().contiguous()
        self._dcb = self.decoder.bias
        self._logits = None
        self._npu = True

    def forward(self, hidden_states, seq_lens):
        if not self._npu:
            self._prep_npu()
        h = self.act(self.dense(hidden_states))
        h = F.layer_norm(
            h,
            self.layer_norm.normalized_shape,
            self.layer_norm.weight,
            self.layer_norm.bias,
            self.layer_norm.eps,
        )
        if self._logits is None or self._logits.shape[0] != h.shape[0]:
            self._logits = torch.empty(
                (h.shape[0], self.decoder.weight.shape[0]),
                dtype=h.dtype,
                device=h.device,
            )
        logits = torch.mm(h, self._decwt, out=self._logits)
        return _splade_pool(logits, seq_lens, self._dcb, pooling=self.pooling)


class ModelNew(Model):
    pass

def get_inputs():
    seq_lens = torch.tensor([20, 25, 18, 20], dtype=torch.int32, device="npu")
    hidden_states = torch.randn(83, 768, device="npu")
    return [hidden_states, seq_lens]

def get_init_inputs():
    return [768, 30522, "max"]

if __name__ == "__main__":
    model = Model(*get_init_inputs()).npu().eval()
    with torch.no_grad():
        out = model(*get_inputs())
    for o in out:
        print(o.shape)
