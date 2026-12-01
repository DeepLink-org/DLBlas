import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_layernorm_kernel(
    input_ptr, ln_w_ptr, ln_b_ptr, output_ptr,
    N, K, eps,
    in_stride_n, in_stride_k,
    out_stride_n, out_stride_k,
    BLOCK_K: tl.constexpr, NUM_BLOCKS_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    if pid_n >= N:
        return

    base = input_ptr + pid_n * in_stride_n
    out_base = output_ptr + pid_n * out_stride_n

    mean = 0.0
    for kb in range(NUM_BLOCKS_K):
        k_offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        vals = tl.load(base + k_offs * in_stride_k, mask=k_mask, other=0.0).to(tl.float32)
        gelu = vals * 0.5 * (1.0 + tl.math.erf(vals * 0.7071067811865475))
        tl.store(out_base + k_offs * out_stride_k, gelu, mask=k_mask)
        mean += tl.sum(gelu) / K

    var = 0.0
    for kb in range(NUM_BLOCKS_K):
        k_offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        vals = tl.load(out_base + k_offs * out_stride_k, mask=k_mask, other=0.0).to(tl.float32)
        diff = vals - mean
        var += tl.sum(diff * diff) / K

    inv_std = 1.0 / tl.sqrt(var + eps)

    for kb in range(NUM_BLOCKS_K):
        k_offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        vals = tl.load(out_base + k_offs * out_stride_k, mask=k_mask, other=0.0).to(tl.float32)
        wgt = tl.load(ln_w_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        bis = tl.load(ln_b_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        out_val = (vals - mean) * inv_std * wgt + bis
        tl.store(out_base + k_offs * out_stride_k, out_val, mask=k_mask)


@triton.jit
def _relu_log1p_pool_kernel(
    input_ptr, seq_offsets_ptr, output_ptr,
    N, V, num_seqs,
    in_stride_n, in_stride_v,
    out_stride_s, out_stride_v,
    BLOCK_V: tl.constexpr,
    POOL_MAX: tl.constexpr,
):
    pid_seq = tl.program_id(0)
    pid_v = tl.program_id(1)

    if pid_seq >= num_seqs:
        return

    seq_start = tl.load(seq_offsets_ptr + pid_seq).to(tl.int32)
    seq_end = tl.load(seq_offsets_ptr + pid_seq + 1).to(tl.int32)
    seq_len = (seq_end - seq_start).to(tl.int32)

    v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = v_offs < V

    if POOL_MAX:
        acc = tl.full([BLOCK_V], float('-inf'), dtype=tl.float32)
    else:
        acc = tl.zeros([BLOCK_V], dtype=tl.float32)

    for t in range(N):
        n = seq_start + t
        valid = (t < seq_len) & (n < N)

        vals = tl.load(
            input_ptr + n * in_stride_n + v_offs * in_stride_v,
            mask=v_mask & valid, other=(float('-inf') if POOL_MAX else 0.0),
        )
        activated = tl.math.log(1.0 + tl.maximum(vals, 0.0))

        if POOL_MAX:
            acc = tl.where(valid, tl.maximum(acc, activated), acc)
        else:
            acc = tl.where(valid, acc + activated, acc)

    tl.store(
        output_ptr + pid_seq * out_stride_s + v_offs * out_stride_v,
        acc, mask=v_mask,
    )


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

    def forward(self, hidden_states: torch.Tensor, seq_lens: torch.Tensor) -> list:
        N, K = hidden_states.shape
        num_seqs = seq_lens.shape[0]
        device = hidden_states.device
        dtype = hidden_states.dtype
        V = self.decoder.out_features

        offsets = torch.zeros(num_seqs + 1, dtype=torch.int32, device=device)
        offsets[1:] = torch.cumsum(seq_lens, dim=0)

        x = torch.addmm(self.dense.bias, hidden_states, self.dense.weight.T)

        ln_out = torch.empty(N, K, device=device, dtype=dtype)
        BLOCK_K = 256
        NUM_BLOCKS_K = triton.cdiv(K, BLOCK_K)
        _gelu_layernorm_kernel[(N,)](
            x, self.layer_norm.weight, self.layer_norm.bias, ln_out,
            N, K, 1e-12,
            x.stride(0), x.stride(1),
            ln_out.stride(0), ln_out.stride(1),
            BLOCK_K=BLOCK_K, NUM_BLOCKS_K=NUM_BLOCKS_K,
        )

        logits = torch.addmm(self.decoder.bias, ln_out, self.decoder.weight.T)

        pooled = torch.empty(num_seqs, V, device=device, dtype=logits.dtype)
        BLOCK_V = 256
        _relu_log1p_pool_kernel[(num_seqs, triton.cdiv(V, BLOCK_V))](
            logits, offsets, pooled,
            N, V, num_seqs,
            logits.stride(0), logits.stride(1),
            pooled.stride(0), pooled.stride(1),
            BLOCK_V=BLOCK_V,
            POOL_MAX=(self.pooling == "max"),
        )

        return [pooled[i] for i in range(num_seqs)]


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
