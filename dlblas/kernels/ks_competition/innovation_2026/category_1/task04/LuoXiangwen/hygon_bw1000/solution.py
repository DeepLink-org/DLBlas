import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_kernel(
    h_ptr, offsets_ptr, out_ptr,
    H,
    IS_MAX: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    seq_id = tl.program_id(0)
    h_blk = tl.program_id(1)
    start = tl.load(offsets_ptr + seq_id)
    end = tl.load(offsets_ptr + seq_id + 1)
    length = end - start

    offs_h = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H

    offs_t = tl.arange(0, BLOCK_T)
    mask_t = offs_t < length

    ptrs = h_ptr + (start + offs_t[:, None]) * H + offs_h[None, :]
    x = tl.load(ptrs, mask=mask_t[:, None] & mask_h[None, :], other=-1.0e30).to(tl.float32)

    if IS_MAX:
        pooled = tl.max(x, axis=0)
        result = tl.log(1.0 + tl.maximum(pooled, 0.0))
    else:
        pooled = tl.sum(tl.maximum(x, 0.0), axis=0)
        result = tl.log(1.0 + pooled)

    tl.store(out_ptr + seq_id * H + offs_h, result, mask=mask_h)


class Model(nn.Module):
    def __init__(self, hidden_size, vocab_size, pooling="max"):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.pooling = pooling
        self._is_max = (pooling == "max")
        self._BLOCK_H = 64
        self._offsets = None
        self._out = None
        self._grid = None
        self._BLOCK_T = None
        self._cached_lens = None

    def forward(self, hidden_states, seq_lens):
        H = self.hidden_size
        device = hidden_states.device

        if self._cached_lens != tuple(seq_lens):
            self._cached_lens = tuple(seq_lens)
            B = len(seq_lens)
            offsets_list = [0]
            for L in seq_lens:
                offsets_list.append(offsets_list[-1] + L)
            self._offsets = torch.tensor(offsets_list, dtype=torch.int32, device=device)
            self._out = torch.empty((B, H), dtype=torch.float32, device=device)
            max_len = max(seq_lens)
            self._BLOCK_T = triton.next_power_of_2(max(max_len, 1))
            self._grid = (B, triton.cdiv(H, self._BLOCK_H))

        _pool_kernel[self._grid](
            hidden_states, self._offsets, self._out,
            H=H,
            IS_MAX=self._is_max,
            BLOCK_T=self._BLOCK_T,
            BLOCK_H=self._BLOCK_H,
            num_warps=2,
        )
        return list(torch.unbind(self._out, dim=0))


class ModelNew(Model):
    pass


def get_inputs():
    hidden_states = torch.randn(83, 768, dtype=torch.float32, device="cuda")
    seq_lens = [20, 25, 18, 20]
    return [hidden_states, seq_lens]


def get_init_inputs():
    return [768, 30522, "max"]
