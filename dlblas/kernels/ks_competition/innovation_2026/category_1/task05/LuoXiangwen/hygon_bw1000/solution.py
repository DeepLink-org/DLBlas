import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rope_kernel(
    timestamps_ptr, cos_ptr, sin_ptr,
    log_base,
    S: tl.constexpr,
    DIM: tl.constexpr,
    HALF: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_s = tl.arange(0, S)
    offs_d = tl.arange(0, HALF)

    t = tl.load(timestamps_ptr + pid * S + offs_s).to(tl.float32)
    exponent = offs_d.to(tl.float32) / HALF
    inv_freq = tl.exp(-exponent * log_base)

    freqs = t[:, None] * inv_freq[None, :]
    cos_val = tl.cos(freqs)
    sin_val = tl.sin(freqs)

    base_off = pid * S * DIM + offs_s[:, None] * DIM + offs_d[None, :]
    tl.store(cos_ptr + base_off, cos_val)
    tl.store(sin_ptr + base_off, sin_val)
    tl.store(cos_ptr + base_off + HALF, cos_val)
    tl.store(sin_ptr + base_off + HALF, sin_val)


class Model(nn.Module):
    def __init__(self, dim=64, max_seq_len=256, base=10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.log_base = math.log(base)
        self._cos = None
        self._sin = None

    def forward(self, timestamps, seq_len):
        B, S = timestamps.shape
        dim = self.dim
        cos_out = self._cos
        if cos_out is None:
            cos_out = torch.empty((B, S, dim), dtype=torch.float32, device=timestamps.device)
            sin_out = torch.empty((B, S, dim), dtype=torch.float32, device=timestamps.device)
            self._cos = cos_out
            self._sin = sin_out
        else:
            sin_out = self._sin
        _rope_kernel[(B,)](
            timestamps, cos_out, sin_out,
            self.log_base,
            S=S, DIM=dim, HALF=dim // 2,
            num_warps=4,
        )
        return cos_out, sin_out


class ModelNew(Model):
    pass


def get_inputs():
    return [
        torch.randn(4, 32, dtype=torch.float32, device='cuda'),
        32,
    ]


def get_init_inputs():
    return [64, 256, 10000.0]
