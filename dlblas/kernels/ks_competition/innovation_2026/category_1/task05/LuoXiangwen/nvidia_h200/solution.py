import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rotary_kernel(
    timestamps_ptr,
    inv_freq_ptr,
    cos_ptr,
    sin_ptr,
    B,
    S,
    HALF_D,
    INV_MAX_SEQ_LEN,
    TWOPI,
    total,
    BLOCK: tl.constexpr,
):
    """Fused MusicFlamingoRotaryEmbedding forward.

    For output element (b, s, j) in [B, S, 2*D]:
        inv_freq[k] = 1 / (base ** (2k / D))
        if j < D:  freq = (b / max_seq_len) * inv_freq[j // 2]
        else:      freq = ((s / max_seq_len) * 2*pi) * inv_freq[(j - D) // 2]
        angle = -timestamps[b, s] * 2*pi
        cos[b,s,j] = cos(freq * angle), sin[b,s,j] = sin(freq * angle)
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    W = 4 * HALF_D
    D = 2 * HALF_D
    j = offs % W
    tmp = offs // W
    s = tmp % S
    b = tmp // S

    half = (j // 2) % HALF_D
    inv = tl.load(inv_freq_ptr + half, mask=mask, other=0.0)

    bf = b.to(tl.float32) * INV_MAX_SEQ_LEN
    sf = s.to(tl.float32) * INV_MAX_SEQ_LEN * TWOPI
    freq = tl.where(j < D, bf, sf) * inv

    ts = tl.load(timestamps_ptr + b * S + s, mask=mask, other=0.0)
    angle = -ts * TWOPI
    out = freq * angle

    tl.store(cos_ptr + offs, tl.cos(out), mask=mask)
    tl.store(sin_ptr + offs, tl.sin(out), mask=mask)


class Model(nn.Module):
    """MusicFlamingoRotaryEmbedding: batch (song) + time positional embedding.

    Returns (cos, sin) where cos/sin combines batch and time frequencies.
    The forward is a single fused Triton kernel; a CUDA graph is captured on
    first use to remove per-call launch overhead for this latency-bound,
    tiny elementwise workload. A direct-launch path is used as a fallback.
    """

    def __init__(
        self,
        dim: int = 64,
        max_seq_len: int = 256,
        base: float = 10000.0,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.dim = dim
        self.half_d = dim // 2
        self.inv_max_seq_len = 1.0 / max_seq_len
        self.twopi = 2 * math.pi
        self.block = 256
        self.warps = 4

        inv_freq = 1.0 / (base ** (
            torch.arange(0, dim, 2, dtype=torch.float) / dim
        ))
        self.register_buffer("inv_freq", inv_freq)

        self._graphs = {}

    def _launch(self, timestamps, cos, sin, B, S, total):
        _rotary_kernel[(triton.cdiv(total, self.block),)](
            timestamps,
            self.inv_freq,
            cos,
            sin,
            B,
            S,
            self.half_d,
            self.inv_max_seq_len,
            self.twopi,
            total,
            BLOCK=self.block,
            num_warps=self.warps,
        )

    def _direct_forward(self, timestamps, B, S):
        D = self.dim
        cos = torch.empty((B, S, 2 * D), device=timestamps.device, dtype=torch.float32)
        sin = torch.empty_like(cos)
        self._launch(timestamps, cos, sin, B, S, B * S * 2 * D)
        return cos, sin

    def _build_graph(self, timestamps, B, S):
        dev = timestamps.device
        D = self.dim
        in_static = torch.empty_like(timestamps)
        cos_static = torch.empty((B, S, 2 * D), device=dev, dtype=torch.float32)
        sin_static = torch.empty_like(cos_static)
        total = B * S * 2 * D
        try:
            self._launch(timestamps, cos_static, sin_static, B, S, total)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._launch(in_static, cos_static, sin_static, B, S, total)
            return {
                "mode": "graph",
                "in": in_static,
                "cos": cos_static,
                "sin": sin_static,
                "graph": graph,
            }
        except Exception:
            return {"mode": "direct", "B": B, "S": S}

    def forward(self, timestamps: torch.Tensor, seq_len: int):
        timestamps = timestamps.contiguous()
        B = timestamps.shape[0]
        S = seq_len
        key = (B, S, timestamps.dtype)
        entry = self._graphs.get(key)
        if entry is None:
            entry = self._build_graph(timestamps, B, S)
            self._graphs[key] = entry
        if entry["mode"] == "graph":
            entry["in"].copy_(timestamps)
            entry["graph"].replay()
            return entry["cos"], entry["sin"]
        return self._direct_forward(timestamps, B, S)


def get_inputs():
    # timestamps: [batch_size, seq_len] — normalized song timestamps per time step
    B, SEQ = 4, 32
    timestamps = torch.rand(B, SEQ, device="cuda")
    return [timestamps, SEQ]


class ModelNew(Model):
    pass


def get_init_inputs():
    return [64, 256, 10000.0]


if __name__ == "__main__":
    model = Model(*get_init_inputs()).cuda().eval()
    with torch.no_grad():
        cos, sin = model(*get_inputs())
    print(cos.shape, sin.shape)
