import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rope_freq_fwd_kernel(
    ts_ptr,                  # [B, S] timestamps
    invf_ptr,                # [HALF] precomputed inv_freq
    cos_ptr,                 # [B, S, OUT_W] output cos
    sin_ptr,                 # [B, S, OUT_W] output sin
    S,                       # seq_len
    max_seq_len,             # positional normalization denominator
    ts_sb, ts_ss,            # strides of timestamps
    HALF: tl.constexpr,      # inv_freq.numel()
    PART: tl.constexpr,      # 2 * HALF, width of each concatenated half
    OUT_W: tl.constexpr,     # 2 * PART, output last-dim width
    BLOCK: tl.constexpr,     # pow2 >= OUT_W
    TWO_PI: tl.constexpr,
):
    t = tl.program_id(0)
    b = tl.program_id(1)
    row = b * S + t

    # angle = (-timestamps * 2 * pi).to(freqs.dtype)  (reference op order).
    # Scaling by 2 is exact in fp32, so ((-ts)*2)*pi == (-ts)*(2*pi) bitwise;
    # using TWO_PI directly saves one multiply and one kernel argument.
    ts = tl.load(ts_ptr + b * ts_sb + t * ts_ss)
    angle = ((-ts) * TWO_PI).to(tl.float32)

    j = tl.arange(0, BLOCK)
    mask = j < OUT_W

    # repeat_interleave(2) expressed as index mapping:
    #   batch half (j < PART):    inv_freq[j // 2]
    #   time   half (j >= PART):  inv_freq[(j - PART) // 2]
    idx = tl.where(j < PART, j // 2, (j - PART) // 2)
    idx = tl.minimum(idx, HALF - 1)          # keep masked lanes in-bounds
    invf = tl.load(invf_ptr + idx, mask=mask, other=0.0)

    b_f = b.to(tl.float32)
    t_f = t.to(tl.float32)
    msl = max_seq_len.to(tl.float32)

    # Single per-lane scalar coefficient (reference op order preserved):
    #   batch half -> (b / max_seq_len)
    #   time  half -> ((t / max_seq_len) * 2*pi)
    # (coeff * invf) * angle is bitwise identical to the reference association
    # ((b/msl)*invf)*angle  /  (((t/msl)*2pi)*invf)*angle, while computing only
    # one vector product per lane instead of two.
    coeff = tl.where(j < PART, b_f / msl, (t_f / msl) * TWO_PI)
    freq = (coeff * invf) * angle

    out_off = row * OUT_W + j
    tl.store(cos_ptr + out_off, tl.cos(freq), mask=mask)
    tl.store(sin_ptr + out_off, tl.sin(freq), mask=mask)


class ModelNew(nn.Module):
    """MusicFlamingoRotaryEmbedding: batch (song) + time positional embedding.
    Returns (cos, sin) where cos/sin combines batch and time frequencies."""

    def __init__(
        self,
        dim: int = 64,
        max_seq_len: int = 256,
        base: float = 10000.0,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (
            torch.arange(0, dim, 2, dtype=torch.float) / dim
        ))
        self.register_buffer("inv_freq", inv_freq)

        positions = torch.arange(max_seq_len, dtype=torch.float)
        positions_norm = positions / max_seq_len * (2 * math.pi)
        position_angles = positions_norm.unsqueeze(-1) * inv_freq
        position_angles = position_angles.repeat_interleave(2, dim=-1)
        self.register_buffer("position_angles", position_angles)

        # Launch-time constants are fixed per instance: precompute once so the
        # hot forward path only does attribute reads (no numel/pow2/pi math).
        self._half = inv_freq.numel()
        self._part = 2 * self._half
        self._out_w = 2 * self._part
        self._block = triton.next_power_of_2(self._out_w)
        self._two_pi = 2.0 * math.pi

    def forward(self, timestamps: torch.Tensor, seq_len: int):
        B = timestamps.shape[0]
        invf = self.inv_freq
        out_w = self._out_w

        cos = torch.empty((B, seq_len, out_w), device=timestamps.device, dtype=invf.dtype)
        sin = torch.empty((B, seq_len, out_w), device=timestamps.device, dtype=invf.dtype)

        if B > 0 and seq_len > 0:
            ts_sb, ts_ss = timestamps.stride()   # one dispatcher call for both strides
            _rope_freq_fwd_kernel[(seq_len, B)](
                timestamps, invf, cos, sin,
                seq_len, self.max_seq_len,
                ts_sb, ts_ss,
                self._half, self._part, out_w, self._block,
                self._two_pi,
                num_warps=2,
            )
        return cos, sin




def get_init_inputs():
    return [64, 256, 10000.0]


# ---- 以下输入定义取自官方 reference（打包时自动对齐）----

def get_inputs():
    # timestamps: [batch_size, seq_len] — normalized song timestamps per time step
    B, SEQ = 4, 32
    timestamps = torch.rand(B, SEQ, device="cuda")
    return [timestamps, SEQ]
