import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _music_flamingo_rope_kernel(
    timestamps_ptr,
    inv_freq_ptr,
    position_angles_ptr,
    cos_out_ptr,
    sin_out_ptr,
    B,
    SEQ,
    DIM: tl.constexpr,
    MAX_SEQ_LEN: tl.constexpr,
    PI: tl.constexpr,
):
    pid = tl.program_id(0)
    batch_idx = pid // SEQ
    seq_idx = pid % SEQ
    if batch_idx >= B:
        return

    ts = tl.load(timestamps_ptr + batch_idx * SEQ + seq_idx).to(tl.float32)
    angle = -ts * 2.0 * PI

    base_out = (batch_idx * SEQ + seq_idx) * (2 * DIM)
    off = tl.arange(0, 2 * DIM)
    d_idx = off // 2
    is_time = off >= DIM
    t_idx = off - DIM

    batch_pos_norm = batch_idx.to(tl.float32) / MAX_SEQ_LEN
    inv_freq_val = tl.load(inv_freq_ptr + d_idx).to(tl.float32)
    bf = batch_pos_norm * inv_freq_val

    tf_val = tl.load(position_angles_ptr + seq_idx * DIM + t_idx,
                     mask=is_time, other=0.0).to(tl.float32)

    result = (bf + tf_val) * angle

    tl.store(cos_out_ptr + base_out + off, tl.cos(result))
    tl.store(sin_out_ptr + base_out + off, tl.sin(result))


class Model(nn.Module):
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

    def forward(self, timestamps: torch.Tensor, seq_len: int):
        B = timestamps.shape[0]
        SEQ = seq_len
        DIM = self.inv_freq.shape[0] * 2

        cos_out = torch.empty(B, SEQ, 2 * DIM,
                              device=timestamps.device, dtype=timestamps.dtype)
        sin_out = torch.empty(B, SEQ, 2 * DIM,
                              device=timestamps.device, dtype=timestamps.dtype)

        _music_flamingo_rope_kernel[(B * SEQ,)](
            timestamps, self.inv_freq, self.position_angles,
            cos_out, sin_out,
            B, SEQ, DIM,
            MAX_SEQ_LEN=self.max_seq_len,
            PI=math.pi,
            num_warps=4,
        )
        return cos_out, sin_out


class ModelNew(Model):
    pass


def get_inputs():
    B, SEQ = 4, 32
    timestamps = torch.rand(B, SEQ, device="cuda")
    return [timestamps, SEQ]


def get_init_inputs():
    return [64, 256, 10000.0]


if __name__ == "__main__":
    model = Model(*get_init_inputs()).cuda().eval()
    with torch.no_grad():
        cos, sin = model(*get_inputs())
    print(cos.shape, sin.shape)
