# 海光 Task05-MusicFlamingoRotaryEmbedding cuda0 | 移植摩尔 v1_iter_musa1（musa→cuda）。
# 摩尔 iter1 | 移植天数 Task05 iter2 triton kernel（host prep 全融合）。device cuda->musa。
# 起手 musa0（昇腾 custom_op 版）0.901x <1，换天数 triton 全融合版。
import math, torch, torch.nn as nn
import triton, triton.language as tl

@triton.jit
def _rotary_freqs(ts_ptr, inv_freq_ptr, pa_ptr, cos_ptr, sin_ptr,
                  B, SEQ, DIM_HALF: tl.constexpr, MAX_SEQ_LEN, BLOCK_D: tl.constexpr):
    pid_b = tl.program_id(0); pid_s = tl.program_id(1)
    ts = tl.load(ts_ptr + pid_b * SEQ + pid_s)
    angle = -ts * 2.0 * math.pi
    d = tl.arange(0, BLOCK_D)
    DIM2 = 2 * DIM_HALF
    bf_d = d // 2
    bf_base = tl.load(inv_freq_ptr + bf_d, mask=d < DIM2, other=0.0)
    bp = pid_b / MAX_SEQ_LEN
    batch_freqs = bp * bf_base
    tf_off = pid_s * DIM2 + d
    time_freqs = tl.load(pa_ptr + tf_off, mask=d < DIM2, other=0.0)
    freqs_b = batch_freqs * angle
    freqs_t = time_freqs * angle
    out_off = (pid_b * SEQ + pid_s) * (2 * DIM2)
    tl.store(cos_ptr + out_off + d, tl.cos(freqs_b), mask=d < DIM2)
    tl.store(cos_ptr + out_off + DIM2 + d, tl.cos(freqs_t), mask=d < DIM2)
    tl.store(sin_ptr + out_off + d, tl.sin(freqs_b), mask=d < DIM2)
    tl.store(sin_ptr + out_off + DIM2 + d, tl.sin(freqs_t), mask=d < DIM2)

class ModelNew(nn.Module):
    def __init__(self, dim=64, max_seq_len=256, base=10000.0):
        super(ModelNew, self).__init__()
        self._ws = None
        self.dim = dim; self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq)
        positions = torch.arange(max_seq_len, dtype=torch.float)
        positions_norm = positions / max_seq_len * (2 * math.pi)
        position_angles = (positions_norm.unsqueeze(-1) * inv_freq).repeat_interleave(2, dim=-1)
        self.register_buffer("position_angles", position_angles)
    def forward(self, timestamps, seq_len):
        B = timestamps.shape[0]; DIM_HALF = self.inv_freq.shape[0]; DIM2 = 2 * DIM_HALF
        if self._ws is None or self._ws[0].shape != (B, seq_len, 2 * DIM2):
            self._ws = (torch.empty((B, seq_len, 2 * DIM2), dtype=torch.float32, device=timestamps.device), torch.empty((B, seq_len, 2 * DIM2), dtype=torch.float32, device=timestamps.device))
        cos, sin = self._ws
        BLOCK_D = DIM2
        _rotary_freqs[(B, seq_len)](timestamps, self.inv_freq, self.position_angles, cos, sin,
                                     B, seq_len, DIM_HALF=DIM_HALF, MAX_SEQ_LEN=float(self.max_seq_len), BLOCK_D=BLOCK_D, num_warps=1)
        return cos, sin
def get_inputs():
    return [torch.rand(4,32,device="cuda"), 32]
def get_init_inputs(): return [64,256,10000.0]
