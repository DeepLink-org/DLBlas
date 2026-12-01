# 燧原 Task05 iter-ws2: 工作区复用 + 2D tile（grid=B=4 个 program，每 program 算整行 (SEQ, 2*DIM2)）。
# 纯 elementwise 无 reduce，精度与逐 (b,s) 版一致。GCU 法则：program 数越少越快（128→4）。
import math, torch, torch.nn as nn
import triton, triton.language as tl
from typing import Tuple

@triton.jit
def _rotary_rows(ts_ptr, inv_freq_ptr, pa_ptr, cos_ptr, sin_ptr,
                 SEQ, DIM_HALF: tl.constexpr, MAX_SEQ_LEN, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    s = tl.arange(0, BLOCK_S)
    d = tl.arange(0, BLOCK_D)
    DIM2 = 2 * DIM_HALF
    ms = s < SEQ
    md = d < DIM2
    m = ms[:, None] & md[None, :]
    ts = tl.load(ts_ptr + b * SEQ + s, mask=ms, other=0.0)
    angle = -ts * 2.0 * math.pi
    inv = tl.load(inv_freq_ptr + (d // 2), mask=md, other=0.0)
    bp = b / MAX_SEQ_LEN
    batch_freqs = bp * inv[None, :]
    pa_tile = tl.load(pa_ptr + s[:, None] * DIM2 + d[None, :], mask=m, other=0.0)
    ang_b = batch_freqs * angle[:, None]
    ang_t = pa_tile * angle[:, None]
    base = b * SEQ * (2 * DIM2) + s[:, None] * (2 * DIM2)
    tl.store(cos_ptr + base + d, tl.cos(ang_b), mask=m)
    tl.store(cos_ptr + base + DIM2 + d, tl.cos(ang_t), mask=m)
    tl.store(sin_ptr + base + d, tl.sin(ang_b), mask=m)
    tl.store(sin_ptr + base + DIM2 + d, tl.sin(ang_t), mask=m)

class ModelNew(nn.Module):
    def __init__(self, dim=64, max_seq_len=256, base=10000.0):
        super().__init__()
        self.dim = dim; self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq)
        positions = torch.arange(max_seq_len, dtype=torch.float)
        positions_norm = positions / max_seq_len * (2 * math.pi)
        position_angles = (positions_norm.unsqueeze(-1) * inv_freq).repeat_interleave(2, dim=-1)
        self.register_buffer("position_angles", position_angles)
        self._ws = {}
    def forward(self, timestamps, seq_len):
        B = timestamps.shape[0]; DIM_HALF = self.inv_freq.shape[0]; DIM2 = 2 * DIM_HALF
        key = (B, seq_len, timestamps.device)
        ws = self._ws.get(key)
        if ws is None:
            ws = (torch.empty(B, seq_len, 2 * DIM2, dtype=torch.float32, device=timestamps.device),
                  torch.empty(B, seq_len, 2 * DIM2, dtype=torch.float32, device=timestamps.device))
            self._ws[key] = ws
        cos, sin = ws
        BS = 1
        while BS < seq_len: BS *= 2
        _rotary_rows[(B,)](timestamps, self.inv_freq, self.position_angles, cos, sin,
                           seq_len, DIM_HALF=DIM_HALF, MAX_SEQ_LEN=self.max_seq_len,
                           BLOCK_S=BS, BLOCK_D=64, num_warps=2)
        return cos, sin

def get_inputs():
    return [torch.rand(4,32,device="gcu"), 32]
def get_init_inputs(): return [64, 256, 10000.0]
