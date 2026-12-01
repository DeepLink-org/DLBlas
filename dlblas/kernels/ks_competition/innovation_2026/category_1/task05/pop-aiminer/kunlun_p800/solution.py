import math, torch, torch.nn as nn
import triton, triton.language as tl
from typing import Tuple
@triton.jit
def _rotary_fused(ts_ptr, invf_ptr, pa_ptr, cos_ptr, sin_ptr, max_seq_len, B, T, HF, BLOCK_F: tl.constexpr):
    pid = tl.program_id(0); b = pid // T; t = pid % T
    offs = tl.arange(0, BLOCK_F); mask = offs < (2 * HF)
    ts = tl.load(ts_ptr + b * T + t); angle = -ts * 6.283185307179586
    inv_msl = 1.0 / max_seq_len; bp = b * inv_msl
    bf = bp * tl.load(invf_ptr + (offs // 2), mask=mask, other=0.0)
    tf = tl.load(pa_ptr + t * (2 * HF) + offs, mask=mask, other=0.0)
    tl.store(cos_ptr + pid * (4 * HF) + offs, tl.cos(bf * angle), mask=mask)
    tl.store(sin_ptr + pid * (4 * HF) + offs, tl.sin(bf * angle), mask=mask)
    tl.store(cos_ptr + pid * (4 * HF) + 2*HF + offs, tl.cos(tf * angle), mask=mask)
    tl.store(sin_ptr + pid * (4 * HF) + 2*HF + offs, tl.sin(tf * angle), mask=mask)
class ModelNew(nn.Module):
    def __init__(self, dim=64, max_seq_len=256, base=10000.0):
        super().__init__(); self.max_seq_len=max_seq_len
        inv_freq=1.0/(base**(torch.arange(0,dim,2,dtype=torch.float)/dim)); self.register_buffer("inv_freq",inv_freq)
        positions=torch.arange(max_seq_len,dtype=torch.float); positions_norm=positions/max_seq_len*(2*math.pi)
        position_angles=(positions_norm.unsqueeze(-1)*inv_freq).repeat_interleave(2,dim=-1); self.register_buffer("position_angles",position_angles)
    def forward(self, timestamps, seq_len):
        B = timestamps.shape[0]; T = seq_len; HF = self.inv_freq.shape[0]
        cos = torch.empty(B, T, 4*HF, dtype=torch.float32, device=self.inv_freq.device)
        sin = torch.empty(B, T, 4*HF, dtype=torch.float32, device=self.inv_freq.device)
        BLOCK_F = 1
        while BLOCK_F < 2*HF: BLOCK_F *= 2
        _rotary_fused[(B*T,)](timestamps, self.inv_freq, self.position_angles, cos, sin, self.max_seq_len, B, T, HF, BLOCK_F=BLOCK_F)
        return cos, sin
def get_inputs():
    return [torch.rand(4,32,device="cuda"), 32]
def get_init_inputs(): return [64,256,10000.0]
