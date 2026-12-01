# 燧原 Task04 gcu2 | sweep 最优 BLOCK_V=4096,nw=1（kernel 0.086ms vs gcu1 BV=512 的 0.272ms，快3x）。
# 燧原 Task04 gcu1 | 移植摩尔 v1_iter_musa2.py，num_warps→1（GCU 头号法则）。
# 摩尔 Task04 iter2 | L3 sweep 最优：BLOCK_V=512, num_warps=2（kernel 0.0334ms vs musa1 0.059ms 快43%）。
import torch, torch.nn as nn, torch.nn.functional as F
import triton, triton.language as tl
from typing import Tuple

@triton.jit
def _segment_log1p_relu_max(x_ptr, seg_ptr, out_ptr, V, n_seg, BLOCK_V: tl.constexpr):
    seg = tl.program_id(0)
    pid_v = tl.program_id(1)
    if seg >= n_seg: return
    start = tl.load(seg_ptr + seg).to(tl.int32)
    end = tl.load(seg_ptr + seg + 1).to(tl.int32)
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    mask_v = offs_v < V
    acc = tl.full((BLOCK_V,), -float("inf"), dtype=tl.float32)
    for r in tl.range(start, end):
        raw = tl.load(x_ptr + r * V + offs_v, mask=mask_v, other=-float("inf"))
        rr = tl.where(raw > 0.0, raw, 0.0)
        val = tl.log(1.0 + rr)
        acc = tl.maximum(acc, val)
    tl.store(out_ptr + seg * V + offs_v, acc, mask=mask_v)

class ModelNew(nn.Module):
    def __init__(self, hidden_size=768, vocab_size=30522, pooling="max"):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size); self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.decoder = nn.Linear(hidden_size, vocab_size, bias=True); self.pooling = pooling
    def forward(self, hidden_states, seq_lens):
        x = self.dense(hidden_states); x = F.gelu(x)
        x = F.layer_norm(x, (x.shape[-1],), self.layer_norm.weight, self.layer_norm.bias, 1e-12)
        x = self.decoder(x)
        K = seq_lens.shape[0]
        seg_bounds = torch.zeros(K + 1, dtype=torch.int32, device=x.device)
        seg_bounds[1:] = torch.cumsum(seq_lens.to(torch.int32), dim=0)
        V = x.shape[1]
        out = torch.empty((K, V), dtype=x.dtype, device=x.device)
        BLOCK_V = 4096
        _segment_log1p_relu_max[(K, triton.cdiv(V, BLOCK_V))](x, seg_bounds, out, V, n_seg=K, BLOCK_V=BLOCK_V, num_warps=2)
        return [out[i] for i in range(out.shape[0])]
def get_inputs():
    return [torch.randn(83,768,device="cuda"), torch.tensor([20,25,18,20],dtype=torch.int32,device="cuda")]
def get_init_inputs(): return [768,30522,"max"]
