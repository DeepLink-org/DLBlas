import torch, torch.nn as nn, torch.nn.functional as F
import triton, triton.language as tl

@triton.jit
def _seg_max_log1p_relu(x_ptr, seg_ptr, out_ptr, V, n_seg, BLOCK_V: tl.constexpr):
    seg = tl.program_id(0)
    pid_v = tl.program_id(1)
    if seg >= n_seg:
        return
    start = tl.load(seg_ptr + seg).to(tl.int32)
    end = tl.load(seg_ptr + seg + 1).to(tl.int32)
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    mask_v = offs_v < V
    acc = tl.full((BLOCK_V,), -float("inf"), dtype=tl.float32)
    r = start
    while r < end:
        raw = tl.load(x_ptr + r * V + offs_v, mask=mask_v, other=-float("inf"))
        rr = tl.where(raw > 0.0, raw, 0.0)
        val = tl.log(1.0 + rr)
        acc = tl.maximum(acc, val)
        r += 1
    tl.store(out_ptr + seg * V + offs_v, acc, mask=mask_v)

class ModelNew(nn.Module):
    def __init__(self, hidden_size=768, vocab_size=30522, pooling="max"):
        super(ModelNew, self).__init__()
        self.dense=nn.Linear(hidden_size,hidden_size); self.act=nn.GELU()
        self.layer_norm=nn.LayerNorm(hidden_size,eps=1e-12); self.decoder=nn.Linear(hidden_size,vocab_size,bias=True); self.pooling=pooling
    def forward(self, hidden_states, seq_lens):
        x=self.decoder(self.layer_norm(self.act(self.dense(hidden_states))))
        K = seq_lens.shape[0]
        seg_bounds = torch.zeros(K + 1, dtype=torch.int32, device=x.device)
        seg_bounds[1:] = torch.cumsum(seq_lens.to(torch.int32), dim=0)
        V = x.shape[1]
        out = torch.empty((K, V), dtype=x.dtype, device=x.device)
        BLOCK_V = 1024
        _seg_max_log1p_relu[(K, triton.cdiv(V, BLOCK_V))](x, seg_bounds, out, V, n_seg=K, BLOCK_V=BLOCK_V)
        return [out[i] for i in range(out.shape[0])]
def get_inputs():
    return [torch.randn(83,768,device="cuda"), torch.tensor([20,25,18,20],dtype=torch.int32,device="cuda")]
def get_init_inputs(): return [768,30522,"max"]
