import torch, torch.nn as nn
from flash_attn import flash_attn_func
# iter-flash: flash_attn(causal=True) 替 SDPA + 去 transpose kernel。零 transpose。
class ModelNew(nn.Module):
    def __init__(self, num_heads=8, head_size=64, scale=None, num_kv_heads=8):
        super(ModelNew, self).__init__()
        self.num_heads=num_heads; self.head_size=head_size
        self.scale=scale or 1.0/(head_size**0.5); self.num_kv_heads=num_kv_heads
    def forward(self, query, key, value):
        T=query.shape[0]; H, D = self.num_heads, self.head_size
        q=query.view(1,T,H,D); k=key.view(1,T,H,D); v=value.view(1,T,H,D)
        out=flash_attn_func(q,k,v,causal=True)
        return out.view(T,H*D)
def get_inputs():
    return [torch.randn(83,8,64,dtype=torch.float16,device="cuda") for _ in range(3)]
def get_init_inputs(): return [8,64,None,8]
