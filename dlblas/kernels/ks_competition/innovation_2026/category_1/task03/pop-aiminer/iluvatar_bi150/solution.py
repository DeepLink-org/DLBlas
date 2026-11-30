import torch, torch.nn as nn
from flash_attn import flash_attn_func
class ModelNew(nn.Module):
    def __init__(self, num_heads=8, head_size=64, scale=None, num_kv_heads=8):
        super(ModelNew, self).__init__()
        self.num_heads=num_heads; self.head_size=head_size
        self.scale=scale or 1.0/(head_size**0.5); self.num_kv_heads=num_kv_heads
    def forward(self, query, key, value):
        S, H, D = query.shape
        q = query.unsqueeze(0); k = key.unsqueeze(0); v = value.unsqueeze(0)
        out = flash_attn_func(q, k, v, softmax_scale=self.scale, causal=True)
        return out.squeeze(0).reshape(S, H*D)
def get_inputs():
    return [torch.randn(83,8,64,dtype=torch.float16,device="cuda") for _ in range(3)]
def get_init_inputs(): return [8,64,None,8]
