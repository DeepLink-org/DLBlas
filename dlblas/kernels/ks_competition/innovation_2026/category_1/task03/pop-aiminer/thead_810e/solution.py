# 海光 Task03-FlexAttention cuda0 | 移植摩尔 v1_iter_musa2（musa→cuda）。
# 摩尔 iter2 | 修 musa1 数值错: reshape(1,H,T,D) 错位重排 -> unsqueeze+transpose 复刻 v0 语义 + 补 scale
import torch, torch.nn as nn
import torch.nn.functional as F

class ModelNew(nn.Module):
    def __init__(self, num_heads=8, head_size=64, scale=None, num_kv_heads=8):
        super(ModelNew, self).__init__()
        self.num_heads=num_heads; self.head_size=head_size
        self.scale=scale or 1.0/(head_size**0.5); self.num_kv_heads=num_kv_heads
    def forward(self, query, key, value):
        T=query.shape[0]; H, D = self.num_heads, self.head_size
        q=query.unsqueeze(0).transpose(1,2); k=key.unsqueeze(0).transpose(1,2); v=value.unsqueeze(0).transpose(1,2)
        out=F.scaled_dot_product_attention(q, k, v, scale=self.scale, is_causal=True)
        return out.squeeze(0).transpose(0,1).reshape(T, H*D)
def get_inputs():
    return [torch.randn(83,8,64,dtype=torch.float16,device="cuda") for _ in range(3)]
def get_init_inputs(): return [8,64,None,8]
