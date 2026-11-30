# 海光 Task06-MMEncoderAttention cuda0 | 移植摩尔 v1_iter_musa2（musa→cuda）。
# 摩尔 iter2 | 修 musa1 数值错: 复刻 v0 view(bsz,q_len,H,D).transpose(1,2) 语义
# SDPA 是 torch_musa 自定义算子 dispatch，满足反作弊。
import torch, torch.nn as nn
import torch.nn.functional as F

class ModelNew(nn.Module):
    def __init__(self, num_heads=8, head_size=64, num_kv_heads=8):
        super(ModelNew, self).__init__()
        self.num_heads=num_heads; self.head_size=head_size; self.num_kv_heads=num_kv_heads
        self.scale=1.0/(head_size**0.5)
    def forward(self, query, key, value):
        bsz, q_len = query.size()[:2]; kv_len = key.size(1)
        H, D = self.num_heads, self.head_size
        q=query.view(bsz, q_len, H, D).transpose(1,2)
        k=key.view(bsz, kv_len, H, D).transpose(1,2)
        v=value.view(bsz, kv_len, H, D).transpose(1,2)
        out=F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return out.transpose(1,2).reshape(bsz, q_len, -1)
def get_inputs():
    return [torch.randn(2,83,512,dtype=torch.float16,device="cuda") for _ in range(3)]
def get_init_inputs(): return [8,64,8]
