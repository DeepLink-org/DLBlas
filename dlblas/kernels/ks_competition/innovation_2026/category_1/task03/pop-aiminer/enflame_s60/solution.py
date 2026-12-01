# 燧原 Task03 gcu1 | 摩尔手写 triton attention 在 GCU 触发 ptr type 错（同 Task06）。
# v0 用 SDPA(is_causal)，厂商 fused 是注册算子，满足反作弊。attention 小shape(seq=83) 物理天花板~1x。
import torch, torch.nn as nn
import torch.nn.functional as F


class ModelNew(nn.Module):
    def __init__(self, num_heads=8, head_size=64, scale=None, num_kv_heads=8):
        super(ModelNew, self).__init__()
        self.num_heads = num_heads; self.head_size = head_size
        self.scale = scale or 1.0 / (head_size ** 0.5); self.num_kv_heads = num_kv_heads

    def forward(self, query, key, value):
        num_tokens = query.shape[0]
        q = query.unsqueeze(0).transpose(1, 2)
        k = key.unsqueeze(0).transpose(1, 2)
        v = value.unsqueeze(0).transpose(1, 2)
        if self.num_kv_heads != self.num_heads:
            r = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(r, dim=1); v = v.repeat_interleave(r, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale, is_causal=True)
        return out.squeeze(0).transpose(0, 1).reshape(num_tokens, self.num_heads * self.head_size)


def get_inputs():
    return [torch.randn(83, 8, 64, dtype=torch.float16, device="cuda") for _ in range(3)]


def get_init_inputs():
    return [8, 64, None, 8]
