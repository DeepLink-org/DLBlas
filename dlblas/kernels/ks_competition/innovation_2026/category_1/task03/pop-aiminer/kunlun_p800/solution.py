# 昆仑芯 Task03 v1_klx1 | flash_attn 2.4.2 昆仑芯版 causal 直连（免 SDPA 的 transpose 链）
import torch, torch.nn as nn
from flash_attn import flash_attn_func


class ModelNew(nn.Module):
    def __init__(self, num_heads=8, head_size=64, scale=None, num_kv_heads=8):
        super(ModelNew, self).__init__()
        self.num_heads = num_heads; self.head_size = head_size
        self.scale = scale or 1.0 / (head_size ** 0.5)
        self.num_kv_heads = num_kv_heads

    def forward(self, query, key, value):
        num_tokens = query.shape[0]
        r = self.num_heads // self.num_kv_heads
        if r != 1:
            key = key.repeat_interleave(r, dim=1)
            value = value.repeat_interleave(r, dim=1)
        out = flash_attn_func(query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0),
                              causal=True)
        return out.squeeze(0).reshape(num_tokens, self.num_heads * self.head_size)


def get_inputs():
    return [torch.randn(83, 8, 64, dtype=torch.float16, device="cuda") for _ in range(3)]


def get_init_inputs():
    return [8, 64, None, 8]
