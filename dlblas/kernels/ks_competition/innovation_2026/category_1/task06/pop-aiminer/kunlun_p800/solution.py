# 昆仑芯 Task06 v1_klx1 | flash_attn 2.4.2 昆仑芯版直连（免 SDPA 的 transpose 链）
import torch, torch.nn as nn
from flash_attn import flash_attn_func


class ModelNew(nn.Module):
    def __init__(self, num_heads=8, head_size=64, num_kv_heads=8):
        super(ModelNew, self).__init__()
        self.num_heads = num_heads; self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = 1.0 / (head_size ** 0.5)

    def forward(self, query, key, value):
        bsz, q_len = query.size()[:2]
        q = query.view(bsz, q_len, self.num_heads, self.head_size)
        k = key.view(bsz, -1, self.num_kv_heads, self.head_size)
        v = value.view(bsz, -1, self.num_kv_heads, self.head_size)
        r = self.num_heads // self.num_kv_heads
        if r != 1:
            k = k.repeat_interleave(r, dim=2)
            v = v.repeat_interleave(r, dim=2)
        out = flash_attn_func(q, k, v)
        return out.reshape(bsz, q_len, -1)


def get_inputs():
    return [torch.randn(2, 83, 512, dtype=torch.float16, device="cuda") for _ in range(3)]


def get_init_inputs():
    return [8, 64, 8]
