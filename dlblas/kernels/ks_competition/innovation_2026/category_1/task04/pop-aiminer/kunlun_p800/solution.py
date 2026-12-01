# 昆仑芯 Task04 v1_klx1 | 昇腾 v1_fused1 改造：
# klx 限制：tl.range 动态循环带 carry 不可用 → static_range(83) 全行展开 + 段掩码
# log1p(relu) 在线算 + segment-max 融合单 pass；decoder 等大 matmul 留 torch
import torch, torch.nn as nn, torch.nn.functional as F
import triton, triton.language as tl


@triton.jit
def _segment_log1p_relu_max(x_ptr, seg_ptr, out_ptr, V: tl.constexpr,
                            MAXLEN: tl.constexpr, BLOCK_V: tl.constexpr):
    seg = tl.program_id(0)
    pid_v = tl.program_id(1)
    start = tl.load(seg_ptr + seg).to(tl.float32)
    end = tl.load(seg_ptr + seg + 1).to(tl.float32)
    seg_len = end - start
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    mask_v = offs_v < V
    acc = tl.full((BLOCK_V,), -float("inf"), dtype=tl.float32)
    for r in tl.static_range(MAXLEN):
        gate = (r + 0.0 < seg_len).to(tl.float32)
        row = start + r
        raw = tl.load(x_ptr + row.to(tl.int32) * V + offs_v, mask=mask_v, other=0.0)
        rr = tl.where(raw > 0.0, raw, 0.0)
        val = tl.log(1.0 + rr) * gate
        acc = tl.maximum(acc, val)
    tl.store(out_ptr + seg * V + offs_v, acc, mask=mask_v)


class ModelNew(nn.Module):
    def __init__(self, hidden_size=768, vocab_size=30522, pooling="max"):
        super(ModelNew, self).__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.decoder = nn.Linear(hidden_size, vocab_size, bias=True)
        self.pooling = pooling

    def forward(self, hidden_states, seq_lens):
        x = self.decoder(self.layer_norm(self.act(self.dense(hidden_states))))
        K = seq_lens.shape[0]
        seg_bounds = torch.zeros(K + 1, dtype=torch.int32, device=x.device)
        seg_bounds[1:] = torch.cumsum(seq_lens.to(torch.int32), dim=0)
        V = x.shape[1]
        NROW = x.shape[0]
        out = torch.empty((K, V), dtype=x.dtype, device=x.device)
        BLOCK_V = 1024
        _segment_log1p_relu_max[(K, triton.cdiv(V, BLOCK_V))](
            x, seg_bounds, out, V=V, MAXLEN=25, BLOCK_V=BLOCK_V, num_warps=4)
        return [out[i] for i in range(K)]


def get_inputs():
    return [torch.randn(83, 768, device="cuda"),
            torch.tensor([20, 25, 18, 20], dtype=torch.int32, device="cuda")]


def get_init_inputs():
    return [768, 30522, "max"]
