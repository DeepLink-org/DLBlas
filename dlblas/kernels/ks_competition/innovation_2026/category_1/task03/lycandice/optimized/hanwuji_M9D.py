"""
在原 main 脚本的基础上增加对寒武纪 MLU 的适配，并使用 Triton 编写高效的因果缩放点积注意力内核。
"""
import math
import torch
import torch_mlu  # noqa: F401  导入后为 PyTorch 注册 MLU 设备及相关算子。
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def causal_sdpa_fwd(
    Q, K, V, Out,
    stride_qh, stride_qt, stride_qd,
    stride_kh, stride_kt, stride_kd,
    stride_vh, stride_vt, stride_vd,
    stride_oh, stride_ot, stride_od,
    T: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_DMODEL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_init = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    # 提示编译器向量化/对齐
    tl.multiple_of(offs_d, 8)
    tl.max_contiguous(offs_d, BLOCK_DMODEL)

    # 预计算掩码（行/列/维）
    mask_m = offs_m < T
    mask_d = offs_d < D
    mask_md = mask_m[:, None] & mask_d[None, :]

    # Load Q [BLOCK_M, BLOCK_DMODEL] 并进行一次性缩放，减少循环内FLOPs
    q_ptrs = Q + h * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
    q = q * SCALE

    # 在线 softmax 统计
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

    # 静态展开遍历 K/V 的块，保持严格边界检查
    for n_start in tl.static_range(0, T, BLOCK_N):
        offs_n = n_start + offs_n_init

        # Load K^T as [BLOCK_DMODEL, BLOCK_N]
        k_t_ptrs = K + h * stride_kh + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_kt
        k_t_mask = (offs_d[:, None] < D) & (offs_n[None, :] < T)
        k_t = tl.load(k_t_ptrs, mask=k_t_mask, other=0.0).to(tl.float32)

        # Compute attention logits [BLOCK_M, BLOCK_N]
        qk = tl.dot(q, k_t)

        # Causal + bounds masks
        mask_k = offs_n[None, :] < T
        causal = offs_n[None, :] <= offs_m[:, None]
        full_mask = mask_m[:, None] & mask_k & causal
        # 使用 -1e30 而非 -inf，避免整行被掩蔽时产生 -inf 的数值不稳定
        qk = tl.where(full_mask, qk, -1e30)

        # Numerically stable streaming softmax
        current_max = tl.max(qk, 1)
        m_i_new = tl.maximum(m_i, current_max)
        alpha = tl.exp(m_i - m_i_new)
        p = tl.exp(qk - m_i_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)

        # Load V as [BLOCK_N, BLOCK_DMODEL]
        v_ptrs = V + h * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd
        v_mask = (offs_n[:, None] < T) & (offs_d[None, :] < D)
        v = tl.load(v_ptrs, mask=v_mask, other=0.0).to(tl.float32)

        # Update accumulator
        pv = tl.dot(p, v)  # [BLOCK_M, BLOCK_DMODEL]
        acc = acc * alpha[:, None] + pv
        m_i = m_i_new

    # Normalize and store
    out = acc / l_i[:, None]
    out_ptrs = Out + h * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od
    tl.store(out_ptrs, out.to(tl.float16), mask=mask_md)


class ModelNew(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64,
                 scale: float = None, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale) if scale is not None else 1.0 / math.sqrt(head_size)
        self.num_kv_heads = num_kv_heads

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor) -> torch.Tensor:
        # 输入:
        # query: [num_tokens, num_heads, head_size]
        # key/value: [num_tokens, num_kv_heads, head_size]
        num_tokens = query.shape[0]

        # 变换为 [B=1, H, T, D]
        q = query.unsqueeze(0).transpose(1, 2)
        k = key.unsqueeze(0).transpose(1, 2)
        v = value.unsqueeze(0).transpose(1, 2)

        # KV 头复用 (与原逻辑相同)
        if self.num_kv_heads != self.num_heads:
            r = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(r, dim=1)
            v = v.repeat_interleave(r, dim=1)

        # 形状与 stride
        B, H, T, D = q.shape  # B 应为 1
        assert B == 1, "当前 Triton 内核实现仅支持 batch=1 (与原始代码一致)。"
        out = torch.empty_like(q)

        # 块参数
        BLOCK_M = 64
        BLOCK_N = 64
        # 选择合适的 BLOCK_DMODEL，使用不超过 128 的 2 的幂，覆盖 head_size
        def next_power_of_2(x):
            p = 1
            while p < x:
                p *= 2
            return p
        BLOCK_DMODEL = min(128, next_power_of_2(D))

        # 启动 Triton 因果注意力前向内核 (每个 head, 每个 query block)
        grid = (triton.cdiv(T, BLOCK_M), H)
        causal_sdpa_fwd[grid](
            q, k, v, out,
            q.stride(1), q.stride(2), q.stride(3),
            k.stride(1), k.stride(2), k.stride(3),
            v.stride(1), v.stride(2), v.stride(3),
            out.stride(1), out.stride(2), out.stride(3),
            T, D, self.scale,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_DMODEL=BLOCK_DMODEL,
            num_warps=4, num_stages=2
        )

        # 与原始代码一致的后处理
        return out.squeeze(0).transpose(0, 1).reshape(
            num_tokens, self.num_heads * self.head_size
        )


def get_inputs():
    # query：[num_tokens, num_heads, head_size]，float16
    # key：[num_tokens, num_kv_heads, head_size]，float16
    # value：[num_tokens, num_kv_heads, head_size]，float16
    num_tokens, num_heads, head_size = 83, 8, 64
    dtype = torch.float16
    query = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="mlu")
    key = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="mlu")
    value = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="mlu")
    return [query, key, value]


def get_init_inputs():
    return [8, 64, None, 8]


if __name__ == "__main__":
    init_inputs = get_init_inputs()
    model = ModelNew(*init_inputs).mlu().eval()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)