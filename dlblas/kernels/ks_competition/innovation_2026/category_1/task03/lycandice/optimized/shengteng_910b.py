"""
昇腾 910B3
性能数据：—（代码变更后待重新测试）
"""
import torch
import torch.nn as nn
import torch_npu  # noqa: F401  导入后为 PyTorch 注册 NPU 设备接口。
import triton
import triton.language as tl


# 保留 NVIDIA v2 的 online softmax 分块尺寸，只将固定启动参数适配为
# Triton-Ascend autotune 支持的 BLOCK_M、BLOCK_N 与 multibuffer。
# 1.15
QUERY_BLOCK_SIZE = 8
KEY_BLOCK_SIZE = 64
MULTIBUFFER = False
NUM_PROGRAMS_PER_HEAD = 11

class ModelNew(nn.Module):
    """固定形状的 NPU v2 online softmax attention。"""

    def __init__(self, num_heads: int = 8, head_size: int = 64,
                 scale: float = None, num_kv_heads: int = 8):
        super().__init__()

    @staticmethod
    @triton.jit
    def _causal_attention_83_online_fwd(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """分块加载 K/V，并使用 FP32 online softmax 计算 causal attention。"""

        # 将 query block 和 head 扁平化到一维 grid，适配 NPU program 调度。
        program_id = tl.program_id(0)
        query_block = program_id // 8
        head = program_id % 8
        offs_m = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, 64)
        valid_m = offs_m < 83

        # Q 在所有 K/V 分块之间复用；固定布局为 [token, head, dim]。
        q_offsets = (
            offs_m[:, None] * 512
            + head * 64
            + offs_d[None, :]
        )
        q = tl.load(
            q_ptr + q_offsets,
            mask=valid_m[:, None],
            other=0.0,
        )

        # online softmax 的最大值、归一化分母和输出累加器保持 FP32 精度。
        running_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
        running_sum = tl.zeros([BLOCK_M], tl.float32)
        accumulator = tl.zeros([BLOCK_M, 64], tl.float32)

        # causal 上界同时限制循环次数和 load mask，避免读取未来 K/V。
        tile_end = tl.minimum((query_block + 1) * BLOCK_M, 83)
        for block_start_n in tl.range(0, tile_end, BLOCK_N):
            offs_n = block_start_n + tl.arange(0, BLOCK_N)
            valid_n = offs_n < tile_end

            # NPU 按 [token, dim] 加载 K，再显式转置为 QK 所需布局。
            k_offsets = (
                offs_n[:, None] * 512
                + head * 64
                + offs_d[None, :]
            )
            k = tl.load(
                k_ptr + k_offsets,
                mask=valid_n[:, None],
                other=0.0,
            )

            # 0.18033688 = 1/sqrt(64) * log2(e)，使用 exp2 加速 Softmax。
            scores = tl.dot(q, tl.trans(k)) * 0.18033688011112042
            causal = valid_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
            scores = tl.where(causal, scores, -1.0e6)

            # 将历史状态缩放到新最大值下，再合并当前 K/V 分块。
            block_max = tl.max(scores, axis=1)
            new_max = tl.maximum(running_max, block_max)
            history_scale = tl.math.exp2(running_max - new_max)
            probabilities = tl.math.exp2(scores - new_max[:, None])
            running_sum = (
                running_sum * history_scale
                + tl.sum(probabilities, axis=1)
            )

            v_offsets = (
                offs_n[:, None] * 512
                + head * 64
                + offs_d[None, :]
            )
            v = tl.load(
                v_ptr + v_offsets,
                mask=valid_n[:, None],
                other=0.0,
            )
            # 利用 tl.dot 的第三个参数融合历史缩放与当前 PV 累加。
            accumulator *= history_scale[:, None]
            accumulator = tl.dot(
                probabilities.to(tl.float16),
                v,
                accumulator,
            )
            running_max = new_max

        output = accumulator / running_sum[:, None]
        out_offsets = (
            offs_m[:, None] * 512
            + head * 64
            + offs_d[None, :]
        )
        tl.store(
            out_ptr + out_offsets,
            output,
            mask=valid_m[:, None],
        )

    def _launch_kernel(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """使用 NPU autotune 支持的固定参数启动 v2 Triton 内核。"""

        self._causal_attention_83_online_fwd[
            (NUM_PROGRAMS_PER_HEAD * 8, 1, 1)
        ](
            query,
            key,
            value,
            output,
            BLOCK_M=QUERY_BLOCK_SIZE,
            BLOCK_N=KEY_BLOCK_SIZE,
            multibuffer=MULTIBUFFER,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        # 每次前向计算独立创建输出，并直接启动 Triton 内核。
        output = query.new_empty((83, 512))
        self._launch_kernel(query, key, value, output)
        return output


def get_inputs():
    # 与基准实现保持相同的随机数生成顺序、固定形状和 FP16 类型，仅替换设备。
    query = torch.randn(83, 8, 64, dtype=torch.float16, device="npu")
    key = torch.randn(83, 8, 64, dtype=torch.float16, device="npu")
    value = torch.randn(83, 8, 64, dtype=torch.float16, device="npu")
    return [query, key, value]


def get_init_inputs():
    # 依次对应 num_heads、head_size、scale、num_kv_heads。
    return [8, 64, None, 8]
