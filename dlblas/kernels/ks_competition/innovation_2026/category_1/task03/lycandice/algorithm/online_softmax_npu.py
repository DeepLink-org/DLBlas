"""
在昇腾 NPU 上使用 Triton-Ascend 实现分块 online softmax causal attention。

运行方式：python algorithm/online_softmax_npu.py
"""

import torch
import torch.nn as nn
import torch_npu  # noqa: F401  导入后为 PyTorch 注册 NPU 设备及相关算子。
import triton
import triton.language as tl


# 当前内核针对题目的固定输入形状进行特化，避免传递多余的动态参数。
NUM_TOKENS = 83
NUM_HEADS = 8
HEAD_SIZE = 64
# 写成字面量以兼容仓库基准脚本只保留常量赋值的 AST 加载方式。
TOKEN_STRIDE = 512


def get_autotune_configs():
    """生成 Triton-Ascend 支持的 online softmax 调优配置。"""

    # NPU 只搜索 M/N 分块大小和编译器的多缓冲流水选项。
    # num_warps、num_stages 会作为通用配置的默认字段出现在日志中，
    # 但当前 Triton-Ascend 不支持把它们作为 NPU autotune 搜索维度。
    return [
        triton.Config(
            {
                "BLOCK_M": block_m,
                "BLOCK_N": block_n,
                "multibuffer": multibuffer,
            }
        )
        # 当前目标 NPU 已实测能够运行 BLOCK_M=4，因此保留小块候选，
        # 让短序列 causal attention 有机会减少无效 query 行的计算。
        for block_m in (4, 8, 16, 32, 64, 128)
        # BLOCK_N 决定 QK 的列块及 PV 的规约块，使用 16 的整数倍更稳妥。
        for block_n in (16, 32, 64)
        for multibuffer in (False, True)
    ]


class ModelNew(nn.Module):
    """针对连续 NPU FP16 输入 [83, 8, 64] 特化的因果注意力。"""

    def __init__(
        self,
        num_heads: int = NUM_HEADS,
        head_size: int = HEAD_SIZE,
        scale: float = None,
        num_kv_heads: int = NUM_HEADS,
    ):
        super().__init__()
        if (num_heads, head_size, num_kv_heads) != (
            NUM_HEADS,
            HEAD_SIZE,
            NUM_HEADS,
        ):
            raise ValueError(
                "online_softmax_npu 仅支持 "
                "num_heads=8、head_size=64、num_kv_heads=8"
            )

        self.num_heads = num_heads
        self.head_size = head_size
        # 显式判断 None，避免调用方传入 0.0 时被错误替换成默认缩放系数。
        self.scale = scale if scale is not None else 1.0 / (head_size ** 0.5)
        self.num_kv_heads = num_kv_heads

    @staticmethod
    @triton.autotune(
        configs=get_autotune_configs(),
        # 输入形状固定，每个设备只需完成一次候选配置搜索。
        key=[],
    )
    @triton.jit
    def _causal_attention_83_fwd(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        softmax_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """分块加载 K/V，并使用 FP32 online softmax 状态计算注意力。"""

        # 将 query 块和 head 合并到一维 grid，避免依赖 CUDA warp 的二维
        # 调度方式；每个 NPU program 独立完成一个 head 的一个 query 块。
        program_id = tl.program_id(0)
        query_block = program_id // 8
        head = program_id % 8

        offs_m = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, 64)
        valid_m = offs_m < 83

        # Q 只加载一次并在全部 K/V 分块之间复用。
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

        # 最大值、Softmax 分母和输出累加器始终使用 FP32，防止跨块更新时
        # 发生 FP16 溢出或精度快速损失。
        running_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
        running_sum = tl.zeros([BLOCK_M], tl.float32)
        accumulator = tl.zeros([BLOCK_M, 64], tl.float32)

        # 当前 query 块只可能看到它末尾之前的 token，提前截断循环可避免
        # 加载整段未来 K/V；最后一个块再限制到真实序列长度 83。
        tile_end = tl.minimum((query_block + 1) * BLOCK_M, 83)
        for block_start_n in tl.range(0, tile_end, BLOCK_N):
            offs_n = block_start_n + tl.arange(0, BLOCK_N)
            valid_n = offs_n < tile_end

            # 按 [token, dim] 加载 K，再显式转置为 [dim, token]，使
            # Triton-Ascend 能够清楚识别 Q @ K^T 的矩阵布局。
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
            scores = tl.dot(q, tl.trans(k))
            scores *= softmax_scale * 1.4426950408889634

            # 使用有限的大负数屏蔽未来位置，避免部分 NPU 后端对 inf 的
            # 特殊处理；exp2 中这些位置会稳定地下溢为零。
            causal = valid_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
            scores = tl.where(causal, scores, -1.0e6)

            # 将历史块和当前块统一到新的行最大值尺度，再更新 Softmax 分母。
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

            # 先缩放历史累加器，再利用 tl.dot 的第三个参数融合本块 PV 累加。
            # Softmax 权重转为 FP16 后由 NPU 矩阵单元执行乘法，结果累加为 FP32。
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

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        # 题目保证三个输入均为连续 NPU FP16 [83, 8, 64]；热路径中不重复
        # 检查固定约束，以免 Python 侧开销掩盖小尺寸内核的实际性能。
        output = query.new_empty((NUM_TOKENS, TOKEN_STRIDE))

        # 每个 program 负责一个 query 块和一个 head，并补齐成 Triton-Ascend
        # 常用的三维 grid 形式。
        grid = lambda meta: (
            triton.cdiv(NUM_TOKENS, meta["BLOCK_M"]) * NUM_HEADS,
            1,
            1,
        )
        self._causal_attention_83_fwd[grid](
            query,
            key,
            value,
            output,
            self.scale,
        )
        return output


def get_inputs():
    """生成与基准实现形状、类型一致的 NPU 输入。"""

    query = torch.randn(
        NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=torch.float16, device="npu"
    )
    key = torch.randn(
        NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=torch.float16, device="npu"
    )
    value = torch.randn(
        NUM_TOKENS, NUM_HEADS, HEAD_SIZE, dtype=torch.float16, device="npu"
    )
    return [query, key, value]


def get_init_inputs():
    """依次返回 num_heads、head_size、scale 与 num_kv_heads。"""

    return [NUM_HEADS, HEAD_SIZE, None, NUM_HEADS]


if __name__ == "__main__":
    model = ModelNew(*get_init_inputs()).npu().eval()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    # 同步设备，确保脚本退出前暴露所有异步执行错误。
    torch.npu.synchronize()
    print(out.shape)
