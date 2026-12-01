"""
在昇腾 NPU 上使用 Triton-Ascend 实现 full-tile causal attention。

运行方式：python algorithm/full_tile_npu.py
"""

import torch
import torch.nn as nn
import torch_npu  # noqa: F401  导入后为 PyTorch 注册 NPU 设备及相关算子。
import triton
import triton.language as tl


# 当前内核针对题目的固定输入形状进行特化，避免向设备传递多余的动态参数。
NUM_TOKENS = 83
NUM_HEADS = 8
HEAD_SIZE = 64
# 写成字面量以兼容仓库基准脚本只保留常量赋值的 AST 加载方式。
TOKEN_STRIDE = 512
BLOCK_N = 128


def get_autotune_configs():
    """生成 Triton-Ascend 支持的 full-tile 调优配置。"""

    # Triton-Ascend 不支持以 num_warps、num_stages 作为调优参数；这里仅搜索
    # query 块大小和 NPU 编译器的多缓冲流水选项。M 维采用 16 的整数倍，
    # 使两次 tl.dot 都能映射到 NPU 的矩阵计算单元。
    return [
        triton.Config(
            {
                "BLOCK_M": block_m,
                "BLOCK_N": BLOCK_N,
                "multibuffer": multibuffer,
            }
        )
        for block_m in (4, 8, 16, 32, 64, 128)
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
                "full_tile_npu 仅支持 num_heads=8、head_size=64、num_kv_heads=8"
            )

        self.num_heads = num_heads
        self.head_size = head_size
        # 显式判断 None，避免调用方传入 0.0 时被错误替换成默认缩放系数。
        self.scale = scale if scale is not None else 1.0 / (head_size ** 0.5)
        self.num_kv_heads = num_kv_heads

    @staticmethod
    @triton.autotune(
        configs=get_autotune_configs(),
        # 内核只支持固定形状，因此每个设备仅需完成一次候选配置搜索。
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
        """融合完成 QK、因果掩码、Softmax 与 PV 计算。"""

        # 使用一维 grid 并在内核中解码 query 块与 head。该布局不依赖 CUDA
        # warp 的二维调度语义，更适合 Triton-Ascend 的 NPU 核心调度方式。
        program_id = tl.program_id(0)
        query_block = program_id // 8
        head = program_id % 8

        offs_m = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, 64)
        valid_m = offs_m < 83
        valid_n = offs_n < 83

        # 输入连续存储为 [token, head, dim]，token/head 步长分别为 512/64。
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

        # Triton-Ascend 的矩阵乘示例采用 [token, dim] 加载 K，再显式转置为
        # [dim, token]。这样可让编译器清楚识别 Q @ K^T 的矩阵布局。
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

        # 先乘注意力缩放系数和 log2(e)，随后使用 NPU 支持的 exp2 完成
        # Softmax。使用有限的大负数可避免部分 NPU 后端对 inf 的特殊处理。
        scores *= softmax_scale * 1.4426950408889634
        causal = valid_n[None, :] & (offs_n[None, :] <= offs_m[:, None])
        scores = tl.where(causal, scores, -1.0e6)
        row_max = tl.max(scores, axis=1)
        probabilities = tl.math.exp2(scores - row_max[:, None])
        row_sum = tl.sum(probabilities, axis=1)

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

        # 输入固定为 FP16；将 Softmax 权重降为 FP16 后由 NPU 矩阵单元执行
        # PV，tl.dot 的累加结果仍保持 FP32，最后再统一归一化并写回 FP16。
        output = tl.dot(probabilities.to(tl.float16), v)
        output /= row_sum[:, None]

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
        # 检查固定约束，避免 Python 侧校验掩盖小尺寸融合内核的实际性能。
        output = query.new_empty((NUM_TOKENS, TOKEN_STRIDE))

        # 每个 program 负责一个 query 块和一个 head；补齐为三维 grid 以匹配
        # Triton-Ascend 示例中的标准 NPU 启动形式。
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
