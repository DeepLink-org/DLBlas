"""燧原 GCU 平台使用的 PyTorch 基线入口。"""

import torch
import torch_gcu  # noqa: F401  导入后为 PyTorch 注册 GCU 设备及相关算子。

from main import Model, get_init_inputs


def get_inputs():
    """生成与通用基线形状、类型一致的 GCU 输入。"""
    num_tokens, num_heads, head_size = 83, 8, 64
    dtype = torch.float16
    query = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="gcu")
    key = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="gcu")
    value = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="gcu")
    return [query, key, value]


if __name__ == "__main__":
    # 直接运行时完成一次前向计算，用于快速确认 GCU 环境和输出形状。
    model = Model(*get_init_inputs()).to("gcu").eval()
    inputs = get_inputs()
    with torch.no_grad():
        output = model(*inputs)
    print(output.shape)
