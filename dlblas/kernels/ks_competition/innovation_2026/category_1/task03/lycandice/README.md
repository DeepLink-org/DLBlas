# FlexAttention

## 一、项目用途

本项目面向固定输入规模 [83, 8, 64] 的 causal FlexAttention 前向计算，目标是在保证精度的前提下，降低不同加速器上的端到端延迟。输入为 Q、K、V，输出形状为 [83, 512]。

工具：

- main.py：CUDA 等 GPU 平台的 PyTorch 基线实现。
- main_gcu.py：燧原 GCU 的 PyTorch 基线实现。
- main_mlu.py：寒武纪 MLU 的 PyTorch 基线实现。
- auto_bench.py：统一完成精度校验和性能测试。
- main_npu.py：昇腾 NPU 的 PyTorch 基线实现。
- algorithm/：Triton 算法原型及其自动调优版本。
- **optimized/：针对不同硬件平台选定参数后的最终实现**。

## 二、优化思路和流程

以 PyTorch scaled_dot_product_attention 作为正确性和性能基线，整体优化流程为“算法设计 → 参数搜索 → 最优组合特化 → 精度与性能验收”。具体方法如下：

1. 构建 full_tile 和 online_softmax 两种算法

   输入规模固定为 [83, 8, 64]，序列较短，分块处理 K/V 的 online_softmax 不一定优于一次覆盖全部 K/V 的 full_tile，因此同时实现两条路径，并以实测结果选择算法。

   **（1）full_tile**：将 83 个 K/V token 补齐到 128，每个 Triton program 一次加载完整 K/V 并完成注意力计算。通用调优代码位于 algorithm/full_tile.py 和 algorithm/full_tile_npu.py。（采用平台：NVIDIA v1、海光 BW1000、燧原 S60、天数 BI150、摩尔线程 PH100）

   **（2）online_softmax**：按照 BLOCK_N 分块读取 K/V，使用 FP32 的最大值、归一化分母和输出累加器维护 online softmax 状态，并根据 causal 上界跳过不可见的 K/V。通用调优代码位于 algorithm/online_softmax.py 和 algorithm/online_softmax_npu.py。（采用平台：NVIDIA v2、沐曦 C500、昇腾 910B3、寒武纪 M9D、真武 810E）
2. 使用 Triton 自动调优搜索参数：CUDA 路径通过 triton.autotune 搜索 BLOCK_M、BLOCK_N、num_warps 和 num_stages；昇腾 NPU 路径搜索 BLOCK_M、BLOCK_N 和 multibuffer。
3. 固化最优的“算法 + 参数”组合：根据自动调优日志和 auto_bench.py 的实测结果，在每个平台选择耗时最低的算法及配置，并将相关参数进行固化。（固定形状深度特化：NVIDIA、海光、沐曦、昇腾、燧原、天数、摩尔线程；保留通用尺寸或回退路径：寒武纪、真武）
## 三、环境配置及运行命令

**运行环境需要 Linux、Python、对应加速器版本的 PyTorch，以及该平台可用的 Triton。**

在 Linux 中开启 Triton 自动调优信息输出（只有在需要 triton 自动调优的情况下需要）：

```bash
export TRITON_PRINT_AUTOTUNING=1
```

正确性验证及对比性能实现：

```bash
python3 auto_bench.py --v0_file main.py --v1_file optimized/haiguang_BW1000.py
```

测算其他平台时只需修改对应文件名，各平台最终实现位于 optimized/。

基线文件需要与设备后端一致：CUDA 兼容平台使用 main.py，昇腾使用 main_npu.py，燧原使用 main_gcu.py，寒武纪使用 main_mlu.py。

摩尔线程 PH100 的计算卡环境若找不到 MUSA 依赖库，需要执行：

```bash
export LD_LIBRARY_PATH=/usr/local/musa-4.3.5/lib:$LD_LIBRARY_PATH
```

## 四、性能测试结果

见 [PERFORMANCE.md](PERFORMANCE.md)。
