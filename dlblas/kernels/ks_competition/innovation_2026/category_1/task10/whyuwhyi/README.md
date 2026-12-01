# Head Compute Mix Backward 优化方案

## 算子说明

本算子手工计算四路 sigmoid mix 的反向传播。默认 `input_mix` 和 `grad_out` 形状均为
`[2,1024,4]`、FP32，`mhc_scale` 为单个 FP32 标量，`mhc_base` 包含 4 个 FP32 值。

```text
z          = input_mix * scale + base
sigmoid    = sigmoid(z)
grad_z     = grad_out * sigmoid * (1 - sigmoid)
grad_input = grad_z * scale
grad_base  = sum_rows(grad_z)
grad_scale = sum_all(grad_z * input_mix)
```

输出包含 `[2,1024,4]` 的 `grad_input_mix`、`[1]` 的 `grad_mhc_scale` 和 `[4]` 的
`grad_mhc_base`。参考实现分别构造 z、sigmoid、grad_z、grad_input，并启动两个独立归约。
优化重点是让逐元素反向与两个参数梯度在同一次输入遍历中完成。

## 通用优化思路

### 逐元素计算与参数归约融合

前两维展平后共有 `N=2048` 行，每行只有 `M=4` 项。通用 kernel 按 `[BR,4]` tile 读取
input 和 grad_out，在寄存器中完成 sigmoid backward：

1. 读取一次 scale 和 4 项 base；
2. 计算 sigmoid 与 `grad_z`；
3. 立即写出 `grad_z*scale`；
4. 沿行方向累计 4 项 `grad_base`；
5. 同时累计标量 `grad_scale`。

输入和 grad_out 均只读取一次，不落地 z、sigmoid 或 grad_z。大多数后端使用单 program
覆盖全部 2048 行，因此参数梯度无需原子加或二次归约。

### 静态行分块

当 `BR<2048` 时，仍保持 grid 为 1；同一个 program 用静态循环依次处理多个 row chunk，
并在寄存器中累加最终参数梯度。这可以降低单次活跃 tile 的寄存器规模，同时保持单写者语义。

P800 路径改为多个 program 并行处理 row block，每块写出 5 个 partial：4 项 base 和 1 项
scale，随后由窄 combine kernel 合并。该结构牺牲一次很小的中间写回，换取更多 XPU cluster
并行度。

### 输出与精度

三个结果位于一块连续 FP32 存储中：先是逐元素梯度，再是 scale 梯度和 4 项 base 梯度。
sigmoid、局部梯度、乘法和所有归约均使用 FP32，最终直接返回三个对应视图。

## 芯片特化

### Ascend 910B3

910B3 使用一个 program 和四个静态 row chunk。

- 配置：`BR=512`、`NCHUNKS=4`、`num_warps=8`、`num_stages=1`；
- 每个 chunk 处理 `[512,4]`；
- 参数梯度跨四个 chunk 保存在寄存器中；
- 最终各参数梯度只写一次。

最终结果为 `0.374710 ms -> 0.222105 ms`，加速比 `1.672x`。

### MetaX C500

C500 使用一个 program 直接覆盖全部 2048 行。

- 配置：`BR=2048`、`num_warps=4`、`num_stages=2`；
- `[2048,4]` tile 一次完成 sigmoid backward；
- 行归约通过转置后的连续维表达；
- 无 atomic 或 combine kernel。

最终结果为 `0.1328 ms -> 0.0352 ms`，加速比 `3.768x`。

### BI-V150

BI-V150 使用完整行 tile 与较高 warp 数。

- 配置：`BR=2048`、`num_warps=8`、`num_stages=1`；
- 单 program 写出全部 8192 项 input 梯度；
- 同时完成 4 项 base 和 1 项 scale 归约；
- 输入与 grad_out 只遍历一次。

最终结果为 `0.346876 ms -> 0.064510 ms`，加速比 `5.377x`。

### Enflame S60

S60 使用固定形状的单 program 直接路径。

- 配置：固定 `2048×4`、`num_warps=2`、`num_stages=1`；
- 无尾部 mask 或循环控制；
- sigmoid、三个梯度计算和归约全部融合；
- 三个输出写入连续 FP32 区域。

最终结果为 `0.3468 ms -> 0.2022 ms`，加速比 `1.725x`。

### ZW810E

ZW810E 使用通用的完整 row tile。

- 配置：`BR=2048`、`num_warps=8`、`num_stages=1`；
- 单次发射完成逐元素梯度和参数梯度；
- 四个 channel 的 base 归约相互独立；
- scale 梯度在 program 内归约为标量。

最终结果为 `0.079111 ms -> 0.019082 ms`，加速比 `4.146x`。

### BW1000

BW1000 使用 wave64 下的单 program 完整归约。

- 配置：`BR=2048`、`num_warps=8`、`num_stages=1`；
- 8 个 wave 分摊 8192 项逐元素计算；
- 不使用全局 partial 或 atomic；
- 参数梯度在最后一次写回。

最终结果为 `0.2138 ms -> 0.0590 ms`，加速比 `3.612x`。

### S5000(PH100)

S5000(PH100) 使用固定形状 direct kernel，并增加 program 内并行度。

- 配置：固定 `2048×4`、`num_warps=16`、`num_stages=1`；
- 无动态边界和无效 lane；
- grad_z 同时服务三个梯度表达式；
- 热路径只执行一个 Triton kernel。

最终结果为 `0.1836 ms -> 0.0679 ms`，加速比 `2.744x`。

### P800

P800 使用两阶段纯 Triton partial + combine 路径。

1. 主 kernel 按 `BN=512` 将 2048 行拆为 4 个 program；
2. 每个 program 写出 input 梯度和 5 个 FP32 partial；
3. combine kernel 对 4 组 partial 求和，得到最终 scale/base 梯度。

两个阶段均使用 `num_warps=1`、`num_stages=1`。四个 channel 显式展开为四条一维向量，
使所有块内归约都沿连续的 512 行执行。

最终结果为 `0.341335 ms -> 0.089347 ms`，加速比 `3.820x`。

### NVIDIA H200

H200 使用固定 `2048×4` 的单 kernel direct 路径。

- 配置：`num_warps=4`、`num_stages=1`；
- 无 row mask、无 chunk 循环；
- grad_input 写回和两个参数归约共享 grad_z；
- 完整执行只需一次 kernel 发射。

最终结果为 `0.085101 ms -> 0.015965 ms`，加速比 `5.330x`。

### MLU590-M9D

MLU590-M9D 使用 KernelSwift 平台生成的分块 Triton kernel。

- 配置：`BLOCK_R=256`、`BLOCK_M=8`、`num_warps=2`、`num_stages=2`；
- 8 个 row block 并行计算 sigmoid backward；
- 每块直接写 grad_input；
- base 与 scale partial 通过 FP32 atomic 累加到最终输出。

平台 40 轮结果通过编译与正确性校验，加速比为 `1.560x`。

## 配置汇总

| 芯片 | 主要结构 | 关键配置 | 加速比 |
|---|---|---|---:|
| Ascend 910B3 | 单 program 静态 chunk | `BR512, chunks4, nw8` | 1.672x |
| MetaX C500 | 单 program 完整归约 | `BR2048, nw4, ns2` | 3.768x |
| BI-V150 | 单 program 完整归约 | `BR2048, nw8` | 5.377x |
| Enflame S60 | 固定形状 direct | `2048x4, nw2` | 1.725x |
| ZW810E | 单 program 完整归约 | `BR2048, nw8` | 4.146x |
| BW1000 | wave64 完整归约 | `BR2048, nw8` | 3.612x |
| S5000(PH100) | 固定形状 direct | `2048x4, nw16` | 2.744x |
| P800 | partial + combine | `BN512, blocks4, nw1` | 3.820x |
| NVIDIA H200 | 固定形状 direct | `2048x4, nw4` | 5.330x |
| MLU590-M9D | atomic 分块归约 | `BR256, BM8, nw2, ns2` | 1.560x |

## 正确性要点

- sigmoid 输入保持 `input_mix*scale+base`；
- `grad_z = grad_out*sigmoid*(1-sigmoid)`；
- grad_input 在 grad_z 上再乘一次 scale；
- grad_base 只沿前两维求和，保留 4 个 channel；
- grad_scale 对 `grad_z*input_mix` 的全部 8192 项求和；
- partial 路径仅改变归约分组，不改变数学表达式；
- 三个输出及全部中间累加均为 FP32。
