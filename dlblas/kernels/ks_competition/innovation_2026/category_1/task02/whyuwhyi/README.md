# Fused MoE 优化方案

## 算子说明

本算子实现带动态路由的 Mixture-of-Experts 前馈网络。默认输入包含 83 个 token，
hidden size 为 128，共有 8 个 expert，每个 expert 的 intermediate size 为 64，路由为
Top-2。输入和输出使用 FP16，router logits 使用 FP32。每个 token 的计算流程为：

1. 对 8 个 router logits 计算 Softmax，并选择分数最高的 2 个 expert；
2. 对两个路由权重重新归一化；
3. 分别执行两个 expert 的 gate、up 和 down 投影；
4. 计算 `SiLU(gate) * up`，再按路由权重合并两个 expert 的结果；
5. 输出形状为 `[83, 128]` 的 FP16 张量。

参考实现按 expert 执行动态 mask、token 收集、矩阵乘、结果散射和加权归约。单次有效计算
规模较小，但动态路由被展开为多个细粒度张量操作；token 复制、布尔索引、中间张量和逐
expert 调度带来的开销高于实际算术量。因此优化重点是消除动态派发和中间张量，并让路由
结果直接驱动 expert 权重读取。

## 通用优化思路

### 以 token 为单位融合完整数据流

多数芯片采用一个 Triton program 处理一个 token。program 一次读取 128 项 hidden state
和 8 项 router logits，在同一 kernel 内完成：

1. 路由分数计算和 Top-2 expert 选择；
2. 两个路由权重的归一化；
3. 两个 expert 的 gate/up 投影；
4. SiLU 激活与逐项乘法；
5. down 投影、路由加权和双 expert 累加；
6. 一次性写回最终 128 项输出。

这种组织不构造 `[T * TopK, H]` 的重复 token，不生成 expert mask，也不需要按 expert
收集和散射 token。两个 expert 的输出在同一个 program 内累加，因此不需要原子加、跨
program 归约或独立的结果合并 kernel。

### Top-2 路由等价变换

Softmax 是严格单调变换，因此 8 个 expert 上的 Top-2 与直接对原始 logits 取 Top-2
完全一致。当最终还要对两个入选权重重新归一化时，全局 Softmax 分母可以消除。设最大的
两个 logit 为 `l0` 和 `l1`，则归一化后的权重可直接写为：

```text
w0 = 1 / (1 + exp(l1 - l0))
w1 = exp(l1 - l0) * w0
```

适合该变换的后端使用固定 Top-2 路由，只计算一次指数；其他后端保留稳定 Softmax，再用
静态展开的两轮最大值选择 expert。最终输出是两个 expert 结果的加权和，交换两个入选项的
次序不会改变结果。

### 融合 gate、up 和 down 投影

`w1` 的前后两半分别存放 gate 和 up 权重。通用 kernel 只读取一次输入向量，分别完成
`[64, 128]` 的 gate/up 点积，并立即计算 `gate * sigmoid(gate) * up`。中间激活随后直接
参与 `[128, 64]` 的 down 投影，不写回全局内存。

每个 token 的两个 expert 依次执行同一段静态数据流，最终输出在 FP32 累加器中合并。
这种方式牺牲了大批量 GEMM 的规则性，但避免了按动态 expert 重排 token 所需的排序、
索引和额外启动，更适合本题 83 个 token、8 个 expert 的小规模形状。

### 权重布局与数据类型

模型参数 `w1`、`w2` 为 FP32，而参考计算会将其转换为输入使用的 FP16。优化实现使用
FP16 连续权重表示，减少一半权重读取流量。多数后端将 `w1` 和 `w2` 放入一块连续存储，
通过常量偏移定位 down 权重，从而减少运行时基址并简化地址计算。

P800 路径进一步将 `w1` 从 `[E, 2I, H]` 转置为 `[E, H, 2I]`，将 `w2` 从
`[E, H, I]` 转置为 `[E, I, H]`，使 gate/up 和 down 都能沿 XPU 的矩阵乘布局使用
`tl.dot`。

### 数值精度

路由 Softmax、点积归约、激活和双 expert 合并均使用 FP32 中间值。路由权重在乘入 expert
结果前按参考语义转换为 FP16，再恢复为 FP32 参与累加；最终输出转换为 FP16。这样既避免
长归约的半精度误差，也保留参考实现中路由权重的舍入行为。

## 芯片特化

### Ascend 910B3

910B3 使用单 token 全融合 Triton kernel，一个 program 完成路由和两个动态 expert 的
全部计算。

- 配置：`num_warps=8`、`num_stages=1`；
- 8 项路由使用稳定 Softmax和静态 Top-2 选择；
- gate、up 和 down 投影使用 FP32 向量归约；
- `w1` 与 `w2` 通过单一 FP16 权重基址访问；
- 83 个 program 提供 token 级并行，同时用较多 warp 分摊 `[64,128]` 与 `[128,64]`
  两组归约。

最终结果为 `6.056970 ms -> 0.113810 ms`，加速比 `53.220x`。

### MetaX C500

C500 保留单 token 单 kernel 结构，动态选择的两个 expert 在 program 内串行计算并在写回前
合并。

- 配置：`num_warps=4`、`num_stages=1`；
- C500 的 64-lane wave 下，4 个 warp 对应 256 个执行 lane，能够覆盖该 kernel 的二维
  点积归约，同时避免 8 warp 带来的资源压力；
- 路由、激活和三次投影均不产生全局中间张量；
- FP16 连续权重降低权重工作集和访存流量；
- 最终只写一次 `[83,128]` 输出。

最终结果为 `2.0913 ms -> 0.0356 ms`，加速比 `58.664x`。

### BI-V150

BI-V150 使用通用单 token 全融合 kernel，但提高 program 内并行度以适配该卡的执行模型。

- 配置：`num_warps=8`、`num_stages=1`；
- 8 warp 用于分摊 gate/up 的 128 项输入归约和 down 的 64 项 intermediate 归约；
- 动态 Top-2 直接确定 expert 权重基址，不进行 token 重排；
- 权重使用单一 FP16 连续存储，避免重复类型转换和额外基址；
- 两个 expert 结果在 FP32 中合并后一次写回。

最终结果为 `2.979382 ms -> 0.103446 ms`，加速比 `28.801x`。

### Enflame S60

S60 使用固定形状的 raw-logit 路由融合 kernel。默认 `TopK=2` 且启用重新归一化，因此直接
从 logits 选择两项，并用两项差值计算最终权重。

- 配置：`num_warps=1`、`num_stages=1`；
- 省去完整 8 项 Softmax 的公共分母和第二轮归一化；
- `H=128`、`I=64`、`E=8` 均作为固定形状展开；
- 单 warp 避免小规模归约中的额外跨 warp 协作；
- 路由、两个 expert 前馈和加权合并仍保持单 kernel。

最终结果为 `5.1716 ms -> 0.2937 ms`，加速比 `17.828x`。

### ZW810E

ZW810E 同样采用 raw-logit Top-2 与 expert 前馈全融合，但使用更多 warp 提高矩阵归约的
并行度。

- 配置：`num_warps=8`、`num_stages=1`；
- 直接比较 8 个 logits，只对最终两项计算归一化指数；
- 固定的 `128 -> 64 -> 128` expert 数据流全部静态展开；
- 两个动态 expert 共用同一输入向量，并在 FP32 中完成最终累加；
- 单 kernel 避免 PPU 上多个小型路由和索引操作的启动开销。

最终结果为 `1.295864 ms -> 0.019749 ms`，加速比 `65.618x`。

### BW1000

BW1000 使用通用的单 token 全融合结构。每个 program 完成稳定 Softmax、Top-2 和两个
expert 的完整前馈。

- 配置：`num_warps=4`、`num_stages=1`；
- 沿 hidden 和 intermediate 连续维读取权重；
- 动态 expert 只改变连续权重块的基址，不生成稀疏调度表；
- 输入、激活和 expert 输出均不在 kernel 之间落地；
- 该结构将原本的动态派发压缩为一次最终输出写回。

最终结果为 `3.4227 ms -> 0.0591 ms`，加速比 `57.312x`。

### S5000(PH100)

S5000(PH100) 使用固定 raw-logit 路由的单 kernel 路径，并通过较高 warp 数覆盖三组向量归约。

- 配置：`num_warps=16`、`num_stages=1`；
- Top-2 权重直接由两个最大 logit 的差计算；
- 8 个 expert、两个入选 expert 和三个投影维度全部编译期固定；
- 输入向量只读取一次，两个 expert 的输出在片上累加；
- 高 warp 配置适配 S5000(PH100) 对较厚 program 的并行度需求。

最终结果为 `3.3305 ms -> 0.0714 ms`，加速比 `46.503x`。

### P800

P800 的 XPU backend 不适合在同一个 program 中混合路由归约、二维点积和激活数据流，
因此采用四阶段纯 Triton 实现：

1. `route`：在 `[128,8]` tile 上计算 Softmax、Top-2 和稀疏路由权重；
2. `gate_up`：遍历 8 个 expert，使用一次 `tl.dot` 同时计算 gate 和 up；
3. `activation`：独立计算 `SiLU(gate) * up`，并提前乘入稀疏路由权重；
4. `down`：对 8 个 expert 执行 `tl.dot`，未入选 expert 因权重为零而自然消除，最后跨
   expert 累加并写回。

expert 阶段采用 `BM=8`、`num_warps=1`、`num_stages=1`。虽然稠密遍历 8 个 expert
增加了算术量，但换取了规则矩阵布局、无动态 expert 寻址的 `tl.dot` 路径，以及更稳定的
XPU lowering。gate/up 与 down 使用预转置的 FP16 权重，token 尾部通过 mask 写回。

最终结果为 `4.434317 ms -> 0.364168 ms`，加速比 `12.177x`。

### NVIDIA H200

H200 使用单 token 全融合 kernel。每个 program 在片上完成 8 expert 路由、Top-2 选择、
两个入选 expert 的 gate/up 投影、SiLU、down 投影和路由加权合并。

- 配置：`num_warps=4`、`num_stages=1`；
- `w1` 和 `w2` 转为 FP16 后拼接为单一连续权重区，降低权重流量并减少 kernel 参数；
- hidden 向量只读取一次，两个动态 expert 通过连续权重块基址直接寻址；
- gate、up 和 down 归约均在 FP32 中完成，路由权重按参考顺序转换后参与累加；
- 路由分数、激活和 expert 输出均不写入全局中间张量，最终只写一次 `[83,128]` 输出。

最终结果为 `1.507862 ms -> 0.016170 ms`，加速比 `93.251x`。融合 kernel 的设备计算
已远低于 reference 的多阶段执行成本，完整时间接近 H200 的启动与同步地板。

### MLU590-M9D

MLU590-M9D 使用 KernelSwift 平台生成的组合实现。平台路径先完成 Softmax、Top-2 和路由
权重归一化，再将 166 个 token-expert 对展开为连续批次，按 expert id 收集相应的 `w1`
与 `w2`，批量完成 gate/up、SiLU、down 投影和 Top-2 合并。

生成代码同时包含一个逐 token-expert 的融合 Triton kernel，配置为
`BLOCK_H=64`、`BLOCK_I=32`、`BLOCK_K=32`、`num_warps=4`、`num_stages=2`；MLU
执行由平台选择其支持的组合张量路径。该版本保持 KernelSwift 的原始生成算法和调度结构。

平台 40 轮结果通过编译与正确性校验，加速比为 `6.530x`。

## 配置汇总

| 芯片 | 主要结构 | 关键配置 | 加速比 |
|---|---|---|---:|
| Ascend 910B3 | 单 token 全融合 | `nw=8, ns=1` | 53.220x |
| MetaX C500 | 单 token 全融合 | `nw=4, ns=1` | 58.664x |
| BI-V150 | 单 token 全融合 | `nw=8, ns=1` | 28.801x |
| Enflame S60 | raw-logit 单 kernel | `nw=1, ns=1` | 17.828x |
| ZW810E | raw-logit 单 kernel | `nw=8, ns=1` | 65.618x |
| BW1000 | 单 token 全融合 | `nw=4, ns=1` | 57.312x |
| S5000(PH100) | raw-logit 单 kernel | `nw=16, ns=1` | 46.503x |
| P800 | 四阶段纯 Triton | `BM=8, nw=1, ns=1` | 12.177x |
| NVIDIA H200 | 单 token 全融合 | `nw=4, ns=1` | 93.251x |
| MLU590-M9D | 平台生成组合路径 | `BH=64, BI=32, BK=32` | 6.530x |

## 正确性要点

- Top-2 expert 选择与对 8 项 Softmax 后选择保持一致；
- `renormalize=True` 时，两个入选权重之和严格归一化为 1；
- 路由权重在乘入 expert 结果前转换为 FP16，与参考舍入顺序一致；
- gate、up、SiLU 和 down 的计算顺序保持不变；
- `w1` 与 `w2` 的参数名称、形状和 expert 布局与 reference 一致；
- 最终输出保持 `[num_tokens, hidden_size]` 形状和 FP16 dtype。
