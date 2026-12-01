# Grouped Top-K 优化方案

## 算子说明

本算子完成 MoE 路由中的分组 Top-K 选择。默认输入包含 83 个 token、256 个 expert，
expert 被划分为 8 组、每组 32 个。每个 token 先计算路由分数，再选择分数最高的 4 个组，
仅在这些组中选择 8 个 expert，最后对所选权重进行归一化并输出：

- `topk_weights`：形状 `[83, 8]`，FP32；
- `topk_ids`：形状 `[83, 8]`，INT32。

参考实现依次执行概率变换、组内最大值、组 Top-K、掩码构造、expert Top-K 和权重归一化。
这些阶段的数据规模很小，但会产生多个临时张量和多次 kernel 启动，因此主要优化目标不是
增加计算吞吐，而是融合数据流并减少全局内存往返。

## 通用优化思路

### 行级全流程融合

通用实现让一个 Triton program 处理一个 token。program 一次读取该 token 的 256 个
FP32 logit，并按 `[8, 32]` 解释为组和组内 expert 两个维度，在寄存器或片上存储中完成：

1. Softmax 或 Sigmoid 分数变换；
2. 每组 32 个 expert 的最大值归约；
3. 迭代选择 4 个候选组；
4. 屏蔽未选组并迭代选择 8 个 expert；
5. 对 8 个权重求和并归一化；
6. 写回 FP32 权重和 INT32 expert 编号。

组分数、组掩码和 256 项候选向量均不写回全局内存。相较于逐阶段实现，融合路径只读取
一次 `gating_output`，最终只写两个紧凑输出。

### 利用 Softmax 的等价变换

在 `scoring_func="softmax"` 且最终进行归一化时，全局 Softmax 的公共分母不会改变组内
最大值和 expert 排序。选出 8 个 expert 后再次归一化，也等价于直接对这 8 个 logit 做
Softmax。因此适合的后端可以直接在原始 logit 上完成分组选择和 Top-K，只在最终 8 项上
计算指数与归一化，从而减少一次 256 项指数和除法。

Sigmoid 路径不具备相同的公共分母消除关系，仍在选择前逐项计算 Sigmoid。`renormalize`
和 `routed_scaling_factor` 均保留为编译期分支，避免为默认配置引入额外运行时判断。

### 稳定 Top-K 与索引精度

权重使用 FP32 完成指数、求和和归一化。Top-K 在数值相同时优先选择较小的 expert 编号，
保证 INT32 索引输出稳定。CUDA-like 实现将正 FP32 分数的位模式与反向索引组合为排序键，
一次归约同时得到最大值和最小下标；其他后端使用显式最大值与索引比较实现相同顺序。

### 紧凑输出布局

多数实现将 FP32 权重区和 INT32 索引区放在同一块等宽底层存储中，再分别返回正确 dtype
的视图。这样 kernel 只需要一个输出基址，同时仍保持两个输出的形状、类型和内容不变。
对不适合指针位转换的后端则使用两个独立输出指针。

### 静态展开

`topk_group=4`、`topk=8` 和每组 32 个 expert 均为固定小维度。选择循环使用静态展开，
让编译器看到完整的比较与归约数据流，避免通用动态循环和动态掩码开销。尾部 token 只在
一次处理多个 token 的实现中使用边界 mask。

## 芯片特化

### Ascend 910B3

910B3 使用专用的多 token 融合 kernel。每个 program 处理 8 个 token，形成
`[8, 256]` logit tile，并在同一 program 内完成组归约、组选择、expert 选择和最终归一化。

- 配置：`BLOCK_T=8`、`num_warps=1`、`num_stages=1`；
- Softmax 路径直接对最终 8 个 logit 计算指数与归一化；
- 通过反向索引归约实现相同分数下的小编号优先；
- FP32 权重和 INT32 索引使用独立输出指针，适配 NPU 后端的类型与存储 lowering；
- 83 个 token 只需 11 个 program，降低 910B3 较高的启动和 program 调度成本。

最终结果为 `0.639940 ms -> 0.122680 ms`，加速比 `5.176x`。

### MetaX C500

C500 使用单 token、单 kernel 的 `[8, 32]` 二维寄存器布局。每个 program 完整处理
256 个 expert，选择循环全部静态展开。

- 配置：`num_warps=1`、`num_stages=1`；
- 分数与索引组合为 64 位排序键，组选择和 expert 选择均使用单次最大值归约；
- 两种 dtype 输出采用紧凑的单基址布局；
- 固定小归约使用静态数据流，适配 MACA 后端的 64-lane wave 和编译方式；
- 单 kernel 结构使该题接近 C500 的短 kernel 固定成本。

最终结果为 `0.2354 ms -> 0.0348 ms`，加速比 `6.765x`。

### BI-V150

BI-V150 沿用单 token 全融合结构，一个 program 读取连续的 256 个 FP32 logit，并在片上
完成全部选择与归一化。

- 配置：`num_warps=1`、`num_stages=1`；
- 使用 `[8, 32]` 组布局和静态 Top-K 循环；
- 权重与索引共用紧凑输出存储，减少运行参数和写回基址；
- 仅沿 expert 连续维读取，避免 BI-V150 对跨步访问的高额损失；
- 数据规模小于 L2 和 shared memory 容量，瓶颈主要是启动而非带宽。

最终结果为 `0.443455 ms -> 0.067584 ms`，加速比 `6.562x`。

### Enflame S60

S60 使用适配 12-lane warp 的固定形状单 kernel。该路径在 Softmax + 最终归一化配置下
直接使用原始 logit 排序，只对最终 8 项计算 Softmax。

- 配置：`num_warps=1`、`num_stages=1`；
- 组选择和 expert 选择使用带左侧优先规则的 `argmax`；
- 避免在该后端上代价较高的打包 INT64 归约；
- 256 项候选、4 个组选择结果和 8 个最终结果全部保留在片上；
- 单 warp 避免 12-lane 执行模型下额外的跨 warp 归约。

最终结果为 `0.5287 ms -> 0.2488 ms`，加速比 `2.125x`。

### ZW810E

ZW810E 使用通用的单 token 全融合 kernel，沿连续 expert 维完成一次载入和全部静态归约。

- 配置：`num_warps=1`、`num_stages=1`；
- 使用 FP32 位模式与反向索引组成稳定排序键；
- 采用紧凑单基址输出布局；
- 83 个 token 对应 83 个独立 program，能够覆盖该卡的 64 个 CU；
- 单 kernel 时间已接近该平台的小算子运行地板。

最终结果为 `0.144999 ms -> 0.019214 ms`，加速比 `7.546x`。

### BW1000

BW1000 采用 wave64 下的单 token 全融合结构。虽然该卡的矩阵 kernel 通常偏好更多 warp，
本题每行只有 256 个 FP32 元素，单 warp 可以避免额外同步和资源占用。

- 配置：`num_warps=1`、`num_stages=1`；
- 一次连续读取 256 个 expert，全部中间量留在寄存器中；
- 打包排序键同时实现最大值选择和稳定下标；
- 权重与索引使用单输出基址，减少短 kernel 的参数开销；
- 计算量很小，优化重点是保持单 kernel 和最少全局流量。

最终结果为 `0.3563 ms -> 0.0635 ms`，加速比 `5.659x`。

### S5000(PH100)

S5000(PH100) 使用单 token 全融合 kernel。与该卡大矩阵 tile 偏好更多 warp 不同，本题是小规模
归约，单 warp 能以更低的同步和资源成本完成全部选择。

- 配置：`num_warps=1`、`num_stages=1`；
- 使用 `[8, 32]` 二维分组和静态 4 组、8 expert 选择；
- 不生成组分数、mask 或 masked score 等全局临时张量；
- 采用紧凑输出布局，最终只写 664 个权重和 664 个索引元素；
- 单 kernel 路径主要受 S5000(PH100) 的启动固定项限制。

最终结果为 `0.2728 ms -> 0.0715 ms`，加速比 `3.815x`。

### P800

P800 的 XPU backend 对窄轴二维归约和部分复杂 tile 的 lowering 与 CUDA-like 后端不同，
因此采用四个小型 Triton kernel 的分阶段结构，而不是强行使用单 kernel 二维归约：

1. `group_max`：对每个组的 32 个 expert 使用显式 `maximum` 树；
2. `group_pick`：按 token block 选择 4 个组并生成 8 项组掩码；
3. `expert_pick`：在候选 expert 中稳定选择 8 个索引；
4. `normalize`：根据索引重新读取 8 个 logit 并完成最终 Softmax。

token 方向使用 `BM=128`，使 83 个 token 的组选择和归一化各由一个 program 覆盖。
组分数使用转置后的连续布局，避免对宽度 8 或 32 的窄轴直接调用二维 reduction。该结构
增加了阶段数，但换取了稳定的 XPU 编译和更高的 token 方向并行度。

最终结果为 `0.476834 ms -> 0.389190 ms`，加速比 `1.225x`。

### NVIDIA H200

H200 使用单 token、单 kernel 的完整融合路径。每个 program 一次读取 256 个 FP32 logit，
在寄存器中完成 Softmax、8 组最大值、4 组筛选、8 expert Top-K 和最终归一化。

- 配置：`num_warps=1`、`num_stages=1`；
- 83 个 token 对应 83 个独立 program，适合本题较小的行级工作量；
- 正浮点位模式与反向 expert 编号组成 64 位排序键，同时保证最大分数与同分小编号优先；
- FP32 权重和 INT32 expert 编号使用紧凑的单输出基址，减少启动参数和写回流量；
- 所有候选分数、掩码和 Top-K 中间结果均保留在片上，不生成全局临时张量。

最终结果为 `0.179735 ms -> 0.016410 ms`，加速比 `10.953x`。单 kernel 已接近
H200 的短算子运行地板。

### MLU590-M9D

MLU590-M9D 使用 KernelSwift 平台生成的组合实现。平台路径保留 PyTorch 的 Softmax 和
最终 Top-K/归一化，并以 Triton kernel 融合组最大值、候选组选择和未选组屏蔽。

- Triton kernel 一个 program 处理一个 token；
- 组维采用 `BLOCK_G=8`，组内 32 个 expert 采用 `BLOCK_P=32`；
- 配置为 `num_warps=2`、`num_stages=2`；
- 组最大值和 4 个候选组选择在 kernel 内完成；
- 写回屏蔽结果时仅重新读取已选组的数据，未选位置直接写为负无穷，供后续 Top-K 使用。

平台 40 轮结果通过编译与正确性校验，加速比为 `1.469x`。

## 配置汇总

| 芯片 | 主要结构 | 关键配置 | 加速比 |
|---|---|---|---:|
| Ascend 910B3 | 8 token 单 kernel | `BT=8, nw=1, ns=1` | 5.176x |
| MetaX C500 | 单 token 单 kernel | `[8,32], nw=1, ns=1` | 6.765x |
| BI-V150 | 单 token 单 kernel | `[8,32], nw=1, ns=1` | 6.562x |
| Enflame S60 | logits 直选单 kernel | `argmax, nw=1, ns=1` | 2.125x |
| ZW810E | 单 token 单 kernel | `[8,32], nw=1, ns=1` | 7.546x |
| BW1000 | 单 token 单 kernel | `[8,32], nw=1, ns=1` | 5.659x |
| S5000(PH100) | 单 token 单 kernel | `[8,32], nw=1, ns=1` | 3.815x |
| P800 | 四阶段 Triton | `BM=128` | 1.225x |
| NVIDIA H200 | 单 token 单 kernel | `[8,32], nw=1, ns=1` | 10.953x |
| MLU590-M9D | 平台生成组合路径 | `BG=8, BP=32, nw=2, ns=2` | 1.469x |

## 正确性要点

- Softmax 与 Sigmoid 两种计分方式均保留；
- `renormalize` 和 `routed_scaling_factor` 的语义与 reference 一致；
- FP32 权重按允许误差校验，INT32 expert 编号保持逐元素一致；
- 相同分数采用较小 expert 编号优先，避免 Top-K 顺序不稳定；
- 输出形状固定为 `[num_token, topk]`，不读取与路由计算无关的 hidden feature 内容。
