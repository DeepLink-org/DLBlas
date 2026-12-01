# Flex Attention 优化方案

## 算子说明

本算子实现短序列多头因果注意力。默认输入 `query`、`key` 和 `value` 的形状均为
`[83, 8, 64]`，数据类型为 FP16；8 个 query head 与 8 个 KV head 一一对应，缩放系数
为 `1 / sqrt(64)`。计算过程为：

```text
scores = query @ key^T / sqrt(64)
scores = causal_mask(scores)
prob   = softmax(scores)
output = prob @ value
```

参考实现先将三个输入从 `[T,H,D]` 转换为 `[1,H,T,D]`，再调用通用的 scaled dot
product attention，最后执行 squeeze、transpose 和 reshape，返回 `[83,512]` 的 FP16
输出。

本题序列长度只有 83，完整单头注意力矩阵仅有 `83 x 83` 项。优化重点不是长序列下的复杂
分块，而是让短序列 QK、因果掩码、Softmax 和 PV 在尽可能少的 kernel 内完成，并直接利用
原始 `[T,H,D]` 布局，消除外部转置和中间注意力张量。

## 通用优化思路

### 直接使用输入和输出布局

输入 `[T,H,D]` 与输出 `[T,H*D]` 在物理内存中都按以下偏移连续存放：

```text
offset = token * H * D + head * D + channel
```

因此 Triton kernel 可以直接从原始 query、key、value 读取，不需要先构造 `[H,T,D]`
张量；最终结果也可直接写入展平的 `[T,H*D]` 输出。kernel 对每个 head 独立寻址，query
方向再按 `BLOCK_M` 切分。

### 短序列单块注意力

多数后端将 key 维补齐到 `BN=128`，一个 program 一次覆盖全部 83 个 key。对一个 query
tile，kernel 完整执行：

1. 读取 `[BM,64]` 的 query；
2. 以转置地址模式直接读取 `[64,128]` 的 key；
3. 使用 `tl.dot` 计算 `[BM,128]` 的 QK 分数；
4. 融合缩放、因果 mask 和稳定 Softmax；
5. 读取 `[128,64]` 的 value，并使用第二次 `tl.dot` 计算输出；
6. 只写回 `token < 83` 的有效行。

由于全部 key 都在一个 tile 内，不需要为每行维护跨 key block 的在线最大值、指数和与输出
累加器，也不会把 QK 分数或 Softmax 概率写回全局内存。

### 因果掩码融合

query 的逻辑下标为 `m`，key 的逻辑下标为 `n`。QK 计算完成后直接保留 `n <= m` 且
`n < 83` 的位置，其余位置在寄存器中替换为负无穷。这样 causal mask 不形成独立张量，
补齐到 128 的 key 也不会参与 Softmax。

Softmax 先逐行减去最大值，再计算指数和归一化，避免 FP16 输入在指数阶段溢出。概率在参与
PV 矩阵乘前转换为 value 的 dtype，输出累加保持 FP32，最后转换回 FP16。

### Query tile 与并行度

`BLOCK_M` 同时决定单 program 的矩阵形状、寄存器压力和 grid 大小：

- 较小的 `BM` 产生更多 program，可提高多计算单元覆盖率，但会重复读取 K/V；
- 较大的 `BM` 提高 K/V 复用并减少 program 数，但扩大 QK、概率和输出的存活 tile；
- `num_warps` 需要与后端 warp/wave 宽度和 `BM x 128` 的归约规模共同调节。

因此各芯片使用相同算法，但保留独立的 `BM` 与 warp 配置，而不是直接迁移某一张卡的参数。

### 分段矩阵路径

当后端无法在同一 kernel 中稳定组合 `tl.dot` 与 Softmax reduction 时，仍保持纯 Triton，
但将计算拆为 QK、Softmax 和 PV 三段。中间张量按 `[H,128,128]` 连续存放，使两个矩阵
kernel 都能使用规则 `tl.dot`，Softmax kernel 则只负责逐行归约和因果 mask。

## 芯片特化

### Ascend 910B3

910B3 使用一次覆盖全部 key 的融合注意力 kernel，每个 program 处理一个 head 的 32 个
query token。

- 配置：`BM=32`、`BN=128`、`num_warps=8`、`num_stages=1`；
- 每个 head 产生 3 个 query tile，总计 24 个 program；
- QK、因果 Softmax 和 PV 全部在同一个 program 内完成；
- K 直接按 `[D,BN]` 地址模式读取，不生成显式转置；
- 8 warp 为两次矩阵计算和逐行 Softmax 提供较高的 program 内并行度。

最终结果为 `0.353005 ms -> 0.146390 ms`，加速比 `2.411x`。

### MetaX C500

C500 采用 `BM=32` 的单 kernel 路径，在 query 并行度、K/V 复用和寄存器占用之间取得平衡。

- 配置：`BM=32`、`BN=128`、`num_warps=2`、`num_stages=1`；
- 64-lane wave 下两个 warp 覆盖一个中等大小 query tile；
- 每个 head 由 3 个 program 处理，避免单个 `BM=128` tile 的高寄存器压力；
- QK 与 PV 均使用 `tl.dot`，Softmax 在两次 dot 之间完成；
- 输入和输出始终保持原始连续布局，不执行外部 layout 变换。

最终结果为 `0.2865 ms -> 0.0361 ms`，加速比 `7.939x`。

### BI-V150

BI-V150 增大 query tile，并使用更多 warp 覆盖每个 program 的矩阵和归约数据流。

- 配置：`BM=64`、`BN=128`、`num_warps=8`、`num_stages=1`；
- 每个 head 只需 2 个 query tile，总计 16 个 program；
- 较大的 `BM` 提高单次载入 K/V 后的 query 复用；
- 8 warp 分摊 `64 x 128` QK、逐行 Softmax 和 `64 x 64` PV；
- 因果 mask 和尾部 token mask 均在 kernel 内完成。

最终结果为 `0.146383 ms -> 0.072090 ms`，加速比 `2.031x`。

### Enflame S60

S60 使用每个 head 一个 program 的整段 query tile，将 83 个 query 一次补齐到 128。

- 配置：`BM=128`、`BN=128`、`num_warps=1`、`num_stages=1`；
- grid 仅包含 8 个 head program，最大限度复用单头 K/V；
- 逻辑 mask 同时排除无效 query、无效 key 和因果上三角区域；
- 单 warp 避免该后端上额外的跨 warp 归约开销；
- QK、Softmax 和 PV 保持单 kernel，不生成全局注意力矩阵。

最终结果为 `0.2404 ms -> 0.2218 ms`，加速比 `1.137x`。

### ZW810E

ZW810E 选择较小 query tile，通过更多独立 program 提高 PPU 计算单元覆盖率。

- 配置：`BM=16`、`BN=128`、`num_warps=4`、`num_stages=1`；
- 每个 head 产生 6 个 query tile，总计 48 个 program；
- 较小的 QK tile控制寄存器占用，同时保留完整 key 维；
- 4 warp 用于两次 `tl.dot` 和 16 行 Softmax；
- 最终输出直接按 `[T,H*D]` 写回，不增加转置 kernel。

最终结果为 `0.046420 ms -> 0.019486 ms`，加速比 `2.382x`。

### BW1000

BW1000 使用 wave64 下的 `BM=32` 单 kernel 注意力结构。

- 配置：`BM=32`、`BN=128`、`num_warps=2`、`num_stages=1`；
- 每个 program 同时保留 QK tile、Softmax 行状态和 PV 输出累加器；
- 两个 wave 在保持较低资源占用的同时覆盖 32 行 query；
- K/V 沿 head channel 的连续维读取，并在三个 query tile 间由缓存层复用；
- 不写回 `[83,83]` 注意力矩阵或概率矩阵。

最终结果为 `0.1565 ms -> 0.0599 ms`，加速比 `2.547x`。

### S5000(PH100)

S5000(PH100) 使用每个 head 一个大 query tile，并通过高 warp 数提高单 program 内并行度。

- 配置：`BM=128`、`BN=128`、`num_warps=32`、`num_stages=1`；
- 8 个 program 分别覆盖 8 个 attention head；
- 一个 program 内完成完整的 `128 x 128` QK 和 `128 x 64` PV；
- 高 warp 配置用于分摊较大的矩阵 tile 与 Softmax reduction；
- 83 行有效输出通过 mask 写回，其余补齐行不影响结果。

最终结果为 `0.0979 ms -> 0.0747 ms`，加速比 `1.323x`。

### P800

P800 使用 QK、Softmax、PV 三阶段纯 Triton 路径。序列长度补齐到 `BT=128`，每个阶段
均以 8 个 head 为 grid。

1. `qk`：按回绕后的连续索引读取 Q/K，使用 `tl.dot` 生成 FP32
   `[8,128,128]` 分数；
2. `softmax`：使用逻辑 token 下标施加 padding 与 causal mask，执行稳定逐行 Softmax，
   并将概率转换为 FP16；
3. `pv`：读取概率和 V，使用第二次 `tl.dot` 生成输出，只写回前 83 行。

三个阶段均使用 `num_warps=1`、`num_stages=1`。拆分后矩阵 kernel 内不包含 reduction，
Softmax kernel 内不包含 dot，适配 XPU backend 的 lowering 约束；中间分数保持 FP32，概率
使用 FP16，兼顾数值稳定性和 PV 输入布局。

最终结果为 `0.289198 ms -> 0.080992 ms`，加速比 `3.571x`。

### NVIDIA H200

H200 使用 `BM=64` 的单块融合注意力 kernel。每个 program 一次覆盖一个 head 的 64 个
query 和补齐到 128 的全部 key，在片上连续完成 QK、缩放、因果 Softmax 和 PV。

- 配置：`BM=64`、`BN=128`、`num_warps=4`、`num_stages=1`；
- 每个 head 使用两个 query tile，8 个 head 共 16 个 program；
- 较大的 query tile 在两次矩阵计算间复用 K/V，并减少 program 调度数量；
- Q、K、V 直接按 `[T,H,D]` 原始布局读取，输出直接写为 `[T,H*D]`，不执行外部转置；
- 因果 mask、83 到 128 的尾部 mask 和 FP32 稳定 Softmax 全部融合在 kernel 内；
- QK 分数和注意力概率不写入全局内存，完整热路径只执行一个 Triton kernel。

最终结果为 `0.064635 ms -> 0.015930 ms`，加速比 `4.057x`。最终时间已接近
H200 的单 kernel 启动与同步地板。

### MLU590-M9D

MLU590-M9D 使用 KernelSwift 平台生成的 Triton 在线 Softmax 实现。平台先将输入整理为
`[H,T,D]` 连续布局，再按 head 和 query block 启动注意力 kernel。

- 配置：`BM=64`、`BN=64`、`BD=64`、`num_warps=4`、`num_stages=2`；
- 每个 query block 只遍历因果范围内可能有效的 key block；
- 跨 key block 维护行最大值、指数和与 FP32 输出累加器；
- causal mask 在每个 QK tile 上直接应用；
- 在线 Softmax 完成后一次归一化并写回 `[H,T,D]`，再恢复为 `[T,H*D]`。

该实现由 KernelSwift 平台生成并保持其原始算法结构。平台 40 轮结果通过编译与正确性
校验，加速比为 `1.880x`。

## 配置汇总

| 芯片 | 主要结构 | 关键配置 | 加速比 |
|---|---|---|---:|
| Ascend 910B3 | 单块融合注意力 | `BM32, BN128, nw8` | 2.411x |
| MetaX C500 | 单块融合注意力 | `BM32, BN128, nw2` | 7.939x |
| BI-V150 | 单块融合注意力 | `BM64, BN128, nw8` | 2.031x |
| Enflame S60 | 整段单块注意力 | `BM128, BN128, nw1` | 1.137x |
| ZW810E | 小 query tile 融合 | `BM16, BN128, nw4` | 2.382x |
| BW1000 | 单块融合注意力 | `BM32, BN128, nw2` | 2.547x |
| S5000(PH100) | 整段单块注意力 | `BM128, BN128, nw32` | 1.323x |
| P800 | QK/Softmax/PV 三阶段 | `BT128, nw1` | 3.571x |
| NVIDIA H200 | 单块融合注意力 | `BM64, BN128, nw4, ns1` | 4.057x |
| MLU590-M9D | 平台在线 Softmax | `BM64, BN64, nw4, ns2` | 1.880x |

## 正确性要点

- attention scale 保持为 `1 / sqrt(head_size)`；
- 仅允许每个 query 访问下标不大于自身的 key，保持严格因果语义；
- padding 到 128 的 query/key 不参与有效输出或 Softmax 分母；
- Softmax 使用 FP32 最大值、指数和与归一化，避免数值溢出；
- 概率参与 PV 前转换为 FP16，输出使用 FP32 累加并转换回 FP16；
- 默认 8 个 query head 与 8 个 KV head 一一对应；
- 最终输出保持 `[num_tokens, num_heads * head_size]` 的形状和 FP16 dtype。
