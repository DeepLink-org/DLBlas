# MM Encoder Attention 优化方案

## 算子说明

本算子实现短序列多头 encoder attention。query、key、value 的默认形状均为
`[2,83,512]`，数据类型为 FP16；共有 8 个 query head 和 8 个 KV head，每个 head 的
维度为 64，缩放系数为 `1/sqrt(64)`。计算为：

```text
scores = query @ key^T / sqrt(64)
prob   = softmax(scores)
output = prob @ value
```

与因果 attention 不同，本题的每个 query 可以访问全部 83 个 key。参考实现先将输入转换为
`[B,H,T,D]` 视图，再调用通用 SDPA，最后恢复为 `[2,83,512]`。优化重点是直接使用原始
`[B,T,H*D]` 布局，在片上完成 QK、Softmax 和 PV，并消除注意力矩阵的全局写回。

## 通用优化思路

### 原始布局直接寻址

输入与输出的物理偏移均为：

```text
offset = batch*T*H*D + token*H*D + head*D + channel
```

kernel 以 `(batch,head)` 和 query tile 为 grid，直接读取原始 Q/K/V。K 使用转置地址模式
形成 `[D,BN]`，不生成显式转置；输出直接写回 `[B,T,H*D]`，不需要外部 reshape 或
transpose kernel。

### 单块短序列 Attention

多数后端将 key 维补齐到 `BN=128`，一个 program 覆盖全部 83 个 key。对 `BM` 个 query，
kernel 依次完成：

1. 读取 `[BM,64]` query 与 `[64,128]` key；
2. 使用 `tl.dot` 计算并缩放 QK；
3. 屏蔽 83 以后的 padding key；
4. 执行逐行稳定 Softmax；
5. 读取 `[128,64]` value 并计算 PV；
6. 只写回有效 query 行。

QK 分数和 Softmax 概率始终保留在片上。由于 key 只需一个 tile，不需要跨 key block 的在线
状态；MLU 平台路径保留在线 Softmax结构，以兼容更一般的 K 长度。

### 数值与 Tile 平衡

QK、Softmax 最大值、指数和及 PV 使用 FP32 累加，参与 PV 前的概率转换为 value dtype，
最终输出转换为 FP16。`BM` 决定 query 并行度、K/V 复用和寄存器压力：小 `BM` 增加 program
数，大 `BM` 减少 K/V 重复读取。warp 数按各后端的执行宽度独立选择。

## 芯片特化

### Ascend 910B3

910B3 每个 program 覆盖补齐后的全部 query 和 key。

- 配置：`BM=128`、`BN=128`、`num_warps=1`、`num_stages=1`；
- 16 个 `(batch,head)` program 覆盖完整计算；
- QK、非因果 Softmax 和 PV 保持单 kernel；
- query/key 尾部通过逻辑 mask 排除。

最终结果为 `0.310020 ms -> 0.143355 ms`，加速比 `2.217x`。

### MetaX C500

C500 使用较小 query tile 提高计算单元覆盖率。

- 配置：`BM=32`、`BN=128`、`num_warps=4`、`num_stages=1`；
- 每个 `(batch,head)` 使用 3 个 query program；
- K/V 在三个 query tile 间由缓存层复用；
- 输出直接按原始连续布局写回。

最终结果为 `0.3186 ms -> 0.0524 ms`，加速比 `6.082x`。

### BI-V150

BI-V150 增大 query tile 并使用更多 warp 覆盖矩阵与归约。

- 配置：`BM=64`、`BN=128`、`num_warps=8`、`num_stages=1`；
- 每个 `(batch,head)` 使用 2 个 query program；
- 8 warp 分摊 QK、83 项 Softmax 和 PV；
- 全部 attention 中间量保留在 program 内。

最终结果为 `0.141091 ms -> 0.068093 ms`，加速比 `2.072x`。

### Enflame S60

S60 使用整段 query tile 和单 warp 组织。

- 配置：`BM=128`、`BN=128`、`num_warps=1`、`num_stages=1`；
- grid 为 16 个 batch-head program；
- 单 warp 避免小规模 Softmax 的额外跨 warp 协作；
- 83 行有效输出在 store 时通过 mask 保留。

最终结果为 `0.2589 ms -> 0.2277 ms`，加速比 `1.137x`。

### ZW810E

ZW810E 使用 `BM=32` 提供较多独立 program。

- 配置：`BM=32`、`BN=128`、`num_warps=4`、`num_stages=1`；
- 总计 48 个 query tile；
- 4 warp 共同完成两次 dot 与逐行 Softmax；
- 不写回 `[83,83]` 分数或概率矩阵。

最终结果为 `0.044834 ms -> 0.019217 ms`，加速比 `2.333x`。

### BW1000

BW1000 在 wave64 下选择较大 query tile 与单 warp。

- 配置：`BM=64`、`BN=128`、`num_warps=1`、`num_stages=1`；
- 每个 head 只需两个 query tile；
- 单 wave 覆盖矩阵和 128 项行归约；
- 原始 Q/K/V 布局全程不变。

最终结果为 `0.1516 ms -> 0.0589 ms`，加速比 `2.550x`。

### S5000(PH100)

S5000(PH100) 使用中等 query tile 的单 kernel attention。

- 配置：`BM=32`、`BN=128`、`num_warps=4`、`num_stages=1`；
- 48 个 program 覆盖两个 batch 的全部 head；
- 非因果 mask 仅排除补齐 key；
- FP32 Softmax 后直接进行 PV。

最终结果为 `0.0987 ms -> 0.0732 ms`，加速比 `1.349x`。

### P800

P800 使用 QK、Softmax、PV 三阶段纯 Triton 路径，将 dot 与 reduction 分开。

1. QK kernel 使用 `BM=64`，序列补齐到 `BT=128`；
2. Softmax kernel 对每行执行 padding mask 和 FP32 归一化；
3. PV kernel 读取 FP16 概率并写回前 83 行。

三个阶段均使用 `num_warps=1`、`num_stages=1`。中间分数为 FP32，概率为 FP16；规则的
`[16,128,128]` 布局使两个矩阵 kernel 使用连续 `tl.dot`。

最终结果为 `0.288646 ms -> 0.084674 ms`，加速比 `3.409x`。

### NVIDIA H200

H200 使用 `BM=64` 的单 kernel attention。

- 配置：`BM=64`、`BN=128`、`num_warps=8`、`num_stages=1`；
- 每个 batch-head 由两个 query tile 覆盖；
- QK、稳定 Softmax 和 PV 全部在片上连续完成；
- 热路径只执行一个 Triton kernel。

最终结果为 `0.060410 ms -> 0.016730 ms`，加速比 `3.611x`。

### MLU590-M9D

MLU590-M9D 使用 KernelSwift 平台生成的 Triton 在线 Softmax 实现。

- 配置：`BM=64`、`BN=64`、`BD=64`、`num_warps=4`、`num_stages=2`；
- K/V 按 64 项 tile 遍历；
- 跨 tile 维护行最大值、指数和及 FP32 输出累加器；
- 支持 query head 到 KV head 的分组映射。

平台 40 轮结果通过编译与正确性校验，加速比为 `0.737x`。

## 配置汇总

| 芯片 | 主要结构 | 关键配置 | 加速比 |
|---|---|---|---:|
| Ascend 910B3 | 整段单块 attention | `BM128, BN128, nw1` | 2.217x |
| MetaX C500 | 单块融合 attention | `BM32, BN128, nw4` | 6.082x |
| BI-V150 | 大 query tile | `BM64, BN128, nw8` | 2.072x |
| Enflame S60 | 整段单块 attention | `BM128, BN128, nw1` | 1.137x |
| ZW810E | 小 query tile | `BM32, BN128, nw4` | 2.333x |
| BW1000 | wave64 大 query tile | `BM64, BN128, nw1` | 2.550x |
| S5000(PH100) | 单块融合 attention | `BM32, BN128, nw4` | 1.349x |
| P800 | QK/Softmax/PV 三阶段 | `BM64, BT128, nw1` | 3.409x |
| NVIDIA H200 | 单块融合 attention | `BM64, BN128, nw8` | 3.611x |
| MLU590-M9D | 在线 Softmax | `BM64, BN64, nw4, ns2` | 0.737x |

## 正确性要点

- attention scale 保持 `1/sqrt(64)`；
- 本题为非因果 attention，不施加上三角 mask；
- 83 以后的 padding key 不参与 Softmax 分母；
- padding query 不写入输出；
- Softmax 使用 FP32 最大值、指数和与归一化；
- 8 个 query head 与 8 个 KV head 一一对应；
- 最终输出保持 `[2,83,512]` 形状和 FP16 dtype。
