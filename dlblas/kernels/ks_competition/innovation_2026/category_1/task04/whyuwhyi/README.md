# SPLADE Sparse Pooler 优化方案

## 算子说明

本算子实现 SPLADE 模型的 MLM 投影头与分段稀疏池化。默认输入 `hidden_states` 的形状为
`[83, 768]`、数据类型为 FP32；`seq_lens=[20,25,18,20]` 将 83 个 token 划分为四个
独立序列。词表大小为 30522，完整计算过程为：

```text
h      = dense(hidden_states)                  # 768 -> 768
h      = layer_norm(gelu(h), eps=1e-12)
logits = decoder(h)                            # 768 -> 30522
score  = log1p(relu(logits))
output = segment_max_or_sum(score, seq_lens)
```

输出保持参考实现的 Python list 接口，包含四个形状为 `[30522]` 的 FP32 张量。

本题的主要成本来自大词表 decoder。FP32 decoder 权重约为 93.8 MB，完整 logits 张量包含
`83 x 30522 = 2,533,326` 个元素。若按参考实现依次执行投影、激活和分段归约，不仅需要
多次启动算子，还会将这块大中间张量写入并重新读出。优化重点因此是压缩 decoder 权重流量，
并在词表分块仍位于片上时完成激活和分段池化。

## 通用优化思路

### 头部计算分阶段融合

前置 MLM 头只处理 `[83,768]`，规模明显小于 decoder。实现将其组织为紧凑的两个阶段：

1. dense kernel 完成 `768 x 768` 投影；
2. head kernel 融合 dense bias、GELU、LayerNorm 和输出类型转换。

GELU 和 LayerNorm 不生成各自的全局中间张量。LayerNorm 在每一行上使用 FP32 计算均值、
方差和仿射变换，并保持 `eps=1e-12`。不同后端根据矩阵单元形状和片上容量选择独立的 dense
tile；对更适合细粒度向量归约的芯片，第二阶段使用较小的行块以提供足够多的并行 program。

### Decoder、激活与池化融合

主 kernel 沿词表维切分，每个 program 负责 `BV` 个词表项，并遍历 768 维 hidden channel。
对当前词表 tile，kernel 计算全部 83 个 token 的 decoder logits，随即执行 SPLADE 激活和
四段归约，只写回 `[4,BV]` 的最终结果。

```text
[83, 768] x [768, BV]
          -> [83, BV] logits（片上）
          -> 激活与四段归约
          -> [4, BV]（全局写回）
```

这样不需要落地 `[83,30522]` logits 或激活张量。以 FP32 计，单次只写约 0.49 MB 的最终
输出，而不是写入并再次读取约 10.1 MB 的完整中间结果。每个词表 program 相互独立，不需要
原子操作或跨 program 的二次归约。

### 利用最大池化的单调性

`f(x)=log1p(relu(x))` 单调不减，因此最大池化满足：

```text
max_t f(logits[t,v]) = f(max_t logits[t,v])
```

`pooling="max"` 路径可先对每段 raw logits 求最大值，再对四个归约结果执行一次激活，减少
对整块 `[T,BV]` 数据的逐元素特殊函数计算。`pooling="sum"` 不具备这一等价关系，因此仍先
对每个 token 的 logit 执行激活，再在各段内求和。两条路径在编译期选择，不引入运行时分支。

### 设备端分段边界

四个 segment 的起始位置由 kernel 直接读取 `seq_lens` 并累加得到。每个 token 通过设备端
逻辑下标与 `[start,start+length)` 比较确定所属区间，避免将 `seq_lens` 搬回主机，也不需要
构造 token 到 segment 的显式索引张量。

max 路径使用负无穷屏蔽段外 token，sum 路径使用零屏蔽；词表尾块仅在最终 store 处执行
`v < 30522` 掩码。部分后端将词表和 token 维补齐到 tile 边界，使 K 循环中的权重与 hidden
load 保持规则连续访问。

### 权重表示与访存布局

通用路径将 decoder 权重保存为按词表行连续的 FP16 表示，将权重读取量由约 93.8 MB 降至
约 46.9 MB。dot 累加、bias、激活和分段归约仍使用 FP32，最终结果保持 FP32。词表尾部补齐
到 `BV` 或后端矩阵 tile 的整数倍，避免热 K 循环中的不规则边界访问。

hidden tile 在一个词表 program 内被多个词表列复用，decoder 权重沿 K 维连续加载。
`BV`、`BK`、warp 数和流水级数共同控制以下平衡：

- 增大 `BV` 可提高 hidden 复用率并减少 program 数，但会增大累加器和归约状态；
- 增大 `BK` 可减少 K 循环次数，但会提高单次 load 和矩阵 tile 的片上容量需求；
- 较小 tile 提供更多词表 program，有利于计算单元覆盖率，但会重复读取 hidden；
- warp 与 stage 数按各后端的执行宽度、寄存器容量和矩阵流水独立选择。

H200 路径进一步对 decoder 权重进行逐词表通道 int8 量化。每个词表通道保存独立 FP32
scale，kernel 载入 int8 权重并转换为 FP16 矩阵输入，FP32 dot 结果乘回 scale 后再加 bias。
这种表示将 decoder 权重工作集降至约 23.4 MB，同时保持最终误差在正确性容差内。

### 输出组织

四段结果在一块连续的 `[4,30522]` FP32 存储中写回，再以四个一维视图组成返回 list。
这既保持参考接口，也让 kernel 使用规则的二维输出步长，不需要为四段分别启动归约或复制
输出。

## 芯片特化

### Ascend 910B3

910B3 使用三阶段纯 Triton 数据流：dense 投影、融合 GELU/LayerNorm 头，以及
decoder+SPLADE+segment pool 主 kernel。

- dense 配置：`BM=32`、`BN=128`、`BK=64`、`num_warps=4`；
- decoder 配置：`BV=64`、`BK=64`、`num_warps=4`、`num_stages=3`；
- 词表尾部补齐后，主循环使用规则的 FP16 权重 tile 和 FP32 累加器；
- 每个 decoder program 直接产生四段词表结果，不形成完整 logits；
- GELU、LayerNorm 和类型转换集中在一个 head kernel 中完成。

最终结果为 `0.692180 ms -> 0.512340 ms`，加速比 `1.351x`。

### MetaX C500

C500 使用完整 Triton 矩阵和融合归约路径。83 个 token 在 decoder 中拆为 64 行与 32 行
两个 dot tile，二者复用同一块词表权重，避免直接补齐到 128 行所带来的大量无效计算。

- dense 配置：`BM=16`、`BN=32`、`BK=64`、`num_warps=2`；
- decoder 配置：`BV=64`、`BK=64`、`num_warps=2`、`num_stages=3`；
- 64+32 token 分块覆盖 83 个有效 token，尾部行通过零填充保持规则读取；
- head kernel 使用细粒度行块执行 GELU 与 LayerNorm；
- decoder、激活和四段池化保持单 kernel，输出直接写为 `[4,V]`。

最终结果为 `0.6668 ms -> 0.1833 ms`，加速比 `3.638x`。

### BI-V150

BI-V150 针对该后端的矩阵 lowering 使用更小的 `BV/BK`，并同样采用 64+32 token
拆分。较多词表 program 提高计算单元覆盖率，两个 token tile 则共享当前 decoder 权重。

- 前置 dense 配置：`BM=16`、`BN=64`、`BK=64`、`num_warps=4`；
- decoder 配置：`BV=32`、`BK=32`、`num_warps=4`、`num_stages=3`；
- GELU+LayerNorm 使用 `BM=8`，为 83 行产生足够的并行 block；
- 规则 padding 消除 decoder K 循环中的词表尾部掩码；
- FP32 分段归约在每个词表 tile 内完成，无二次归约 kernel。

最终结果为 `0.987772 ms -> 0.311627 ms`，加速比 `3.170x`。

### Enflame S60

S60 使用较大的词表和 K tile，以减少 K 循环轮数并提高单个 program 的矩阵计算密度。

- 前置 dense 配置：`BM=16`、`BN=64`、`BK=64`、`num_warps=4`；
- decoder 配置：`BV=256`、`BK=256`、`num_warps=1`、`num_stages=1`；
- 单 warp 组织避免该后端上额外的跨 warp 归约成本；
- decoder 后立即执行 SPLADE 激活和四段归约；
- 仅最终词表尾块进行有效列 mask。

最终结果为 `0.8738 ms -> 1.7252 ms`，加速比 `0.500x`。该版本保持统一的 Triton
实现与完整语义。

### ZW810E

ZW810E 使用多阶段纯 Triton 路径，并针对 PPU 的片上资源限制缩小 K tile。

- dense 配置：`BM=16`、`BN=64`、`BK=32`、`num_warps=4`、`num_stages=2`；
- decoder 配置：`BV=64`、`BK=32`、`num_warps=4`、`num_stages=2`；
- GELU+LayerNorm 按 4 行一组处理，降低单 program 的归约状态；
- 大词表投影、SPLADE 激活和 segment pool 在主 Triton kernel 内融合；
- 设备端读取四段长度，输出直接写入连续 `[4,V]` 缓冲。

最终结果为 `0.385451 ms -> 0.174465 ms`，加速比 `2.209x`。

### BW1000

BW1000 使用 wave64 下的中等词表 tile。`BV=32` 提供较多独立 program，`BK=64` 则保持
矩阵 K 维访问规则。

- 前置 dense 配置：`BM=16`、`BN=64`、`BK=64`；
- decoder 配置：`BV=32`、`BK=64`、`num_warps=2`、`num_stages=3`；
- head 阶段融合 GELU、LayerNorm 和 FP16 输出；
- 每个 decoder program 对四个 segment 同时归约，复用片上的 logits；
- 词表分块较小，兼顾 wave 占用率与累加器规模。

最终结果为 `0.9849 ms -> 0.1582 ms`，加速比 `6.212x`。

### S5000(PH100)

S5000(PH100) 采用分阶段大词表投影与 Triton segment pool。大词表投影使用规则矩阵布局，后续
kernel 按 segment 和词表块融合 bias、SPLADE 激活与归约。

- decoder 词表分块为 `BV=256`，K 方向使用 64 项分块；
- segment pool 使用 `BT=32` 覆盖最长 25-token 序列；
- 每个 program 只负责一个 segment 的一个词表 tile，避免跨段状态；
- `num_warps=8` 用于较宽词表 tile 的激活和 token 归约；
- 四段结果直接写入最终连续输出，不再执行 Python 侧切片归约。

最终结果为 `0.4171 ms -> 0.1518 ms`，加速比 `2.743x`。

### P800

P800 使用 XPU 专用的多阶段纯 Triton 路径，将矩阵计算与行归约分开，以适配后端对
`tl.dot` 和 reduction 组合的资源约束。

1. head dense 使用 `BM=83`、`BN=128`、`BK=256` 的矩阵 tile；
2. GELU+LayerNorm 使用 `BM=8`，控制每个 program 的行归约工作集；
3. decoder 使用 `BM=83`、`BN=256`、`BK=128`，直接覆盖全部 token；
4. pool kernel 使用 `BV=2048`，对四个 segment 执行激活和归约。

各阶段均使用 `num_warps=1`、`num_stages=1`。decoder 输出按词表方向补齐，使 pool kernel
能够进行规则连续读取；设备端 `seq_lens` 决定每段有效 token，最终仅写回前 30522 项。

最终结果为 `0.974989 ms -> 0.321914 ms`，加速比 `3.029x`。

### NVIDIA H200

H200 使用三个纯 Triton kernel：TF32 dense、GELU+LayerNorm，以及融合 decoder、SPLADE
激活和 segment pool 的主 kernel。

- dense 配置：`BM=32`、`BN=32`、`BK=64`、`num_warps=4`、`num_stages=3`；
- GELU+LayerNorm 配置：`BM=8`、`num_warps=4`、`num_stages=1`；
- decoder 配置：`BV=64`、`BK=64`、`num_warps=4`、`num_stages=2`；
- decoder 权重采用逐词表通道 int8 表示，在 kernel 中恢复 scale 并保持 FP32 累加；
- Hopper 后端将 decoder dot lowering 为 WGMMA 指令；
- hidden load 保持较高 L1 驻留优先级，流式权重绕过 L1 并通过 L2 路径读取；
- max 路径先归约 raw logits，再对每段最大值执行 `log1p(relu())`。

最终结果为 `0.331706 ms -> 0.057615 ms`，加速比 `5.757x`。

### MLU590-M9D

MLU590-M9D 使用 KernelSwift 平台生成的实现。平台保留 MLM 头和 decoder 的张量计算，并用
Triton kernel 完成大词表分段归约。

- pool 配置：`BLOCK_V=256`、`BLOCK_T=32`；
- `num_warps=4`、`num_stages=2`；
- grid 同时沿词表块和四个 segment 展开；
- max 路径先归约 raw logits，再对结果执行单调 SPLADE 激活；
- sum 路径先执行逐 token 激活，再进入 Triton 分段求和；
- offsets、lengths 和输出均保留在 MLU 设备侧。

该版本保持 KernelSwift 平台生成的算法结构。平台 40 轮结果通过编译与正确性校验，加速比为
`1.038x`。

## 配置汇总

| 芯片 | 主要结构 | Decoder / Pool 关键配置 | 加速比 |
|---|---|---|---:|
| Ascend 910B3 | 三阶段纯 Triton 融合 | `BV64, BK64, nw4, ns3` | 1.351x |
| MetaX C500 | 64+32 token 融合 decoder/pool | `BV64, BK64, nw2, ns3` | 3.638x |
| BI-V150 | 64+32 token 小 tile 融合 | `BV32, BK32, nw4, ns3` | 3.170x |
| Enflame S60 | 大 tile 融合 decoder/pool | `BV256, BK256, nw1, ns1` | 0.500x |
| ZW810E | 多阶段纯 Triton | `BV64, BK32, nw4, ns2` | 2.209x |
| BW1000 | wave64 融合 decoder/pool | `BV32, BK64, nw2, ns3` | 6.212x |
| S5000(PH100) | 分阶段投影与 segment pool | `BV256, BT32, nw8` | 2.743x |
| P800 | XPU 四阶段纯 Triton | `BN256, BK128, pool BV2048` | 3.029x |
| NVIDIA H200 | W8 WGMMA 融合 decoder/pool | `BV64, BK64, nw4, ns2` | 5.757x |
| MLU590-M9D | KernelSwift 分段归约 | `BV256, BT32, nw4, ns2` | 1.038x |

## 正确性要点

- 保持 `dense -> GELU -> LayerNorm(eps=1e-12) -> decoder` 的计算顺序；
- decoder bias 在分段归约前加入每个 token 的 logit；
- max 模式只利用单调性移动激活位置，不改变每个 segment 的数学结果；
- sum 模式始终先对每个 logit 执行 `log1p(relu())`，再进行段内求和；
- segment 边界由当前输入的 `seq_lens` 在设备端确定，四段合计覆盖全部 83 个 token；
- padding token 和词表尾部 padding 均不参与有效归约或输出；
- dot、LayerNorm、激活和归约的关键中间量使用 FP32；
- 最终返回四个 `[30522]` FP32 张量组成的 list，与参考实现的形状、dtype 和接口一致。
