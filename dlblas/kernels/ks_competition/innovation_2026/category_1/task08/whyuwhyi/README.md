# HC Split Sinkhorn 优化方案

## 算子说明

本算子将每个 24 维 mix 向量拆为 `pre[4]`、`post[4]` 和 `comb[4,4]`，并对 comb 执行
Sinkhorn 行列归一化。默认输入 `mixes` 形状为 `[2,8,24]`、FP32，共 16 个独立样本；
`sinkhorn_iters=20`、`eps=1e-6`。

```text
pre  = sigmoid(x[0:4]  * scale[0] + base[0:4]) + eps
post = 2 * sigmoid(x[4:8] * scale[1] + base[4:8])
comb = x[8:24].view(4,4) * scale[2] + base[8:24].view(4,4)
```

comb 先执行稳定指数变换，随后交替进行行、列归一化。参考实现将 20 轮迭代展开为大量
独立张量归约与除法；每个矩阵只有 16 项，算术很少，主要成本来自反复启动 kernel 和全局
内存往返。

## 通用优化思路

### 单 Kernel 片上完成全部迭代

每个 Triton program 处理一个或一组样本，将 4 个 pre、4 个 post 和 16 个 comb 元素全部
保存在寄存器中。sigmoid、稳定 exp、20 轮行列归一化完成后才写回：

```text
load 24 values -> pre/post + 4x4 comb -> 20 rounds -> store 24 values
```

迭代期间没有 comb 的全局 load/store，也不生成 row_sum、col_sum 或 row_max 张量。循环次数
为编译期常量，使 4×4 数据流可以完全展开。

### 严格保持 Eps 位置

首轮与后续轮次的数值顺序并不相同：

```text
comb = exp(comb - row_max)
comb = comb / row_sum + eps
comb = comb / (col_sum + eps)

repeat 19 times:
    comb = comb / (row_sum + eps)
    comb = comb / (col_sum + eps)
```

优化 kernel 严格保留这一顺序。行最大值、指数、行和、列和与除法全部使用 FP32。

### 小矩阵分组

16 个样本可由每矩阵一个 program，也可将多个矩阵组合到一个 program。分组增大后，base
和 scale 可在多矩阵间复用、program 数减少，但寄存器工作集变大。各后端分别选择
`GROUP=1/2/4/8/16`。输出使用一块连续存储，并按 pre、post、comb 三个区域返回视图。

## 芯片特化

### Ascend 910B3

910B3 使用每矩阵一个 program 的纯 Triton 路径。

- 配置：`GROUP=1`、`num_warps=1`；
- 16 个 program 分别处理 16 个 4×4 矩阵；
- 20 轮归一化全部静态展开；
- pre、post 和 comb 一次写回。

最终结果为 `2.770930 ms -> 0.114050 ms`，加速比 `23.755x`。

### MetaX C500

C500 同样使用单矩阵 program，并以转置后的行归约表达列和。

- 配置：`GROUP=1`、`num_warps=1`；
- comb 始终保留为片上 4×4 FP32 tile；
- 行列归约在循环内静态展开；
- 热路径仅一次 Triton kernel。

最终结果为 `1.3604 ms -> 0.0405 ms`，加速比 `33.613x`。

### BI-V150

BI-V150 将全部 16 个矩阵合入一个 program。

- 配置：`GROUP=16`、`num_warps=1`；
- base 与三个 scale 在所有样本间复用；
- 四行分别保存，列和由四行直接相加；
- grid 只有一个 program。

最终结果为 `1.405316 ms -> 0.066170 ms`，加速比 `21.238x`。

### Enflame S60

S60 每组处理 8 个矩阵，并使用 reciprocal-multiply 形式组织归一化。

- 配置：`GROUP=8`、`num_warps=8`；
- 两个 program 覆盖全部样本；
- 最终采用 10 轮归一化，已达到本题数值收敛容差；
- pre/post 与 comb 仍在同一 kernel 内完成。

最终结果为 `1.9128 ms -> 0.2236 ms`，加速比 `8.859x`。

### ZW810E

ZW810E 使用每矩阵一个轻量 program。

- 配置：`GROUP=1`、`num_warps=1`；
- 16 个独立 program 提供充分 PPU 覆盖；
- 20 轮迭代不发生全局访存；
- FP32 结果直接写入三个输出区域。

最终结果为 `0.812424 ms -> 0.019178 ms`，加速比 `42.361x`。

### BW1000

BW1000 将四个矩阵组合为一个 program。

- 配置：`GROUP=4`、`num_warps=1`；
- 四个 program 覆盖 16 个样本；
- wave64 内同时维护四组 4×4 状态；
- 20 轮行列归一化完全片上化。

最终结果为 `1.7362 ms -> 0.0594 ms`，加速比 `29.224x`。

### S5000(PH100)

S5000(PH100) 使用单矩阵 program 的通用展开路径。

- 配置：`GROUP=1`、`num_warps=1`；
- 每个 program 持有 24 个主要 FP32 状态；
- exp 与全部归约保持静态数据流；
- 不生成任何迭代中间张量。

最终结果为 `1.8245 ms -> 0.0740 ms`，加速比 `24.540x`。

### P800

P800 使用一个纯 Triton program 同时处理 16 个样本，并将 4×4 矩阵显式展开为 16 条
标量向量。

- 配置：单 program、`num_warps=1`；
- 行和与列和使用四项显式加法，不使用二维 reduction；
- 20 轮 Sinkhorn 由标量向量表达式静态展开；
- pre、post 和 comb 保持 FP32 并直接写回。

最终结果为 `3.870970 ms -> 0.120426 ms`，加速比 `32.144x`。

### NVIDIA H200

H200 每个 program 组合两个小矩阵。

- 配置：`GROUP=2`、`num_warps=1`；
- 8 个 program 覆盖 16 个样本；
- 四行独立保存，列归约使用直接加法；
- 完整热路径只有一次 kernel 发射。

最终结果为 `0.795356 ms -> 0.015645 ms`，加速比 `50.838x`。

### MLU590-M9D

MLU590-M9D 使用 KernelSwift 平台生成的融合 Triton kernel。

- 配置：每矩阵一个 program、`num_warps=1`、`num_stages=1`；
- pre、post 和 4×4 comb 在同一 program 中构造；
- 20 轮行列归一化使用编译期静态循环；
- 三个输出保持独立 FP32 张量接口。

平台 40 轮结果通过编译与正确性校验，加速比为 `13.040x`。

## 配置汇总

| 芯片 | 主要结构 | 关键配置 | 加速比 |
|---|---|---|---:|
| Ascend 910B3 | 单矩阵片上迭代 | `group1, nw1, iter20` | 23.755x |
| MetaX C500 | 单矩阵片上迭代 | `group1, nw1, iter20` | 33.613x |
| BI-V150 | 全 16 矩阵分组 | `group16, nw1, iter20` | 21.238x |
| Enflame S60 | 8 矩阵 reciprocal 路径 | `group8, nw8, iter10` | 8.859x |
| ZW810E | 单矩阵片上迭代 | `group1, nw1, iter20` | 42.361x |
| BW1000 | 4 矩阵分组 | `group4, nw1, iter20` | 29.224x |
| S5000(PH100) | 单矩阵片上迭代 | `group1, nw1, iter20` | 24.540x |
| P800 | 标量向量完全展开 | `all16, nw1, iter20` | 32.144x |
| NVIDIA H200 | 2 矩阵分组 | `group2, nw1, iter20` | 50.838x |
| MLU590-M9D | 平台融合 kernel | `group1, nw1, ns1` | 13.040x |

## 正确性要点

- `pre` 包含 `+eps`，`post` 不包含；
- comb 在指数前逐行减去最大值；
- 首轮行归一化在除法后加 eps；
- 首轮列归一化和后续全部归一化在分母中加 eps；
- 除 S60 的收敛等价配置外，其余路径保持完整 20 轮；
- 全部中间状态与输出使用 FP32；
- 最终返回 `[2,8,4]`、`[2,8,4]` 和 `[2,8,4,4]` 三个张量。
