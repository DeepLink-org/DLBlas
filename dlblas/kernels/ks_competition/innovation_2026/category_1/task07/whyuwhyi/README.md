# MHC Post 优化方案

## 算子说明

本算子实现四路 residual 的线性组合与主分支注入。默认形状为：

- `x`: `[2,4096,1280]`，BF16；
- `residual`: `[2,4096,4,1280]`，BF16；
- `post_layer_mix`: `[2,4096,4,1]`，FP32；
- `comb_res_mix`: `[2,4096,4,4]`，FP32。

对每个 `(a,b,n,c)`，输出为：

```text
out[a,b,n,c] = x[a,b,c] * post[a,b,n]
             + sum_m comb[a,b,m,n] * residual[a,b,m,c]
```

最终输出形状为 `[2,4096,4,1280]`，数据类型为 BF16。参考实现先将 residual 转为 FP32，
通过 einsum 生成四路线性组合，再构造主分支广播乘法并相加。residual 和输出各约 83.9 MB，
因此本题主要受全局内存流量和布局影响，而不是 4 项归约的算术量。

## 通用优化思路

### 单 Kernel 流式融合

通用 Triton kernel 对一个 `(a,b)` 和一段 channel 同时计算四个输出分支。它只需：

1. 读取一段 `x`；
2. 读取四段 residual；
3. 读取 4 项 post 系数和 4×4 comb 系数；
4. 在 FP32 寄存器中展开四路乘加；
5. 一次转换并写回四段 BF16 输出。

不生成 residual 的完整 FP32 副本、einsum 中间结果或广播后的 `x*post` 张量。`x` tile 在
四个输出分支间复用，4×4 系数在 channel tile 内复用。

### 按实际连续维向量化

标准连续布局中 channel 的 stride 为 1，kernel 使用 `(batch-sequence,channel tile)` grid，
沿 1280 channel 连续读取。部分后端的四维 residual 使用 channels-last 布局，此时 sequence
方向连续；对应路径使用二维 `(sequence,channel)` tile，同时复用相邻 channel 上相同的
comb/post 系数。

这种按 stride 选择的组织保证 residual 和输出均为合并访问，避免先转成统一布局再计算。

### 精度与 Tile 选择

BF16 `x` 和 residual 载入后转换为 FP32，四项 residual 归约、主分支乘法和最终相加均使用
FP32，store 时一次转换为 BF16。channel tile `BC` 控制系数复用、program 数和寄存器规模；
较宽 tile 适合连续带宽高且计算单元较少的后端，较窄 tile 用于提高并行度或适配片上容量。

## 芯片特化

### Ascend 910B3

910B3 沿标准连续 channel 维进行大块流式融合。

- 配置：`BC=1024`、`num_warps=2`、`num_stages=1`；
- 每个 `(a,b)` 使用两个 channel tile 覆盖 1280 项；
- 4×4 comb 在 tile 内复用；
- 四路结果一次写回 BF16。

最终结果为 `2.202240 ms -> 1.296595 ms`，加速比 `1.698x`。

### MetaX C500

C500 针对 channels-last residual 使用二维 sequence-channel tile。

- 配置：`BB=64`、`BC=16`、`num_warps=1`、`num_stages=1`；
- 每个 program 同时处理 64 个 sequence 位置和 16 个 channel；
- 相邻 channel 共享同一组 post 与 comb 系数；
- residual、x 和输出均按各自实际 stride 合并访问。

最终结果为 `3.9868 ms -> 0.2233 ms`，加速比 `17.856x`。

### BI-V150

BI-V150 使用一个超宽 channel tile 覆盖完整 1280 维。

- 配置：`BC=2048`、`num_warps=16`、`num_stages=1`；
- 每个 `(a,b)` 只启动一个 program；
- 16 warp 分摊四路 residual 读取和 FP32 乘加；
- channel 尾部由 mask 排除。

最终结果为 `7.802975 ms -> 0.382748 ms`，加速比 `20.387x`。

### Enflame S60

S60 同时沿 sequence 和 channel 分组，减少 program 数并提高系数复用。

- 配置：`BB=128`、`BC=512`、`num_warps=1`、`num_stages=1`；
- 一个 program 覆盖一组 sequence 行和一段 channel；
- 四路 residual 与主分支项在同一 Triton kernel 中组合；
- 不产生 FP32 residual 副本。

最终结果为 `4.2254 ms -> 1.3807 ms`，加速比 `3.060x`。

### ZW810E

ZW810E 使用较窄的连续 channel tile 提高 PPU 并行覆盖率。

- 配置：`BC=512`、`num_warps=1`、`num_stages=1`；
- 每个 `(a,b)` 使用三个 channel program；
- 单 warp 完成四路 FP32 FMA；
- 输出沿 channel 连续写回。

最终结果为 `1.875878 ms -> 0.107919 ms`，加速比 `17.382x`。

### BW1000

BW1000 使用 wave64 下的宽 channel tile。

- 配置：`BC=2048`、`num_warps=4`、`num_stages=1`；
- 每个 `(a,b)` 一个 program；
- 四个 wave 覆盖完整 channel 与四个输出分支；
- FP32 累加后直接转换为 BF16。

最终结果为 `2.1538 ms -> 0.1951 ms`，加速比 `11.048x`。

### S5000(PH100)

S5000(PH100) 同样使用单 program 覆盖完整 channel，并提高 program 内并行度。

- 配置：`BC=2048`、`num_warps=8`、`num_stages=1`；
- `x` tile 在四个输出分支间只读取一次；
- comb/post 标量在 1280 channel 上广播复用；
- 热路径为一次 Triton 流式计算。

最终结果为 `2.8671 ms -> 0.2104 ms`，加速比 `13.629x`。

### P800

P800 使用纯 Triton pack + dot 路径，将四个相邻 sequence 行组合为规则小矩阵。

1. 系数 kernel 将 post 与 comb 打包为 `[16,32]` 左矩阵；
2. 数据 kernel 将四行 residual 与 `x` 打包为 `[32,1280]` 右矩阵；
3. dot kernel 计算 `[16,1280]` 并直接写为四行、四分支输出。

每组处理 4 行，相关 kernel 使用 `num_warps=1`、`num_stages=1`。规则矩阵布局使 XPU
后端能够用 `tl.dot` 完成四路组合，同时保持最终 BF16 输出。

最终结果为 `1.417765 ms -> 1.026996 ms`，加速比 `1.380x`。

### NVIDIA H200

H200 使用宽 channel tile 的单 kernel 流式路径。

- 配置：`BC=2048`、`num_warps=4`、`num_stages=1`；
- 每个 `(a,b)` 一次读取全部有效 channel；
- 四路 residual 组合与 `x*post` 完全融合；
- 不写入任何 FP32 中间张量。

最终结果为 `1.045972 ms -> 0.059805 ms`，加速比 `17.490x`。

### MLU590-M9D

MLU590-M9D 使用 KernelSwift 平台生成的 Triton FMA kernel。

- 配置：`BLOCK_C=256`、`BLOCK_N=8`、`num_warps=4`、`num_stages=2`；
- grid 沿 channel、输出分支和 `a*b` 三个方向展开；
- 4 项 residual 归约在编译期展开；
- 主分支广播乘法与 residual 组合在同一 program 内完成。

平台 40 轮结果通过编译与正确性校验，加速比为 `0.888x`。

## 配置汇总

| 芯片 | 主要结构 | 关键配置 | 加速比 |
|---|---|---|---:|
| Ascend 910B3 | channel 流式融合 | `BC1024, nw2` | 1.698x |
| MetaX C500 | sequence-channel 二维 tile | `BB64, BC16, nw1` | 17.856x |
| BI-V150 | 单 program 宽 channel | `BC2048, nw16` | 20.387x |
| Enflame S60 | sequence-channel 分组 | `BB128, BC512, nw1` | 3.060x |
| ZW810E | 小 channel tile | `BC512, nw1` | 17.382x |
| BW1000 | wave64 宽 channel | `BC2048, nw4` | 11.048x |
| S5000(PH100) | 宽 channel 融合 | `BC2048, nw8` | 13.629x |
| P800 | Triton pack + dot | `4 rows, 16x32x1280, nw1` | 1.380x |
| NVIDIA H200 | 宽 channel 融合 | `BC2048, nw4` | 17.490x |
| MLU590-M9D | 平台 FMA kernel | `BC256, BN8, nw4, ns2` | 0.888x |

## 正确性要点

- comb 的索引顺序保持 `comb[m,n] * residual[m,c]`；
- `x` 通过 `post[n]` 广播到四个输出分支；
- residual 和 x 从 BF16 转为 FP32 后参与全部乘加；
- 四项归约和主分支相加使用 FP32；
- 最终只在写回时转换为 BF16；
- 不同物理 stride 下保持相同逻辑 `[2,4096,4,1280]` 输出。
