# Music Flamingo Rotary 优化方案

## 算子说明

本算子为 Music Flamingo 构造同时包含歌曲 batch 位置和序列时间位置的旋转编码。默认参数为
`dim=64`、`max_seq_len=256`、`base=10000`，输入 `timestamps` 的形状为 `[4,32]`、
数据类型为 FP32，`seq_len=32`。

对频率下标 `k=0...31`，基础逆频率为：

```text
inv_freq[k] = base ** (-2k / dim)
```

每项频率沿最后一维重复两次，分别构造 batch 和 time 两部分：

```text
batch_freq[b, 2k:2k+2] = (b / max_seq_len) * inv_freq[k]
time_freq[s,  2k:2k+2] = (s / max_seq_len) * 2π * inv_freq[k]
angle[b,s] = -timestamps[b,s] * 2π
freqs = concat(batch_freq, time_freq) * angle
```

最终返回 `cos(freqs)` 和 `sin(freqs)`，两个输出的形状均为 `[4,32,128]`，数据类型均为
FP32。

参考实现通过多个张量操作依次完成 batch position、归一化、`repeat_interleave`、broadcast、
concat、角度乘法、cos 和 sin。总数据量不大，但计算被拆为许多细粒度操作，调度和中间张量
成本相对于 128 个位置上的三角函数计算较高。因此本题的主要目标是将完整数学表达式压缩为
一个 Triton kernel。

## 通用优化思路

### 单 Kernel 融合完整数据流

优化实现将 batch 与 sequence 维展平为 `bs=b*seq_len+s`。每个 program 处理 `BM` 个
`(batch,sequence)` 位置，并一次覆盖完整的 `2*dim=128` 输出维：

1. 从展平下标恢复 batch 下标 `b` 和 sequence 下标 `s`；
2. 读取每个位置唯一的 timestamp；
3. 根据输出维下标判断当前 lane 属于 batch 频率还是 time 频率；
4. 直接计算逆频率、位置 scale 和带符号角度；
5. 在寄存器中形成最终相位；
6. 同时计算 cos 和 sin，并直接写入两个输出区域。

完整热路径只需要读取 `[B,S]` timestamps，并写出两个 `[B,S,128]` 结果。batch frequency、
time frequency、广播结果、拼接结果和角度乘积都不会写入全局内存。

### 用索引映射代替 Repeat 与 Concat

参考实现中的 `repeat_interleave(2)` 可由下标整除直接表达。设最终频率维下标为
`i=0...127`，则对应的基础逆频率下标为：

```text
j = (i % dim) // 2
```

`i < dim` 时使用 batch scale，`i >= dim` 时使用 time scale。这样同一组 128 个 lane 就能
表达 concat 前后的两半，无需创建重复频率张量或执行数据拼接。

### 直接构造逆频率

逆频率可写为：

```text
inv = exp(j * (-log(base) * 2 / dim))
```

`-log(base)*2/dim`、`1/max_seq_len` 和 `2π` 都作为编译期常量传入。通用路径在 kernel 内
按输出 lane 直接生成所需逆频率，从而只依赖 timestamps 输入，不需要为频率表增加全局内存
读取。频率、相位和三角函数均使用 FP32。

MLU590-M9D 路径使用等价的表读取形式：batch 半区读取 `inv_freq`，time 半区读取对应的
`position_angles`。两种形式都避免了运行时 repeat、broadcast 和 concat。

### 合并 Cos 与 Sin 写回

cos 和 sin 共享完全相同的相位 `v`。kernel 只构造一次 `v`，随后分别执行 `tl.cos(v)` 和
`tl.sin(v)`。两个输出放在一块逻辑形状为 `[2,B,S,128]` 的连续布局中：前半区域为 cos，
后半区域为 sin，最终以两个 `[B,S,128]` 张量返回。

这种布局使两次 store 使用相同的连续 offset，仅相差一个固定区域偏移，同时保持参考实现的
二元组输出接口。

### Batch-Sequence Tile 选择

最后一维固定为 128，主要调优参数是每个 program 同时处理的位置数 `BM`：

- 较大 `BM` 减少 program 数和调度开销，但会同时保留更多位置的相位及三角函数结果；
- 较小 `BM` 降低寄存器工作集，并增加独立 program 数以覆盖更多计算单元；
- `num_warps` 决定 128 个频率 lane 与多个位置之间的线程分工；
- 本算子没有 K 循环或跨 tile 归约，因此所有通用路径均使用单级流水。

默认输入共有 `4*32=128` 个位置。各芯片从 `BM=1` 到 `BM=128` 分别选择不同粒度，反映了
后端三角函数指令吞吐、warp/wave 宽度、寄存器容量和启动成本的差异。

## 芯片特化

### Ascend 910B3

910B3 使用纯 Triton 单 kernel 路径，每个 program 处理 8 个 batch-sequence 位置。

- 配置：`BM=8`、`num_warps=2`、`num_stages=1`；
- 128 个位置被拆为 16 个 program，在三角函数工作集与核间并行度之间取得平衡；
- 每个 program 一次覆盖完整 128 维频率输出；
- 逆频率通过指数表达式直接生成，不读取运行时频率表；
- cos 和 sin 共享相位计算并连续写回。

最终结果为 `0.501295 ms -> 0.112990 ms`，加速比 `4.471x`。

### MetaX C500

C500 增大位置 tile，并使用较多 warp 分摊 `[32,128]` 的相位与三角函数计算。

- 配置：`BM=32`、`num_warps=8`、`num_stages=1`；
- 128 个位置由 4 个 program 覆盖；
- 64-lane wave 下的高 warp 配置为两类三角函数提供足够的 program 内并行度；
- batch/time 两半通过索引选择，不生成拼接张量；
- timestamps 每个位置只读取一次，并在全部 128 个输出维中复用。

最终结果为 `0.2402 ms -> 0.0467 ms`，加速比 `5.145x`。

### BI-V150

BI-V150 使用中等位置 tile，使单个 program 的寄存器规模保持适中，同时保留 8 个独立
program。

- 配置：`BM=16`、`num_warps=4`、`num_stages=1`；
- 每个 program 计算 `[16,128]` 的相位、cos 和 sin；
- batch 与 sequence 下标由展平位置直接恢复；
- inverse frequency、位置归一化和 timestamp 角度全部在寄存器中组合；
- 热路径不读取 position table，也不写入临时频率张量。

最终结果为 `0.330486 ms -> 0.065835 ms`，加速比 `5.020x`。

### Enflame S60

S60 使用一个 program 覆盖全部 128 个 batch-sequence 位置，以最大限度降低细粒度 kernel 的
program 调度成本。

- 配置：`BM=128`、`num_warps=4`、`num_stages=1`；
- grid 仅包含一个 program，内部生成完整 `[128,128]` 相位 tile；
- 四个 warp 共同执行逆频率、scale、cos/sin 和连续写回；
- 无跨 program 协作或归约；
- 输出边界与默认输入完全对齐，不需要尾部位置 mask。

最终结果为 `0.4791 ms -> 0.2133 ms`，加速比 `2.159x`。

### ZW810E

ZW810E 选择最细的位置粒度，每个 program 只负责一个 `(batch,sequence)` 位置。

- 配置：`BM=1`、`num_warps=2`、`num_stages=1`；
- 128 个 program 分别计算一行 128 维 cos/sin；
- 较小 tile 显著降低单 program 的寄存器工作集；
- 大量独立 program 提高 PPU 计算单元覆盖率；
- 每个 timestamp 只服务当前一行，不需要跨 program 数据共享。

最终结果为 `0.117343 ms -> 0.019517 ms`，加速比 `6.013x`。

### BW1000

BW1000 同样偏好较小位置 tile，但使用单 warp 执行每个 `[8,128]` 计算块。

- 配置：`BM=8`、`num_warps=1`、`num_stages=1`；
- 16 个 program 覆盖全部 128 个位置；
- wave64 下单 warp 足以覆盖频率维，避免额外的 warp 协作；
- 相位只在寄存器中存在，随后直接用于两种三角函数；
- 两个输出区域使用连续合并布局。

最终结果为 `0.3182 ms -> 0.0628 ms`，加速比 `5.070x`。

### S5000(PH100)

S5000(PH100) 使用通用的中等位置 tile，以四个 warp 平衡每个 program 的特殊函数吞吐和并行度。

- 配置：`BM=16`、`num_warps=4`、`num_stages=1`；
- 8 个 program 覆盖 128 个 batch-sequence 位置；
- 频率下标映射、batch/time 选择与 angle 乘法全部融合；
- 不落地 batch frequency、time frequency 或 concat 结果；
- cos/sin 直接写入最终 FP32 输出。

最终结果为 `0.2708 ms -> 0.0643 ms`，加速比 `4.217x`。

### P800

P800 使用 XPU 专用的直接 Triton 启动路径，并缩小位置 tile 以控制 UniSRAM 和寄存器工作集。

- 配置：`BM=8`、`num_warps=1`、`num_stages=1`；
- 每个 program 一次计算 8 个位置的完整 128 维频率；
- inverse frequency 在 kernel 内由指数形式构造；
- 单 warp 避免该后端上细粒度特殊函数的额外协作开销；
- 16 个 program 提供足够的 XPU 核间并行度。

最终结果为 `0.586260 ms -> 0.101691 ms`，加速比 `5.765x`。

### NVIDIA H200

H200 使用单个纯 Triton kernel 融合完整 rotary 构造，并选择中等位置 tile。

- 配置：`BM=16`、`num_warps=4`、`num_stages=1`；
- 8 个 program 覆盖全部输入位置；
- 每个 program 读取 16 个 timestamps，生成 `[16,128]` 相位；
- batch/time 频率、repeat、broadcast、concat 和角度乘法全部由索引表达式消除；
- cos 与 sin 在同一次 kernel 中计算并写回。

最终结果为 `0.138266 ms -> 0.015790 ms`，加速比 `8.757x`。该时间已接近 H200 的单
kernel 启动与同步成本。

### MLU590-M9D

MLU590-M9D 使用 KernelSwift 平台生成的纯 Triton 融合 kernel。grid 分别沿输出维、
sequence 和 batch 三个方向展开，每个 program 负责一个位置的完整 128 维输出。

- 配置：`BLOCK_D=128`、`num_warps=4`、`num_stages=2`；
- batch 半区按重复下标读取 32 项 `inv_freq`；
- time 半区直接读取当前 sequence 行的 64 项 `position_angles`；
- timestamp 和 `-2π` 只计算一次，并同时作用于两个频率半区；
- 合并后的相位直接执行 cos/sin，不生成 broadcast 或 concat 中间张量。

该版本保持 KernelSwift 平台生成的算法结构。平台 40 轮结果通过编译与正确性校验，加速比为
`1.770x`。

## 配置汇总

| 芯片 | 主要结构 | 关键配置 | 加速比 |
|---|---|---|---:|
| Ascend 910B3 | 单 kernel 展平位置 | `BM8, nw2, ns1` | 4.471x |
| MetaX C500 | 大位置 tile | `BM32, nw8, ns1` | 5.145x |
| BI-V150 | 中等位置 tile | `BM16, nw4, ns1` | 5.020x |
| Enflame S60 | 单 program 全位置 | `BM128, nw4, ns1` | 2.159x |
| ZW810E | 单位置 program | `BM1, nw2, ns1` | 6.013x |
| BW1000 | wave64 小位置 tile | `BM8, nw1, ns1` | 5.070x |
| S5000(PH100) | 中等位置 tile | `BM16, nw4, ns1` | 4.217x |
| P800 | XPU 直接 Triton 路径 | `BM8, nw1, ns1` | 5.765x |
| NVIDIA H200 | 单 kernel 展平位置 | `BM16, nw4, ns1` | 8.757x |
| MLU590-M9D | 三维 grid 融合 | `BD128, nw4, ns2` | 1.770x |

## 正确性要点

- 保持 `inv_freq[k] = base ** (-2k/dim)` 的频率定义；
- batch 位置使用 `b/max_seq_len`，time 位置使用 `s/max_seq_len*2π`；
- 每项基础逆频率严格重复两次，batch 与 time 两半各包含 `dim=64` 项；
- timestamp 角度保持负号和 `2π` 系数；
- batch 频率始终位于输出前半区，time 频率始终位于后半区；
- cos 和 sin 使用完全相同的 FP32 相位；
- 尾部位置 mask 只屏蔽超出 `B*seq_len` 的 program lane；
- 最终返回两个 `[B,seq_len,2*dim]` FP32 张量，与参考实现的形状、dtype 和顺序一致。
