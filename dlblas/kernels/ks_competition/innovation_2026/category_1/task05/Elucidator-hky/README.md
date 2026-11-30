# 2026 KernelSwift 算子创新大赛 — 赛道一 Task05：MusicFlamingoRotaryEmbedding

- **参赛选手**：何开元（个人赛）
- **平台账号**：hekaiyuan2026（OpenXLab 浦源）
- **UID**：933100274（OpenXLab 账号 uid）
- **提交文件**：`musicflamingo_rotary_triton.py`（含 `ModelNew`，并提供与参考实现签名一致的 `Model`）
- **版本**：2026-08-03 六款国产芯片实测版（核心实现与最终参赛评审提交版本逐字节一致）

## 一、作品说明

Task05 要求优化 MusicFlamingoRotaryEmbedding：输入 `timestamps [B, seq_len]`，
输出批次（song）频率与时间频率拼接后的 `(cos, sin)`，形状均为 `[B, seq_len, 2*dim]`。

参考实现每次 forward 执行 arange / div / mul / repeat_interleave / broadcast /
cat / mul / cos / sin 等 **约 12 个独立小算子**；题设规模（B=4, SEQ=32, dim=64）
下总数据量仅 16K 元素，耗时几乎全部来自逐算子开销而非算术本身。

## 二、优化方案

1. **代数化简 + 常量预计算**
   `freqs[b,s,d] = base[b,s,d] × (-2π·timestamps[b,s])`，其中 `base` 前 dim 维只依赖
   (b,d)、后 dim 维只依赖 (s,d)，**与输入值无关** → 首次调用时一次性预计算为连续矩阵
   `[B*S, 2*dim]` 并按 (B, seq_len, device) 缓存。

2. **单 kernel 全融合**
   每次 forward 只需一个 Triton kernel：读 timestamps 与 base，一次算出并写出 cos、sin
   两个输出，把参考实现的十余次算子调度压缩为一次。

3. **kernel 形状运行时竞速**
   同时提供三种形状——每行一个 program、2D 整行分块（无整数除法、无掩码）、展平 1D 分块
   （带掩码，通用）——在预热期实测择优。这是必要的：实测昇腾上 2D 分块 R=4（52.7 µs）比
   每行一个 program（61.9 µs）快 15%，而展平 BLK=8192 慢到 245.6 µs；同一组候选在 NVIDIA
   上排序完全不同。写死任何一种都会在某些芯片上吃亏。

4. **发射机制竞速 + 逐位校验**
   取出已编译 kernel 的低层 runner 直接发射，绕开每次调用的 JIT 调度开销；由于各 Triton
   版本与厂商分支的 runner 签名不同，实现为「多候选依次尝试，**只有输出与标准发射逐位
   一致者才被启用**」，无法识别的运行时自动退回标准发射（仍是自定义 kernel，不是 PyTorch）。
   形状竞速会在缓存中留下多个特化产物，故遍历全部产物、由逐位校验挑出正确的那个——
   这一点实测很关键：修正前 NVIDIA 上时快时慢（26 µs / 44 µs），修正后稳定 26 µs。

5. **不使用图捕获机制（CUDA Graph 等）——基于实测的取舍**
   在国产芯片上实测：燧原 S60 上**只要捕获过一次图，之后所有普通启动永久变慢约 11 倍**
   （151.9 µs → 1671.1 µs，删除图对象也不恢复）；昇腾上变慢约 50%；沐曦上无收益。
   由于该副作用不可逆，"先捕获试试"本身就不安全，因此本作品完全不用图机制。
   （早期用图的版本在燧原上加速比仅 1.06x，且污染整机状态后连参考实现都从 0.44 ms
   劣化到 3.3 ms；去掉后两者同时恢复。详见 `benchmark_results.md`。）

**计时口径**：两处竞速都按「单次调用 + 同步」的延迟计时并取中位数，与调用方（及官方
评测脚本）真正感知的口径一致；按批量吞吐计时会选出错误的候选。

**输出缓冲复用边界**：`forward` 复用预先分配的输出缓冲 `self._out`（即返回的 `(cos, sin)`），
下一次调用会原地覆盖前一次结果；如果调用方需要跨多次调用长期持有返回值，应主动对输出做 `.clone()` 复制。
此外，若调用方持续传入新输入张量（触发指针重绑定达 4 次后），实现会自动切换为内部静态输入缓冲并拷入新值；
本实现适用于固定初始化参数与固定设备实例，切换设备或参数时需重新创建实例。

**合规性**：任何路径下每次 forward 都真实执行自定义 Triton kernel；低层发射是同一编译
产物的直接调用且启用前经逐位校验；不存在用异常捕获/条件分支跳过自定义算子、或
fallback 到 PyTorch 内置算子的情况。

## 三、性能测试结果

官方 `benchmarks/ks/auto_bench.py` 默认参数，**六款国产芯片真机**各连测 3–5 轮，正确性全部通过。
原始输出与支撑测量见 `benchmark_results.md`。

| 芯片 | 加速比 | 本作品单次 forward |
|---|---|---|
| **天数智芯 BI-V150** | **4.94x – 5.12x** | 60 – 62 µs |
| **摩尔线程 MTT S5000** | **4.31x – 4.65x** | 56 – 66 µs |
| **沐曦 曦云 C500** | **2.95x – 4.03x** | 62 – 73 µs |
| **华为昇腾 910B** | **2.49x – 2.72x** | 40 – 43 µs |
| **海光 BW1000** | **2.46x – 2.54x** | 119 – 125 µs |
| **燧原 S60** | **1.89x – 2.13x** | 206 – 235 µs |
| NVIDIA RTX 4080S（对照） | 7.67x – 7.92x | 26 µs |

**加速来源分账**（主动披露，便于评委判读）：本题参考实现的算术量可忽略（16K 元素），
耗时几乎全部是逐算子的调度开销，因此收益天然分成两块——

| 来源 | 做法 | 贡献（以昇腾 910B 实测为例） |
|---|---|---|
| ① 算子本身（kernel 层） | 代数化简 + 常量预计算 + 单 kernel 融合，把参考实现约 12 次算子调度压成 1 次；再由形状竞速选出该芯片最优分块（2D R=4：52.7 µs vs 每行一 program 61.9 µs，**约 1.17x**） | 参考实现 v0 ≈ 105–110 µs → 单 kernel 标准发射 ≈ 54 µs，**约 2.0x** |
| ② 宿主端调用开销 | 低层直接发射（绕过每次调用的 JIT 调度），启用前经逐位校验 | 54 µs → 40 µs，**约 1.35x** |
| 合计 | | **约 2.6x**（与端到端实测 2.49–2.72x 一致） |

其他芯片的两段占比不同（如天数上宿主端收益更大），但结构一致：**①是算子级优化，②是调用
路径优化，两者都不涉及跳过自定义 kernel**。

壁仞 106M 未列入：所用平台镜像中 torch 为 CPU 版、Triton 报 `0 active drivers`，
无法运行任何 Triton 算子，与本作品无关。

**复现**（官方参考实现位于上层 `../MusicFlamingoRotaryEmbedding.py`，已采用 `device="cpu"` 由评测脚本搬运至目标加速器；本作品代码跨后端通用、无需修改）：

```bash
# 在仓库根目录执行
python benchmarks/ks/auto_bench.py \
    --v0_file dlblas/kernels/ks_competition/innovation_2026/category_1/task05/MusicFlamingoRotaryEmbedding.py \
    --v1_file dlblas/kernels/ks_competition/innovation_2026/category_1/task05/Elucidator-hky/musicflamingo_rotary_triton.py

# 或在本目录下相对调用
python ../../../../../../../benchmarks/ks/auto_bench.py \
    --v0_file ../MusicFlamingoRotaryEmbedding.py \
    --v1_file musicflamingo_rotary_triton.py
```

## 四、正确性回归

2026-08-03 参赛自测阶段完成了 13 项正确性回归（摘要见 `benchmark_results.md`）：
覆盖 6 组不同 shape（含 `B=1, S=1` 及 `dim=32/128`）、原地修改输入后重复调用、
每次传入新张量（验证指针漂移重绑定）与非连续输入。
昇腾 / 沐曦 / 燧原 / 海光 / 天数 / 摩尔 六款国产芯片均通过（`FAILURES: 0`）。

## 五、环境配置

见 `requirements.txt`：仅依赖 torch 与 triton（版本随目标芯片栈），无其他三方库。
实测组合：torch 2.5.1+cu124 / 2.6.0+metax / 2.7.1(corex) / 2.8.0+torch_npu /
2.9.0(dtk) / 2.10.0+torch_gcu / torch_musa，triton 3.0.0 / 3.1.0 / 3.2.0 / 3.5.1 / 3.6.0。文件编码 UTF-8，兼容 Python 3.10+。

## 六、原创声明

本作品由参赛选手何开元独立完成并拥有全部权利；Triton kernel、预计算方案、形状与发射
机制的竞速调度逻辑均为原创实现，未抄袭任何第三方参赛作品；引用的公开资料仅为
PyTorch / Triton 官方文档与大赛官方评测脚本（仓库内 `benchmarks/ks/auto_bench.py`）。
同意大赛组委会依据赛事规则对作品进行评测与展示。

——何开元 2026-08-03
