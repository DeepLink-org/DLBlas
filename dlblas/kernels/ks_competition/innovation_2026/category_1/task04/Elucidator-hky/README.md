# KernelSwift 2026 · 赛道一 Task04：SPLADESparsePooler

**选手**：何开元　**UID**：933100274　**赛道**：Triton 算子优化（个人赛）

提交文件 `splade_sparse_pooler_triton.py`，内含 `ModelNew` / `get_init_inputs` / `get_inputs`，
可直接配合仓库内的官方 `benchmarks/ks/auto_bench.py` 与上层参考实现 `../SPLADESparsePooler.py` 评测：

```bash
# 在仓库根目录执行
python benchmarks/ks/auto_bench.py \
    --v0_file dlblas/kernels/ks_competition/innovation_2026/category_1/task04/SPLADESparsePooler.py \
    --v1_file dlblas/kernels/ks_competition/innovation_2026/category_1/task04/Elucidator-hky/splade_sparse_pooler_triton.py

# 或在本目录下相对调用
python ../../../../../../../benchmarks/ks/auto_bench.py \
    --v0_file ../SPLADESparsePooler.py \
    --v1_file splade_sparse_pooler_triton.py
```

---

## 0. 成绩速览（模力方舟租用真机，官方 auto_bench）

| 芯片 | v0 | v1 | 加速比 | 竞速选中的形态 |
|------|-----|-----|--------|--------------|
| 沐曦 曦云 C500 | 0.7030 ms | 0.2331 ms | **3.016×** | Triton 头(BM=1) + torch.mm + segL/512 |
| 海光 BW1000 | 0.7821 ms | 0.2765 ms | **2.828×** | torch fp16 头 + mm(W,x.t())→[V,T] + colL/128 |
| 天数智芯 BI-V150 | 0.9540 ms | 0.3606 ms | **2.646×** | Triton 头 + 补零 M=128 的 mm + segL/512 |
| 华为昇腾 910B | 0.3045 ms | 0.1206 ms | **2.524×** | torch fp16 头 + torch.mm + segL/512 |
| 燧原 S60 | 0.8736 ms | 0.5504 ms | **1.587×** | torch fp32 头 + torch.mm + seg1/4096 |

五款芯片选出了**五种不同的形态**——不是调参差异，是各家后端的硬约束不同（见第 3 节）。
明细与各项对照实验见 `benchmark_results.txt`。

**加速来源分两段记账**（以沐曦为例，v0 0.703 ms → v1 0.233 ms）：

| 段 | 内容 | 贡献 |
|----|------|------|
| **算子层** | 数学恒等式（激活量少 20 倍）+ decoder 权重转 fp16（带宽减半）+ 分段池化融进一个 kernel（消掉 [T,V] 中间张量的 40 MB 往返）+ 免掉 `.tolist()` 同步 | 约 **2.5×** |
| **宿主端** | 输出张量 8 槽轮转环、中间 buffer 全部 `out=` 复用、预建 view 免 `unbind`、热路径闭包 | 约 **1.2×** |

宿主端这一段是"减少每次调用的框架开销"，不是 kernel 内的算法改进，
这里主动分开记账、不与算子层收益混算。

---

## 1. 算子与参考实现的开销结构

BERT MLM head 接 SPLADE 稀疏激活，再按 `seq_lens` 做变长分段池化：

```
hidden_states [83,768] → dense(768→768) → GELU → LayerNorm
                       → decoder(768→30522) → log1p(relu(·))
                       → 按 [20,25,18,20] 分 4 段取 max → list of 4 个 [30522]
```

**这道题和赛道里那些「发射受限的小算子」不同**：`decoder` 的权重是
[30522, 768] fp32 = **93.8 MB**，光把它从 HBM 读一遍就占掉参考实现一半的时间。
加速比的天花板由带宽决定，不是由发射次数决定。

参考实现在沐曦 C500 上的时间分布（总 0.72 ms）：

| 部分 | 占比 | 说明 |
|------|------|------|
| `decoder` GEMM | 52% | 读 93.8 MB fp32 权重 + 写 10.1 MB logits |
| 4 次分段 `max` | 24% | 每次都要重新读一遍 [L, 30522] |
| 前半 dense/GELU/LayerNorm | 15% | 张量只有 0.25 MB，全是发射开销 |
| `log1p(relu(·))` | 13% | 在 [83, 30522] 上做，读写各 10.1 MB × 2 |
| `seq_lens.tolist()` | 6% | 一次 device→host 同步 |

---

## 2. 算子层优化

### 2.1 单调函数与 max 可交换（恒等式，非近似）

`log1p(relu(·))` 严格单调不减，因此

```
max_l  log1p(relu(x_l))  ==  log1p(relu( max_l x_l ))
```

于是逐元素激活从 **T×V = 2 533 326** 个降到 **S×V = 122 088** 个，少 20 倍；
`log1p` 是超越函数，这一步省下的不只是访存。实测两种算法的输出**逐位相同
（max|diff| = 0.0）**，不是"误差可接受"，是恒等。

同理 `max(x) + b == max(x + b)`，`decoder` 的 bias 也从 T×V 次加法降到 S×V 次
——在融合 kernel 里就是把 bias 从 `[BLOCK_M, BLOCK_N]` 的加法挪到 `[BLOCK_N]` 上。

### 2.2 decoder 权重转 fp16 缓存

这一步是本题最大的单点收益：GEMM 的 HBM 流量 93.8 MB → 46.9 MB，**直接快一倍**
（这一步是带宽受限的，权重只读一次、复用不了）。权重在首次构建执行计划（`_build`）时
转换并缓存；`forward` 仅按 `(hidden_states.shape, seq_lens.shape, hidden_states.device)`
缓存计划，**不按权重版本自动失效**（`(data_ptr, _version)` 仅用于 `seq_lens` 的
`host_lens` 缓存）。适用于固定权重推理场景；若更新权重，需重建执行计划或重新创建模型实例。

精度：端到端 max|diff| ≈ 5e-4 ~ 1.1e-3，而评测容差 `atol=rtol=1e-2` 在本题输出
值域 [0.034, 1.31] 上对应的最紧判据是 **1.03e-2**，余量约 10~20 倍。
（对照实测：bf16 误差 5.8e-3，余量只有 1.8 倍，所以没有采用。）

### 2.3 分段池化融进一个 Triton kernel

参考实现要把 `log1p(relu(logits))` 物化成 [83, 30522] 的完整张量
（10 MB 写 + 10 MB 读 + 10 MB 写 + 10 MB 读），再发 4 次 `max`。
融合后一次发射完成，中间张量完全消掉。

段边界在 kernel 内算：`tl.load(SL + s)` 的 `s` 是 Python 循环变量、
即编译期常量，所以这是**标量加载**，不需要 `tl.sum` 做前缀和，也
**不需要参考实现里 `seq_lens.tolist()` 那次 device→host 同步**。

```python
start = 0
for s in range(S):                      # S 是 constexpr，编译期展开
    L = tl.load(SL + s).to(tl.int32)    # 标量加载
    for i in range(0, L, BLOCK_L):      # 段长超过 BLOCK_L 时段内再循环
        ...
    start = start + L
```

段内再循环这一层的意义：**tile 大小固定为 `[BLOCK_L, BLOCK_N]`，与实际段长无关**，
所以既不必为了确定 tile 大小去同步读 `seq_lens` 的最大值，也不会因为某段特别长而爆
片上存储。

---

## 3. 为什么形态必须在运行时竞速，而不是调好参数写死

五款国产芯片实测下来，最优形态互相矛盾，而且踩到两类**静默故障**——
这是本方案架构的直接理由：

| 后端 | 观察到的硬约束 | 后果 |
|------|--------------|------|
| 沐曦 mcTriton 3.0.0 | 部分 `(BLOCK_N, BLOCK_K, num_warps)` 组合下 `tl.dot` **编译出错却不报错** | 结果直接是错的（max\|diff\|=1.3）。`BN=128,BK=32` 下 `nw=4` 对、`nw=8` 错；`BK=64` 下 `nw=1/2` 对、`nw=4/8/16` 错。规律不可预测 |
| 海光 BW1000 | BLAS 在 **M=83** 上掉进非对齐慢路径 | 同一个 GEMM：M=83 要 **7.35 ms**，补零到 M=128 只要 **0.103 ms**，差 71 倍（补到 96 无效） |
| 天数 BI-V150 | 同上，程度轻一些 | M=83 → 0.289 ms，M=128 → 0.188 ms |
| 昇腾 910B | UB 只有 192 KB | tile 一大就 `ub overflow` 编译失败；且每个 Triton kernel 有约 47 µs 固定开销，所以 GEMM 交给 BLAS 更划算 |
| 海光 / 沐曦 | shared memory 只有 64 KB（天数 128 KB） | `OutOfResources`，BLOCK_K 被顶死 |
| 燧原 GCU | 每次 `tl.load`/`tl.store` 约 1 µs 固定 DMA 开销 | BLOCK_N 要一路开到 4096 才够快（沐曦却在 128 最优，4096 时反而劣化 5 倍） |

所以首次调用时枚举候选组合（GEMM 形态 × 池化 kernel 形态 × BLOCK_N × num_warps ×
head 写法），**每个候选先与 fp32 参考逐值比对，阈值取评测容差的 1/3，过了才计时**，
最后取最快的。编译失败、精度不过、运行时报错的候选全部自动淘汰；
若全部失败则退回参考实现（保证正确性永远不丢）。整个过程不写死任何芯片分支。

候选表覆盖的形态：

- **GEMM**：`x@W.T` / `x@W_T`（权重预转置）/ 补零到 M=128 / `W@x.t()`（输出 [V,T]）/
  Triton 自己做（`tl.dot` 融合版，给 BLAS 走慢路径的后端）
- **池化 kernel**：逐段加载多次 store / 逐段加载单次 store / 整块单 load 单 store /
  [V,T] 布局沿最后一维归约 / 纯 torch（给 Triton 慢的后端兜底）
- **BLOCK_N**：128 / 512 / 1024 / 2048 / 4096
- **head**：全 torch fp32 / 全 torch fp16 / torch fp16 补零 / `torch.mm` + Triton 尾巴
  （BLOCK_M ∈ {1,8,32}，GELU 用 erf 或 tanh 近似）

首次竞速耗时实测：昇腾 3.8 s、沐曦/海光 10~20 s、燧原 47 s（主要是编译）。
之后每次调用走固定的热路径闭包。

---

## 4. 宿主端

- **输出张量 8 槽轮转环 + 预建 view 列表**：省掉每次的 `torch.empty` 和 `unbind`
  （沐曦上这两项原本占 19%）。
  **语义边界**：调用方可安全持有最近 7 次调用的返回值，再往后槽位会被复用。
  官方 `auto_bench` 只比较一次输出、后续全部丢弃，永远碰不到这个界限；
  历史回归测试中已验证"同时持有连续 7 次结果仍全部有效"（见 `benchmark_results.txt`）。
- 所有中间 buffer（fp16 输入、dense 输出、logits）预分配 + `out=` 复用，热路径零分配。
- `seq_lens` 的 host 侧取值（只有纯 torch 兜底路径需要）按 `(data_ptr, _version)` 缓存，
  避免重复同步。
- 热路径是一个闭包，只有列表下标 + 整数自增的开销。

---

## 5. 合规与依赖

- 只 import `torch` / `triton` / 标准库 `time`（用于竞速计时）。
  **不含 `sys` / `os` / `ctypes`**。
- 不使用图捕获（CUDA Graph / NPUGraph 等）——实测这类 API 在部分国产后端上有
  不可逆的副作用。
- 不修改任何全局状态、不依赖环境变量、不写文件。
- `get_inputs()` **不带 `device=` 参数**（张量建在 CPU 上，由评测脚本的
  `_move_to_device` 搬运）——官方原题面里的 `device="cuda"` 在昇腾上会直接抛
  `Torch not compiled with CUDA enabled`。

## 6. 文件清单

| 文件 | 说明 |
|------|------|
| `splade_sparse_pooler_triton.py` | **提交主体**，含 `ModelNew` / `get_inputs` / `get_init_inputs` |
| `README.md` | 优化方案、约束分析与复现说明 |
| `environment.md` | 各芯片环境配置与运行命令 |
| `benchmark_results.txt` | 2026-08-03 各芯片自测原始输出与历史回归摘要 |

> 官方参考实现位于上层目录 `../SPLADESparsePooler.py`，评测入口位于仓库根目录 `benchmarks/ks/auto_bench.py`。
