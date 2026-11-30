# 性能实测原始记录

评测脚本：官方 `auto_bench.py`（DeepLink-org/DLBlas, benchmarks/ks/），默认参数
（atol=rtol=1e-2、warmup=200、repeat=500，取 500 次中位数）。
非 CUDA 后端的 v0 由题面 `input_code.py` 替换 device 字符串得到（如 `"cuda"`→`"npu"`），
本作品代码本身跨后端通用、无需修改。

## 一、七款芯片实测（2026-08-03，每款连测 3–5 轮，全部通过正确性校验）

### 华为昇腾 910B（torch 2.8.0 + torch_npu, triton-ascend 3.2.0）

```
PASS accuracy; v0=0.109764 ms, v1=0.040348 ms, speedup=2.720x
PASS accuracy; v0=0.107832 ms, v1=0.043237 ms, speedup=2.494x
PASS accuracy; v0=0.108146 ms, v1=0.041959 ms, speedup=2.577x
PASS accuracy; v0=0.105363 ms, v1=0.040165 ms, speedup=2.623x
PASS accuracy; v0=0.109865 ms, v1=0.040662 ms, speedup=2.702x
```

### 沐曦 曦云 C500（torch 2.6.0+metax3.2.1.3, triton 3.0.0）

```
PASS accuracy; v0=0.215821 ms, v1=0.073168 ms, speedup=2.950x
PASS accuracy; v0=0.224444 ms, v1=0.067507 ms, speedup=3.325x
PASS accuracy; v0=0.223498 ms, v1=0.063654 ms, speedup=3.511x
PASS accuracy; v0=0.252285 ms, v1=0.063001 ms, speedup=4.004x
PASS accuracy; v0=0.251603 ms, v1=0.062366 ms, speedup=4.034x
```

### 燧原 S60（torch 2.10.0 + torch_gcu, triton 3.6.0）

```
PASS accuracy; v0=0.437259 ms, v1=0.205570 ms, speedup=2.127x
PASS accuracy; v0=0.444301 ms, v1=0.235130 ms, speedup=1.890x
PASS accuracy; v0=0.445951 ms, v1=0.218429 ms, speedup=2.042x
PASS accuracy; v0=0.452601 ms, v1=0.225415 ms, speedup=2.008x
PASS accuracy; v0=0.453930 ms, v1=0.222992 ms, speedup=2.036x
```


### 海光 BW1000（torch 2.9.0, triton 3.5.1）

```
PASS accuracy; v0=0.306815 ms, v1=0.124620 ms, speedup=2.462x
PASS accuracy; v0=0.304126 ms, v1=0.123470 ms, speedup=2.463x
PASS accuracy; v0=0.300721 ms, v1=0.118650 ms, speedup=2.535x
```

### 天数智芯 BI-V150（torch 2.7.1, triton 3.1.0）

```
PASS accuracy; v0=0.310552 ms, v1=0.061574 ms, speedup=5.044x
PASS accuracy; v0=0.307850 ms, v1=0.060106 ms, speedup=5.122x
PASS accuracy; v0=0.308363 ms, v1=0.062444 ms, speedup=4.938x
```

### 摩尔线程 MTT S5000（torch + torch_musa, triton 3.2.0）

```
PASS accuracy; v0=0.253680 ms, v1=0.058098 ms, speedup=4.366x
PASS accuracy; v0=0.251416 ms, v1=0.056040 ms, speedup=4.486x
PASS accuracy; v0=0.294624 ms, v1=0.063385 ms, speedup=4.648x
PASS accuracy; v0=0.259426 ms, v1=0.056756 ms, speedup=4.571x
PASS accuracy; v0=0.286243 ms, v1=0.066379 ms, speedup=4.312x
```

### NVIDIA RTX 4080 SUPER（torch 2.5.1+cu124, triton 3.1.0，对照用）

```
PASS accuracy; v0=0.202870 ms, v1=0.026386 ms, speedup=7.689x
PASS accuracy; v0=0.205539 ms, v1=0.025943 ms, speedup=7.923x
PASS accuracy; v0=0.205806 ms, v1=0.026831 ms, speedup=7.670x
PASS accuracy; v0=0.205492 ms, v1=0.026415 ms, speedup=7.779x
PASS accuracy; v0=0.205027 ms, v1=0.025989 ms, speedup=7.889x
```

**汇总**

| 芯片 | 加速比区间 | 本作品单次 forward |
|---|---|---|
| 天数智芯 BI-V150 | **4.94x – 5.12x** | 60 – 62 µs |
| 摩尔线程 MTT S5000 | **4.31x – 4.65x** | 56 – 66 µs |
| 沐曦 曦云 C500 | **2.95x – 4.03x** | 62 – 73 µs |
| 华为昇腾 910B | **2.49x – 2.72x** | 40 – 43 µs |
| 海光 BW1000 | **2.46x – 2.54x** | 119 – 125 µs |
| 燧原 S60 | **1.89x – 2.13x** | 206 – 235 µs |
| NVIDIA 4080S（对照） | 7.67x – 7.92x | 26 µs |

壁仞 106M：所用平台镜像中 torch 为 CPU 版、Triton 报 `0 active drivers`，
无法运行任何 Triton 算子，与本作品无关，故未列入。

## 二、支撑设计取舍的测量

以下测量解释了实现里几个不明显的决定，均可用附带脚本复现。

### 1. 图捕获（CUDA Graph 类机制）在国产芯片上有害 —— 故本作品不使用

同一个 Triton kernel，测「捕获前的普通启动 / 图重放 / 捕获后的普通启动」：

| 芯片 | 捕获前普通启动 | 图重放 | **捕获后**普通启动 |
|---|---|---|---|
| 燧原 S60 | 151.9 µs | 1670.9 µs | **1671.1 µs**（删除图对象后仍 1669 µs，进程内不可恢复） |
| 昇腾 910B | 54.2 µs | 78.1 µs | **80.9 µs** |
| 沐曦 C500 | 66.0 µs | 72.7 µs | 66.2 µs |

即：在燧原上**只要捕获过一次图，之后所有普通启动永久变慢约 11 倍**；昇腾上变慢约 50%。
由于该副作用不可逆，"先捕获试试快不快"这种投机做法本身就是不安全的，因此本作品完全
不使用图机制，只靠低层直接发射 + 形状自适应。

（早期使用图捕获的版本在燧原上加速比仅 1.06x，且因污染了整机状态，连参考实现 v0 都从
0.44 ms 劣化到 3.3 ms；去掉图机制后两者同时恢复正常。）

### 2. 评测框架自身的固定开销（noop forward + sync_devices）

| 芯片 | 框架底噪 |
|---|---|
| 昇腾 910B | 10.3 µs |
| 燧原 S60 | 96.2 µs |

底噪对 v0/v1 是同一份加项，故不影响公平性；但它说明昇腾上剩余时间几乎全部是 kernel
执行本身，优化重点应放在 kernel 形状而非启动开销 —— 这正是形状竞速要解决的问题。

### 3. kernel 形状在不同芯片上最优解不同（昇腾实测，单次启动+同步）

| 形状 | 昇腾耗时 |
|---|---|
| 每行一个 program | 61.9 µs |
| **2D 整行分块 R=4** | **52.7 µs** |
| 2D 整行分块 R=16 | 56.3 µs |
| 展平 1D BLK=512 | 66.7 µs |
| 展平 1D BLK=2048 | 103.1 µs |
| 展平 1D BLK=8192 | 245.6 µs |

同一组候选在 NVIDIA 上的排序与此不同，所以形状由运行时竞速决定，而非写死。

## 三、正确性回归（`test_correctness.py`，六款国产芯片各 13 项全通过）

覆盖：6 组不同 shape（含 B=1,S=1 与 dim=32/128）、原地修改输入后重复调用（验证热路径
读取的是输入张量的实时内存）、每次传入新张量（验证指针漂移后的重绑定）、非连续输入。
六款芯片（昇腾/沐曦/燧原/海光/天数/摩尔）均 `FAILURES: 0`。
