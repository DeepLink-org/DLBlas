# KernelSwift 启元赛道 · 拖拉机拉拖

本目录收录拖拉机拉拖提交的四个 NineToothed 算子，来源为 ntops 分支 `kernelswift-competition-tuolajilatuo` 的最近五个提交。[ntops PR #106](https://github.com/InfiniTensor/ntops/pull/106)

| 赛题 | PyTorch 入口（`ntops.torch`） | ntops 提交 |
| --- | --- | --- |
| T1（获奖）· MXFP4 W4A16 分组专家矩阵乘 | `mxfp4_w4a16_grouped_mm` | `2f7b26d` |
| T2 · Block-Scaled FP8 矩阵乘 | `block_scaled_fp8_mm` | `6ec3332` |
| T3（获奖）· Gated RMSNorm 融合算子 | `rms_norm_gated` | `3544f0d` |
| T4 · MLA RoPE 与压缩 KV Cache 写入融合 | `fused_mla_rope_cache_write` | `6de173f` |

`d322c2f` 加入共用评测脚本、benchmark 和报告。[ntops.patch](ntops.patch) 保留该提交范围内的全部 22 个文件改动，包括 DSL 实现、Torch 封装和导出、定向测试及原始文档。还原后的 `docs/technical_report.md` 和 `docs/build_and_evaluate.md` 提供原始技术细节、实验结果及评测说明。

## 准备源码

在本目录用 Bash 和 Git 执行以下命令。准备脚本从 `97e32090df847db75f1dc48372b57594517b429d` 检出 ntops 基线、应用补丁，并核对 Git 源码树是否与 `d322c2f9e92454e9d83b600c204623d58346dab1` 一致。目标目录须是尚未创建的路径，且其父目录已存在。

```bash
ntops_work=/tmp/ntops-tuolajilatuo
bash scripts/prepare.sh "$ntops_work" /data/ntops
cd "$ntops_work"
```

在没有本地 ntops 仓库的主机上，省略 `/data/ntops` 参数即可从 [参赛者的 ntops 仓库](https://github.com/xu-zhengzhong/ntops) 获取同一基线。此步骤只使用 Git，无需安装 Python 依赖或访问加速卡。

## 平台环境

在对应厂商的 Linux 镜像或 SDK 环境中使用 Python 3.10 及以上版本。先准备与设备驱动和运行时配套的厂商 PyTorch 和 Triton。下表是原技术报告的实验环境。

| 平台 | 设备 | PyTorch | Triton 与运行时 |
| --- | --- | --- | --- |
| 海光 | BW / gfx936 | `2.9.0+das.opt1.dtk2604` | `3.5.1+das.opt1.dtk2604.torch290`，HIP `6.3.26093` |
| 天数智芯 | Iluvatar MR-V100 | `2.7.1+corex.4.4.0` | `3.1.0+corex.4.4.0`，CoreX 4.4.0，CUDA 兼容版本 `10.2` |

- **海光 BW / gfx936**。PyTorch 通过 `torch.version.hip` 和 `torch.cuda` 暴露 HIP 版本和设备。T1 使用 FP32 reduction 路径，routed 模式固定单 wave。T2 使用 FP8 dot，固定单 wave 和单 stage。保留提交中的配置，报告记录了 gfx936 上扩大部分编译候选会导致编译器进程退出。
- **天数 MR-V100**。PyTorch 通过 `torch.corex` 标识 CoreX，通过 `torch.cuda` 暴露设备。T1 使用 BF16 dot，报告所用的 PyTorch 环境以 `uint8` 保存 packed MXFP4 编码。T2 使用 BF16 dot 路径，公开输入仍为 `torch.float8_e4m3fn`。
- 两个平台均需支持 `torch.float8_e4m3fn` 才能导入本版本的 ntops。T3 和 T4 使用原提交中的 NineToothed 调优候选，并分别在各自设备上完成 JIT 和调优。

## 安装与构建

ntops 声明 `ninetoothed>=0.16.0`。技术报告描述了 SSA 编译路径，但未记录实际使用的 NineToothed 提交。以下方案选用包含 SSA 的官方 NineToothed 0.26.0 源码提交 `b77f930` 作为固定起点，实际编译兼容性需在目标设备上确认。[NineToothed 源码提交](https://github.com/InfiniTensor/ninetoothed/commit/b77f930dc6c8b016e09adf33570d55a7bc8376c1)

在还原后的 ntops 根目录执行。保留厂商镜像自带的 torch 和 triton，使用 `--no-deps` 安装 NineToothed 与 ntops。pip 在隔离的构建环境中安装 `hatchling`。NineToothed 的其余运行依赖为 `numpy>=1.26.4` 和 `sympy>=1.13.0`，定向测试依赖为 `pytest` 和 `pytest-cov`。使用厂商 SDK 环境中的 Triton JIT 编译工具链。

```bash
python -m pip install 'numpy>=1.26.4' 'sympy>=1.13.0' pytest pytest-cov
python -m pip install --no-deps \
  'ninetoothed @ git+https://github.com/InfiniTensor/ninetoothed.git@b77f930dc6c8b016e09adf33570d55a7bc8376c1'
python -m pip install --no-deps -e '.[testing]'
export NINETOOTHED_BACKEND=triton

# 海光环境选用此行
export RESULT_ROOT="$PWD/artifacts/hygon-bw"
# 天数环境改用以下值
# export RESULT_ROOT="$PWD/artifacts/iluvatar-mr-v100"

SKIP_INSTALL=1 PYTHON_BIN=python bash scripts/build_and_evaluate.sh build
```

`build` 记录 Python、PyTorch、CUDA/HIP、NineToothed 导入路径及设备信息。首次调用算子时进行 JIT 编译和所需的自动调优。

## 在目标设备上评测

两平台各自在已安装依赖的 ntops 工作目录运行原始评测脚本。`all` 依次执行四个定向测试文件和四个 benchmark，也可将 `all` 替换为 `test` 或 `benchmark` 单独运行。

```bash
SKIP_INSTALL=1 PYTHON_BIN=python bash scripts/build_and_evaluate.sh all
```

单独执行某一题时，对照上表选择算子名。以下以获奖的 T1 为例。

```bash
op=mxfp4_w4a16_grouped_mm
PYTHONPATH=src python -m pytest -q "tests/test_${op}.py"
PYTHONPATH=src python "benchmarks/bench_${op}.py"
```

原脚本会在 `RESULT_ROOT` 下按 UTC 时间戳记录环境、pytest 日志和 benchmark CSV。报告中的两端量化 benchmark 采用软件反量化基线。比较结果时需保留 CSV 中的 `reference_provider` 和输入存储类型。报告记录的天数测试中，缺少原生 MXFP4 dtype 导致两项跳过，`uint8` 路径已覆盖。

本次收录仅从固定基线还原补丁并校验源码树，未安装平台依赖，也未运行算子测试或 benchmark。
