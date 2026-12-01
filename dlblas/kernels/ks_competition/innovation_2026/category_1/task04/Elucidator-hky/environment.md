# 环境配置说明 · Task04 SPLADESparsePooler

## 依赖

只需要 `torch` + `triton`，**各厂商镜像自带的版本即可，无需安装任何额外包**。
提交代码只 import `torch` / `triton` / 标准库 `time`（竞速计时用），
**不含 `sys` / `os` / `ctypes`**。

推荐 Python 3.10（按赛题要求），实测 3.10 / 3.11 / 3.12 均可。

## 实测环境（模力方舟 ai.gitee.com 租用真机）

| 芯片 | 驱动/运行时 | torch | triton | 额外步骤 |
|------|-----------|-------|--------|---------|
| 沐曦 曦云 C500 | MXMACA | 2.6.0+metax3.2.1.3 | 3.0.0 | `source /root/ks/env.sh` |
| 海光 BW1000 | DTK | 2.9.0 | 3.5.1 | `source /opt/dtk/env.sh`（rocm_smi 告警可忽略） |
| 华为昇腾 910B | CANN + torch_npu | 2.8.0 | triton-ascend 3.2.0 | `source /root/ks/env.sh` |
| 天数智芯 BI-V150 | Corex | 2.7.1 | 3.1.0 | `export LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/corex-4.4.0/lib64:$LD_LIBRARY_PATH` |
| 燧原 S60 | TopsRider + torch_gcu | 2.10.0 | 3.6.0 | 开箱即用 |

## 运行

```bash
# 在仓库根目录执行官方评测（加速比，参考实现位于上层 ../SPLADESparsePooler.py）
python benchmarks/ks/auto_bench.py \
    --v0_file dlblas/kernels/ks_competition/innovation_2026/category_1/task04/SPLADESparsePooler.py \
    --v1_file dlblas/kernels/ks_competition/innovation_2026/category_1/task04/Elucidator-hky/splade_sparse_pooler_triton.py

# 或在本目录下相对调用
python ../../../../../../../benchmarks/ks/auto_bench.py \
    --v0_file ../SPLADESparsePooler.py \
    --v1_file splade_sparse_pooler_triton.py
```

## 几点后端相关的说明

1. **昇腾不接受 `num_warps` / `num_stages`**（会打印
   `Please DO NOT tune args ['num_warps','num_stages']`），代码里按
   `device.type == "npu"` 自动不传这两个参数。这是启动参数层面的适配，
   不是算法分支。
2. **摩尔线程**跑官方 `benchmarks/ks/auto_bench.py` 需要在脚本开头补一行 `import torch_musa`，
   否则 `torch.musa` 不注册、脚本检测不到加速器。这是评测脚本与 MUSA 后端的
   适配问题，与提交代码无关（提交代码本身不需要这一行）。
3. **首次调用会跑候选竞速**（含 Triton 编译），耗时昇腾约 4 s、沐曦/海光 10~20 s、
   燧原约 47 s。官方 `auto_bench` 的 warmup=200 足以摊销，计时阶段走的是
   固定的热路径闭包。
4. 壁仞平台镜像的 torch 是 CPU 版、Triton 报 `0 active drivers`，
   跑不了任何 Triton 算子，未纳入实测。
