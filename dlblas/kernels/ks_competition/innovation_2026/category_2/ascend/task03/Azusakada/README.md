# Task03 Sinkhorn

## 结果（官方 auto_bench，warmup=10 / repeat=30，2026-08-30 干净机器）

- 当前最佳统一回归 v0 = 1.818160 ms，v1 = 0.125195 ms，speedup = **14.523x**；
  另一次统一回归为 12.977x，短算子 host/sync 波动明显
- 精度：PASS（atol=rtol=1e-2，无 NaN，0 / 16,384 个失败元素）
- kernel：重复采样均值 36.49–36.58 us（torch_npu profiler，warmup=5 / active=5）

## 文件

- `ModelNew.py` — 入口，预分配输出，`forward` 调用 `torch.ops.npu.sinkhorn_v3_out`
- `kernel/sinkhorn_v3.cpp` — AscendC 内核（块内 fp32 全流程，16 AIV 核）
- `kernel/sinkhorn_torch.cpp` — torch_npu 封装
- `build_torch.sh` — 重建 `libsinkhorn.so`
- `reference/sinkhorn.py` — 赛方参考实现
- `docs/design.md` — 设计文档
- `tests/sinkhorn_optim_summary.md` — 三轮优化与回退记录

## 构建

```bash
source /usr/local/Ascend/cann-9.0.0/bin/setenv.bash
./build_torch.sh sinkhorn_v3
```

## 评测

```bash
python3 <DLBlas>/benchmarks/ks/auto_bench.py \
  --v0_file reference/sinkhorn.py --v1_file ModelNew.py \
  --warmup 10 --repeat 30
```
