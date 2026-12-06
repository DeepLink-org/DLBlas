# Task01 SparseAttention

## 结果（官方 auto_bench，warmup=10 / repeat=30，2026-08-30 干净机器）

- 当前实现最好：v0 = 7.992630 ms，v1 = 0.479925 ms，speedup = **16.654x**
- 单全批、两流 Runtime Instance capture 四测：v1 = 0.494740 / 0.492655 / 0.492165 /
  0.487065 ms，中位 0.492410 ms
- capture 前六 kernel 流水最好 1.087080 ms；单全批三 kernel 稳态 replay 再降低约 55%
- 底层单全批 softmax AIV 约 304--305 us，QK+AV AIC 合计约 830--831 us
- 精度：PASS（atol=rtol=1e-2，state_dict 迁移后全量默认输入）

## 文件

- `ModelNew.py` — 入口，预分配输出，`forward` 调用 `torch.ops.npu.sparse_attn_v17h_out`
- `kernel/sparse_attn_v17h.cpp` — AscendC 内核（AIC: QK/AV matmul；AIV: fused count-weighted softmax + mask）
- `kernel/sparse_attn_v17h_torch.cpp` — torch_npu 封装（含 host tiling）
- `build_torch.sh` — 重建 `libsparse_attn_v17h.so`
- `reference/SparseAttention.py` — 赛方参考实现
- `tests/check_soft_latency.py` / `check_cube_latency.py` — AIV softmax 与 AIC QK+AV profiler 回归门
- `tests/check_capture_replay.py` — RI 建图/replay 与输入指针变化回退的 bit-exact 回归
- `docs/design.md` — 设计文档

## 构建

```bash
source /usr/local/Ascend/cann-9.0.0/bin/setenv.bash
./build_torch.sh sparse_attn_v17h
```

## 评测

```bash
python3 <DLBlas>/benchmarks/ks/auto_bench.py \
  --v0_file reference/SparseAttention.py --v1_file ModelNew.py \
  --warmup 10 --repeat 30
```
