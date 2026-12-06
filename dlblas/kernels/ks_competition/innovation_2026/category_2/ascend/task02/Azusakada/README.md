# Task02 Indexer

## 结果（官方 auto_bench，warmup=10 / repeat=30，2026-08-30 干净机器）

- 最终提交二进制复测：v0 = 7.094110 ms，v1 = 1.883535 ms，speedup = **3.766x**
- 最新统一回归：v0 = 7.028240 ms，v1 = 1.885980 ms，speedup = **3.727x**
- 最佳独立复测：v0 = 7.111580 ms，v1 = 1.885020 ms，speedup = **3.773x**
- 当前实现连续复测约 1.884–1.897 ms；设备计时存在快慢态波动
- 精度：PASS（atol=rtol=1e-2，int64 输出 2,662,400 元素逐元素一致）
- 稳态前向：无 tensor allocation/view op，无 host 阻塞同步

## 文件

- `ModelNew.py` — 入口，预分配输出并复用 RoPE view，`forward` 调用 `torch.ops.npu.indexer_v1_out`
- `kernel/indexer.cpp` — 7 个 AscendC 内核（见 design.md）
- `kernel/indexer_torch.cpp` — torch_npu 封装 + host tiling + 多流/事件流水编排
- `build_torch.sh` — 重建 `libindexer.so`
- `reference/ref_v0.py` — 赛方参考实现
- `docs/design.md` — 设计文档

## 构建

```bash
source /usr/local/Ascend/cann-9.0.0/bin/setenv.bash
./build_torch.sh indexer
```

## 评测

```bash
python3 <DLBlas>/benchmarks/ks/auto_bench.py \
  --v0_file reference/ref_v0.py --v1_file ModelNew.py \
  --warmup 10 --repeat 30
```
