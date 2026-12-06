# Sinkhorn 精度报告

- 日期：2026-08-29
- 命令：`./tests/check_precision.sh`
- 口径：seed=42，atol=rtol=1e-2，完整固定 shape

| DType | Shape | max abs error | mean abs error | NaN(ref/new) | fail elements |
|-------|-------|---------------|----------------|--------------|---------------|
| float32 | [1,1024,4,4] | 3.039837e-6 | 2.798566e-7 | 0 / 0 | 0 / 16,384 |

结论：PASS。
