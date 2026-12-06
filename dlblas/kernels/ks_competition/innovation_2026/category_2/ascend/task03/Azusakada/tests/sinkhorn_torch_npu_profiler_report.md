# Sinkhorn 性能评估结果

固定 profiler schedule：wait=0、warmup=5、active=5、repeat=1；指标为
`op_statistic.csv` 中全部 NPU op 的 `Total Time(us)` 之和除以 5。参考路径为
赛方 PyTorch 小算子拼接（SoftmaxV2 + Add + ReduceSum + RealDiv）。

## 性能对比

| Case | Shape | DType | 自定义算子(us) | 标杆(us) | 加速比 |
|------|-------|-------|----------------|----------|--------|
| 0 | [1,1024,4,4] | float32 | 47.036 | 543.472 | 11.555x |

## 全量汇总

| 指标 | 值 |
|------|----|
| 用例数 | 1（比赛固定用例） |
| 平均加速比 | 11.555x |
| 自定义算子更优 | 1 |
| 标杆更优 | 0 |

### 按数据类型汇总

| DType | 用例数 | 平均加速比 | 自定义算子更优 | 标杆更优 |
|-------|--------|------------|----------------|----------|
| float32 | 1 | 11.555x | 1 | 0 |

## 简短分析

- 自定义实现把完整十轮归一化融合为单个 device kernel，NPU op 时间约为参考的 1/11.6。
- 参考路径的 ReduceSum 与 RealDiv 合计占 profiler NPU 时间约 88%，多次小算子 launch 是主要损耗。
- 自定义 kernel 约 47us，而官方端到端约 141us，剩余约 94us 主要来自 host dispatch、tensor 分配与同步。
