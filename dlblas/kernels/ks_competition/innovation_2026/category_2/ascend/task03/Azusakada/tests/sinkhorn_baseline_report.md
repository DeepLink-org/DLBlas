# Sinkhorn 优化前基线

- 日期：2026-08-29
- 设备：Ascend 910B3（dav-c220），NPU 5，测试前无残留进程
- 官方 evaluator：warmup=10，repeat=30，seed=42
- 固定输入：`[1,1024,4,4]`，fp32，repeat=10，eps=1e-6

| 路径 | 端到端延迟 | 说明 |
|------|------------|------|
| PyTorch 参考 | 1.531000 ms | 官方 evaluator median |
| 自定义算子（接手基线） | 0.154680 ms | 官方 evaluator median |

基线精度：max abs error 3.039837e-6，mean abs error 2.798566e-7，NaN 0，
fail elements 0 / 16,384（atol=rtol=1e-2）。
