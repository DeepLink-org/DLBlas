# 性能测试结果

## 测试口径

- 输入形状：Q、K、V 均为 [83, 8, 64]，数据类型为 FP16。
- 计算类型：causal scaled dot-product attention，输出形状为 [83, 512]。
- 校验方式：优化实现先与 PyTorch 基线进行输出对比，通过后再计时。
- 统计方式：auto_bench.py 完成预热后逐次同步设备，报告耗时中位数；加速比为 v0 / v1。

## 已记录结果

| 平台 | 实现文件 | 基线耗时（ms） | 优化耗时（ms） | 加速比 | 备注 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 英伟达 H200 | optimized/nvidia_H200.py | 0.051567 | 0.053067 | 0.972x | 3 次记录中位数 |
| 海光 BW1000 | optimized/haiguang_BW1000.py | — | — | — | 代码变更后待重新测试 |
| 沐曦 C500 | optimized/muxi_C500.py | — | — | — | 代码变更后待重新测试 |
| 昇腾 910B3 | optimized/shengteng_910b.py | — | — | — | 代码变更后待重新测试 |
| 天数 BI150 | optimized/tianshu_BI150.py | 0.140709 | 0.204440 | 0.688x | 3 次记录中位数 |
| 燧原 S60 | optimized/suiyuan_S60.py | 0.210302 | 0.208564 | 1.008x | 1 次完整记录 |
| 寒武纪 M9D | optimized/hanwuji_M9D.py | — | — | 2.28x | KernelSwift 生成 |
| 真武 810E | optimized/zhenwu_810E.py | — | — | 1.07x | KernelSwift 生成 |
| 摩尔线程 PH100 | optimized/moore_PH100.py | — | — | 0.92x | 1 次记录 |
| 昆仑芯 P800 | — | — | — | — | 无法获取算力卡 |
