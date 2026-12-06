# Task01 SparseAttention 设计文档

## 1. 问题定义

输入（固定配置）：`q [8,2600,64,128] bf16`，`kv [8,32,128] bf16`，
`topk_idxs [8,2600,16] int32`（`-1` 为无效填充），`attn_sink [64] fp32`（可学习参数），
`scale = 128^-0.5`。

输出与 q 同形：对每个 batch/query/head，按 topk_idxs 收集 KV 行 → 计算 QK 分数 →
sink-aware stable softmax（sink 只进分母）→ 按权重累加 V。

语义要点：

- 无效索引 `-1` 在分数和 value 两条路径上都必须被掩掉；
- `attn_sink` 是 fp32 的可学习参数，只参与 softmax 分母；
- 输出为 bf16。

## 2. 算法与融合策略

朴素实现每个 query 都要从 GM 重新收集 top-k KV 行，KV 全局访存为
`8×2600×64×16×128×2B ≈ 545MB`，是主要瓶颈。v17h 内核做如下融合：

1. **AIC matmul（Cube）**：把 top-k 收集后的 KV 视为 [B*Q*H, 16, 128] 的 B 矩阵，
   用 `MatmulImpl` 一次性完成 QK 点积（输出 fp16 分数，GM），再以分数为权重完成 AV
   加权累加（输出 bf16）。两次 matmul 均为 `GetMatmulApiTiling` 生成的 MDL 配置，
   按 M 分块（mchunk/msub）分发到 20 个 AIC 核。
2. **AIV fused softmax（Vector）**：一个内核里按 query 循环，读取该 query 的
   16 个分数，做 count-weighted stable softmax：分母 = sink + Σ_valid exp(score - max)，
   分子只统计有效索引；`-1` 行通过 batched mask 链（Duplicate/Mul）归零。
3. **输出**：AV matmul 结果（bf16）直接写回，与参考逐元素对齐。

关键优化：

- 分数默认以 fp16 存储，soft 内用 dav-c220 支持的 `CAST_NONE` 转回 fp32 计算；此前失败
  的根因是误用仅适合舍入方向的 `CAST_RINT`。`SPA_F16SC=0` 保留为 fp32 诊断回退。
- 默认 capture 图使用 1 个全 batch chunk；QK 的 Cube 外层 `mchunk=16640`、每块 65 个
  256-row 子块，使每 batch 恰为 10 个外层块；AV 再合并为 130 个子块，减少外层调度
  与 `PIPE_ALL` 次数，同时保持 batch/KV 基址边界正确。单全批图还把 soft AIV 从两次
  launch 合计约 340us 降至一次 304us。
- top-k 重复计数掩码按输入 tensor 指针与 version 缓存，稳态 softmax 不再重复构建直方图；
  attn_sink 的 Exp 同样按参数指针与 version 缓存，稳态两段 soft 不再重复启动 64 元素 Exp；
  softmax 的 denominator 计算保持单趟。
- softmax 的两个 64KB fp32 工作区采用 ping-pong：当前 score 在 Exp 后释放的工作区立即
  作为下一块 32KB fp16 score 的 MTE2 staging，通过显式 `V_MTE2/MTE2_V` 事件把搬入
  隐藏在当前块归约、归一化和写回之后，避免 UB 生命周期冲突。
- bf16 权重的 MTE3 写回不再逐块全流水停顿；通过 `MTE3_V` 事件延迟到下一块首次复用
  重叠 UB 区时才等待，并在循环外消费最后一次事件，保证无 drain 死锁。
- softmax 与 AV 共用一条 `ACL_STREAM_FAST_LAUNCH` 辅助 stream：QK 在主流，soft→AV
  利用同流顺序，最后用一个 event join 回主流；相比三流路径删除一次跨流 event。依赖事件
  仍使用普通可复用 event，避免 device-only event 在多轮 warmup 中出现 NaN。
- top-k mask 刷新后，第二个稳态 forward 通过 THREAD_LOCAL `aclmdlRICaptureBegin/End`
  把三个 kernel、两条 stream、内部 event 依赖和最终 join 捕获成 Runtime Instance；后续
  输入/输出指针、stream 与 tensor version 一致时在函数入口直接调用一次
  `aclmdlRIExecuteAsync`。指针变化或原地修改自动回退普通路径，`SPA_CAPTURE=0` 可关闭 capture
  做逐 kernel profiling，`SPA_CAPMODE=0/2` 可回退 GLOBAL/RELAXED 模式。
- 输出张量由 `ModelNew` 预分配并通过 alias-aware out 接口复用，稳态无 `aten::empty_like`。

## 3. Tiling 与核分配

- AIC: 20 核，按 M 维（8×2600×64 = 1,331,200 行 × 16 KV 行）分块；
- AIV: 40 核，按 query 分块，每核循环处理多组 16 分数；
- 两级 tiling：host 侧用 `GetMatmulApiTiling` 生成 matmul tiling，P 参数结构体
  （b/mh/kvN/h/d/ncore/mchunk/msub/scale/...）传给内核做循环控制。

## 4. 正确性

- 与参考实现逐元素对比（全量默认输入，seed=42）：max error < 1e-2，无 NaN；
- 官方 evaluator 通过 atol=1e-2/rtol=1e-2；
- `-1` 掩码、sink 分母、bf16 输出三项均有针对性测试用例（与 CPU 参考逐位核对）。

## 5. 性能记录（2026-08-30，910B3 干净卡）

| 口径 | 数值 |
|------|------|
| 参考 v0（当前最好轮） | 7.992630 ms |
| v1（当前最好轮） | 0.479925 ms（capture 四测中位 0.492410 ms） |
| speedup | 16.654x |
| 精度 | PASS |

QK matmul、缓存掩码/缓存 sinkExp 的 softmax 与 AV matmul 通过跨流事件连接；score MTE2 与
weight MTE3 双向流水后，单全批 soft AIV 约 304us，QK+AV AIC 合计约 830us；Runtime
Instance replay 再消除稳态逐 kernel/event Host 下发，端到端由 1.087080ms 降到 0.479925ms。
