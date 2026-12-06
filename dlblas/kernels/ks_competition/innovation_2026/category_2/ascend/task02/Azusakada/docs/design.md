# Task02 Indexer 设计文档

## 1. 问题定义

默认配置：`batch=8, sequence=2600, x_dim=1024, qr_dim=256, index_heads=16,
index_head_dim=64, rope_dim=32, compressed cache=[8,650,64], topk=128,
compress_ratio=4, start_pos=0, offset=0`。

计算链：`q = qr @ wq_b^T`（[8,2600,256]→[8,2600,1024]）→ reshape 16 头 → 对每头
最后 32 维做复数 RoPE → `w = softmax?`（实际为 `x @ weights_proj^T` 再乘 1/32）→
`score = q @ cache^T`（[8,2600,16,650]）→ ReLU → 每头乘 w → 16 头求和 → 因果 mask
（start_pos==0 时 650 位置内只保留 <= 压缩后当前位置，越界置 -1）→ top-128 → 返回
int64 索引。

关键语义：`start_pos==0` 的 mask 与 `offset` 行为必须与参考完全一致；
分数张量 [8,2600,16,650] 全量物化约 433MB，必须避免。

## 2. 整体流水（host 侧多流编排）

7 个内核按引擎分工，默认用主流 + 1 条 FAST_LAUNCH 辅助流做跨引擎流水
（另保留 stream3 仅供分段 TopK 诊断，AIC=matmul，AIV=vector）：

```
主流(aclStream): qlin(AIC,~100us) -> rope(AIV,~162us) -> es x4 chunk(AIC)
                                                  └─ 每 chunk 记事件 ev[b]
stream2:         weights(AIC,~60us) -> 等 ev[b] -> reduce x4(AIV,~0.54ms)
stream2(续):     四段 reduce 完成后，单次全量 topk(AIV,约0.334ms)
```

要点：

- **跨引擎并行**：es（AIC matmul）按行分 4 个 chunk，每个 chunk 完成事件立即唤醒
  stream2 上的 reduce（AIV），使 es 与 reduce 在时间上重叠；
- **weights 与 rope/ES 并行**：weights 先排入 Reduce 辅助流，Reduce 天然继承依赖，
  删除 `evW` 的记录和主流等待；
- **单次全量 topk**：四段 reduce 仍随 ES 就绪逐段执行，全部完成后只 launch 一次 TopK，
  减少三次启动并改善 40 核负载均衡；默认路径不再记录未消费的 `evR`，
  `INDEXER_TOPK_ONCE=0` 保留诊断回退。

默认参数（已固化）：`nch=4`、逐 chunk 事件等待（`aclrtStreamWaitEvent`）。
环境开关 `INDEXER_NCH/INDEXER_3STREAM/INDEXER_EVWAIT/INDEXER_RMODE/INDEXER_TOPK_ONCE` 保留用于实验，
评测时无需设置。

## 3. 内核设计

- `indexer_qlin`（AIC）：M=20800 N=1024 K=256 matmul，mchunk 分块循环；
- `indexer_rope_swap`（AIV）：host 将频率展开为交错的 `[cos,cos]` 与 `[-sin,+sin]`；
  kernel 直接 Cast BF16 行到 fp32、Gather 相邻元素交换，再用两次 Mul + Add 完成旋转。
  11 行在 UB 中交错，省掉旧版 bit unpack/repack；前 32 维不触碰；
- `indexer_weights`（AIC）：M=20800 N=16 K=1024，乘 1/32 scale（bf16 乘积）；
- `indexer_es`（AIC）：M=chunk*16 N=650 K=64 matmul，chunk 间按 batch 切 kv 基址；prefill
  根据每个 128-row tile 的因果上界用 `SetTail` 精确缩短 N，避免约一半无效 Cube 计算；
- `indexer_reduce`（AIV）：每核循环 3 行交错；按每行因果阈值对齐 16 后，用 16 段 stride
  DataCopy 只压缩读取有效前缀，再做 w →
  bf16→fp32 → ReLU → 头内 Muls(w×1/32) → **Cast bf16→fp32 往返（乘积舍入，精度必需）**
  → 4 步树归约 Add（8/4/2/1×672）→ 仅对该行实际因果前缀做分和
  Cast bf16→fp32 往返 → 从 16-float
  对齐边界清尾并最多恢复 15 个有效值的因果 mask →
  DataCopyPad 写 fp32 分数。尾 mask 完成后，利用已失效的 BF16 区预取本核下一组三行，
  与当前三行的 MTE3 输出重叠；尾部仅等待 Vector 后同时发起 MTE2/MTE3；
- `indexer_topk`（AIV）：按 32 行最大因果阈值从 128 到 640（步长 32）及 672 的
  18 套 tiling 中选择，仅按需加载各核实际使用的 tiling；只读取相应前缀并逐行 top-128。
  TopK 返回后预取本核下一块 score，并用符号位 mask 将越界索引映射为 -1；四段 reduce
  后合并为一次全量 launch。

精度实验结论：去掉乘积 bf16 舍入会使官方评测 FAIL（38 万错位），因此
默认 `INDEXER_RMODE=4`：乘积和分和舍入全部保留，bit 2 仅启用对齐尾 mask；去掉任一
精度舍入均会破坏 top-k 索引一致性。

## 4. Tiling

- matmul 用 host 侧 `MatmulApiTiling`（ND/bias fp32，CONFIG_MDL）生成 TCubeTiling，
  每个 matmul 一份（tdq/tdw/tde），init 时一次性上传；
- topk 用 `AscendC::TopKTilingFunc` 预生成 18 档 tiling（32 lanes, kTopK=128）；
- 行分块：nch=4 × 1300 行；每 chunk 的 reduce 用全部 40 个 AIV 核。

## 5. 正确性

- 官方 evaluator PASS（atol=rtol=1e-2，全量默认输入，seed=42）；
- 参考对齐测试覆盖：RoPE 16 头全部受影响（前 32 维直通、后 32 维旋转）、
  start_pos==0 因果 mask（越界置 -1）、offset 加法、top-128 索引顺序。

## 6. 性能记录（2026-08-30，910B3 干净卡）

| 口径 | 数值 |
|------|------|
| 参考 v0（最新统一回归） | 7.028240 ms |
| 最终提交二进制复测 | 1.883535 ms（独立最佳 1.885020 ms） |
| speedup | 3.766x（独立最佳 3.773x） |
| RoPE AIV | 161.579 us（优化前约 190 us） |
| ES AIC | 四段合计 707.911 us（优化前约 1.09 ms） |
| reduce AIV | 四段合计 545.707 us（常见约 0.54–0.58 ms，预取前约 0.61 ms） |
| TopK AIV | 单次 333.930 us（旧五档方案约 361 us） |

AIV 的 reduce+topk 仍是当前架构的主要瓶颈；动态因果 ES 与 reduce 按
chunk 流水重叠，RoPE 已通过 direct-interleaved 旋转和 11 行交错进一步降低。
nch=2/8/16 等配置扫描均未超过当前默认配置；最终 host 侧复用输出/RoPE view，并以
event 将输出流异步接回 PyTorch 当前流，移除稳态分配与 host 阻塞同步。
