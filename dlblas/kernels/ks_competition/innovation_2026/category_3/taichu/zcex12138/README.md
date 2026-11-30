# cn-chip-best-chip · 太初 SDAA 算子实现

2026 KernelSwift 算子创新大赛 · 赛道三（太初赛道）。队伍为 `cn-chip-best-chip`，提交者为 `zcex12138`。

本提交面向太初 SDAA 平台与 OneGenomeRice 推理场景，在 `tecoops` 原始接口基础上对两个核心算子及 PyTorch 扩展绑定进行了性能优化：

- **`flash_attn_varlen_func`（`tecoopsFlashAttention`）**
  - **Prefill 优化**：面向 `head_size=64` 场景引入宽 KV tile（`BN=128/256`、`BM=64/128`）与按 SPE wave 交替反转的 Q-block 调度以均衡 causal 计算负载；`max_seqlen_k <= 131072` 时将 `32×64` K block 拆分为两次 `32×32` Global→SPM 异步转置并与 QK GEMM 重叠，复用 K 暂存区异步预取 V tile 与 softmax 重叠；在 online softmax 中跳过行最大值未变化时的无效重缩放。
  - **Decode 优化**：针对 `head_size=64`、`block_size=32`、GQA=2 实现 paired-head BN64 + split-KV 专用路径，使用单一连续 64 字节对齐 SPM arena，K 向量单次加载同时计算两个 query head 点积；支持直接传入连续 `cu_seqlens_q` 累计数组。
- **`reshape_and_cache`（`tecoopsReshapeAndCache`）**
  - 按 `num_tokens` 与 `SPE_NUM` 自适应切换并行粒度（大 token 按 token 跨步并行，小 token 将 `(token, K/V, head)` 展平跨 SPE 并行）。
  - `head_size=64` 且 64 字节对齐时，采用 `uintv16` 向量化 load/store 完成每 head 128 字节拷贝。
  - PyTorch 绑定层支持非连续 token 维按实际 `stride(0)` 直接寻址，避免多余拷贝。
- **PyTorch 绑定层优化（`api/torch_ext.cpp`）**
  - 按线程复用 decode split-KV workspace，减少重复显存分配。
  - 将 worker 线程绑定至对应 SDAA 设备的本地邻近 CPU 核心，并通过预分配 slab 优化小窗口张量的异步 H2D staging。

## 目录结构

本目录按 `tecoops` 比赛基线仓库的相对路径保留 11 个核心改动文件，沿用原有 BSD 3-Clause 许可：

```text
.
├── LICENSE
├── README.md
├── api/
│   └── torch_ext.cpp
└── teco/
    ├── interface/ops/
    │   ├── flash_attention.cpp
    │   ├── flash_attention_internal.h
    │   ├── reshape_and_cache.cpp
    │   └── reshape_and_cache_internal.h
    └── ual/
        ├── args/flash_attention_args.h
        ├── kernel/
        │   ├── flash_attention/
        │   │   ├── flash_attention.h
        │   │   └── flash_attention.scpp
        │   └── reshape_and_cache/
        │       └── reshape_and_cache_fp16.scpp
        └── ops/flash_attention/
            ├── find_flash_attention.cpp
            └── flash_attention.hpp
```

- 比赛基线提交（同步上游 FA 算子修改）：`08ad1fbcd0f3816ba784653ffee5a66d7e45cbbc`
- 最终优化提交：`cb2857851854740e4e3e1f1fd1e63cf37161e437`

## 在太初环境复现

在 `tecoops` 比赛基线仓库中，将 `submission_dir` 设为本目录路径，覆盖对应源码后即可在赛事提供的 SDAA、PyTorch 和 `torch_sdaa` 环境中编译并验证：

```bash
cp -R "$submission_dir/api" "$submission_dir/teco" .

source /opt/tecoai/setvars.sh
source env.sh
WITH_TORCH=ON WITH_INFERENCE_PLUGIN=OFF python3 setup.py bdist_wheel
python3 -m pip install --no-deps --force-reinstall dist/tecoops-*.whl

python3 -m pytest -q python_api_test/test_flash_attention.py \
  python_api_test/test_reshape_and_cache.py
```
