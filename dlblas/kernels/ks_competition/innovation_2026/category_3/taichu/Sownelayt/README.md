# 太初赛道 · OneGenomeRice · 小菜园

赛道三太初赛道的 SDAA 算子实现。源码取自小菜园队 `teco-ops` 参赛仓库提交 `e31c8dd062122957c5da9dc2ef6a0264ab780bc5`。

- `flash_attn_varlen_func` 支持分页 KV cache 上的变长注意力。Prefill 使用宽分块，decode 根据输入选择 SIMD 和混合归约路径。内核和派发代码位于 `teco/ual/kernel/flash_attention/` 与 `teco/ual/ops/flash_attention/`。
- `reshape_and_cache_flash` 将 FP16 的 K/V 写入分页 KV cache，针对连续槽位和单 token 写入优化。实现位于 `teco/ual/kernel/reshape_and_cache/reshape_and_cache_fp16.scpp`。
- `teco-ops-integration.patch` 包含 PyTorch 绑定的改动，包括算子调用的 NUMA 亲和性和 FlashAttention 的描述符处理。

## 在赛事模板中集成

从小菜园队的 `teco-ops` 赛事模板提交 `3425796249ecc5440eb6bac0e88dea2934df4757` 开始。在配置好 SDAA SDK 和 `torch_sdaa` 的环境中，从模板仓库根目录执行：

```bash
submission=/path/to/DLBlas/dlblas/kernels/ks_competition/innovation_2026/category_3/taichu/Sownelayt
git apply --check "$submission/teco-ops-integration.patch"
git apply "$submission/teco-ops-integration.patch"
cp -R "$submission/teco/." teco/
WITH_TORCH=ON WITH_INFERENCE_PLUGIN=OFF python setup.py build_ext --inplace
```

可用赛事模板中的 `python_api_test/test_flash_attention.py` 和 `python_api_test/test_reshape_and_cache.py` 运行算子测试。
