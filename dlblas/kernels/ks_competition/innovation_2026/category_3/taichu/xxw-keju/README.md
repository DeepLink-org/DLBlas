# OneGenomeRice 太初 SDAA 算子优化

队伍 AIshuodedui，提交者 xxw-keju。本目录包含比赛最终版相对 teco-ops 比赛基线改动的 8 个源文件，路径与比赛仓库一致。发布版整理了源码注释。源码沿用原仓库的 BSD 3-Clause 许可证。

## 实现

- Flash Attention 在解码阶段将 KV 序列分给多个 SPE，并调整 K 的存储布局。矩阵乘句柄在 KV 块循环外复用。
- reshape_and_cache 包含与解码注意力配合的 KV 缓存写入路径。PyTorch 扩展负责算子提交和缓存资源的异步回收。
- PyTorch 扩展根据 SDAA 设备所在的 NUMA 节点及进程允许使用的物理核，为每张卡的算子提交线程和回收线程选核。进程首次使用时计算并缓存方案。

## 在比赛环境复现

需要赛事提供的 SDAA SDK、PyTorch、torch_sdaa 和 teco-ops 比赛仓库。在本 README 所在目录记录源码路径，再在比赛仓库的基线提交上建立独立工作树。

```bash
submission_dir="$PWD"
cd /path/to/teco-ops-AIshuodedui
git worktree add --detach ../taichu-repro fe0688833ca34c36525922a029b7abff7498cc46
cd ../taichu-repro
cp -R "$submission_dir/api" "$submission_dir/teco" .
WITH_TORCH=ON WITH_INFERENCE_PLUGIN=OFF python setup.py build_ext --inplace
```

最终比赛版本于 2026 年 8 月 31 日合入 main，合并提交为 `e1a4b4d87a7e9a068b68745677de626343c03dd3`。[比赛 PR #7](https://github.com/tecorigin-waic/teco-ops-AIshuodedui/pull/7)
