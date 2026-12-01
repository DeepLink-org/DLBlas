"""Task07 mhc_post — 昆仑芯 P800（flagtree 0.5.1+xpu3.0 / triton 3.0 线）真机 v3。

演进（全部真机实测，细节见 notes/xpu_machine_findings.md task07 小节）：
- v1 逐行 program + 20 标量系数 load：0.068x（20.8ms）。
- v2 slab 化 + [16,1] 系数向量 + 跨步 2D tile：PASS 但 0.048x（29.4ms）。
- 微探针归因：P800 Triton 的向量管线每条指令实例（load/store 描述符或
  ALU 向量操作）约 0.35-1.7μs 固定成本，与 tile 大小近乎无关；本算子
  elementwise 形态每 4 个输出元素约 45 条指令实例 → 任何纯向量写法的
  计算下限 ≈8-16ms，注定输给 v0=1.42ms（XDNN）。跨步 2D tile 在向量
  管线是逐行描述符（[16,256] 仅 9.5GB/s）。
- 出路：SDNN（tl.dot）kernel 走独立引擎管线，load/dot/store 全包
  ~1μs/program 且直读 native 跨步布局（[8,16]@[16,512] 单元实测
  0.99μs 含全部 IO）。

v3 结构（SDNN 批量矩阵乘）：
- 数学重排：out[r] = Wc[r]^T(4x4) @ res[r](4xH) + p[r](4x1) @ x[r](1xH)。
  G=16 行打包成 block-diag 权重 Wc[64,64] / Wp[64,16]（f32，精度全对，
  bf16 权重会顶到 rtol 边界，fp16 dot 编译器 UNREACHABLE），
  res/x/out tile 直接按 native 布局跨步载入（SDNN DMA 不怕跨步）。
- H=1280 切 [1024, 256] 两段、两次 launch（零 mask、零越界）。
  实测 kernel 0.402ms（B 方案）优于 512x3 三 launch（0.470ms）。
- block-diag 权重的对角块位置是规则跨步 → 用缓存的 as_strided 视图 +
  copy_ 每次 forward 写入（非对角元素保持首个 forward 时的零）。
  真机排雷：index_copy_ 在 torch_xmlir 上走回退路径（~3.9ms），
  advanced-indexing 构建 0.33ms，as_strided+copy_ 最优。
- 借鉴 FlagGems kunlunxin 特化版（master ed2508b, _kunlunxin/fused/
  mhc_post.py）的"无 autotune、num_stages=1"策略；SDNN 批量 block-diag
  重排为本实现独创，代码独立完成。
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl

n0 = 2
n1 = 4096
h = 1280
mhc_mult = 4


@triton.jit
def _mhc_post_dot_kernel(
    res_ptr,    # [R, 4, H]        bf16, native layout
    x_ptr,      # [R, H]           bf16, native layout
    wc_ptr,     # [R/G, 4G, 4G]    f32, block-diag comb^T blocks
    wp_ptr,     # [R/G, 4G, G]     f32, block-diag post columns
    out_ptr,    # [R, 4, H]        bf16, native layout
    G: tl.constexpr,
    H: tl.constexpr,
    BH: tl.constexpr,
    OFF: tl.constexpr,
):
    # One program = G consecutive rows x one exact column segment.
    # (r, m) rows of res/out sit at stride H in memory; the SDNN pipeline
    # handles the strided 2D tiles efficiently (unlike the vector pipeline,
    # where strided tiles decompose into per-row descriptors).
    g = tl.program_id(0)
    hb = tl.arange(0, BH)[None, :]
    m4 = tl.arange(0, 4 * G)[:, None]
    mg = tl.arange(0, G)[:, None]

    wcq = tl.arange(0, 4 * G)[:, None] * (4 * G) + tl.arange(0, 4 * G)[None, :]
    c = tl.load(wc_ptr + g * (16 * G * G) + wcq)
    wpq = tl.arange(0, 4 * G)[:, None] * G + tl.arange(0, G)[None, :]
    p = tl.load(wp_ptr + g * (4 * G * G) + wpq)

    rt = tl.load(res_ptr + g * (G * 4 * H) + OFF + m4 * H + hb).to(tl.float32)
    xt = tl.load(x_ptr + g * (G * H) + OFF + mg * H + hb).to(tl.float32)

    o = tl.dot(c, rt, allow_tf32=False) + tl.dot(p, xt, allow_tf32=False)

    tl.store(out_ptr + g * (G * 4 * H) + OFF + m4 * H + hb, o.to(tl.bfloat16))


def _diag_block_views(wc, wp, ng, G):
    # The diagonal blocks of the block-diag weight buffers form a regular
    # strided pattern -> expose them as as_strided views so a plain strided
    # copy_ refreshes them (no index tensors, no scatter fallback).
    # wc[g, i*4+n, i*4+m] <- comb^T block: view [ng, G, n, m]
    wc_diag = wc.as_strided((ng, G, 4, 4),
                            (16 * G * G, 16 * G + 4, 4 * G, 1))
    # wp[g, i*4+n, i] <- post column: view [ng, G, n]
    wp_diag = wp.as_strided((ng, G, 4),
                            (4 * G * G, 4 * G + 1, G))
    return wc_diag, wp_diag


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self._st = None

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        st = self._st
        if st is None or st[0] != residual.shape:
            rows = x.shape[0] * x.shape[1]
            H = x.shape[2]
            assert residual.shape[2] == 4  # weights packed for mhc_mult=4
            G = 16
            assert rows % G == 0
            ng = rows // G
            dev = residual.device
            wc = torch.zeros((ng, 4 * G, 4 * G), dtype=torch.float32, device=dev)
            wp = torch.zeros((ng, 4 * G, G), dtype=torch.float32, device=dev)
            wc_diag, wp_diag = _diag_block_views(wc, wp, ng, G)
            # Exact power-of-two column segments (1024 + 256 for H=1280).
            segs = []
            off, rem = 0, H
            while rem > 0:
                b = min(1 << (rem.bit_length() - 1), 8192)
                segs.append(dict(G=G, H=H, BH=b, OFF=off, num_stages=1))
                off += b
                rem -= b
            st = (residual.shape, (ng,), wc, wp, wc_diag, wp_diag, ng, G,
                  segs, torch.empty_like(residual))
            self._st = st
        _, grid, wc, wp, wc_diag, wp_diag, ng, G, segs, out = st
        # Refresh the block-diag weights from this call's inputs (two strided
        # copies; off-diagonal zeros persist in the cached buffers).
        wc_diag.copy_(comb_res_mix.view(ng, G, 4, 4).transpose(2, 3))
        wp_diag.copy_(post_layer_mix.view(ng, G, 4))
        for kw in segs:
            _mhc_post_dot_kernel[grid](residual, x, wc, wp, out, **kw)
        return out


def generate_mhc_post_test_data(
    n0: int,
    n1: int,
    h: int,
    mhc_mult: int
):
    x = torch.randn((n0, n1, h), dtype=torch.bfloat16)
    residual = torch.randn((n0, n1, mhc_mult, h), dtype=torch.bfloat16)
    post_layer_mix = torch.randn((n0, n1, mhc_mult, 1), dtype=torch.float32)
    comb_res_mix = torch.randn((n0, n1, mhc_mult, mhc_mult), dtype=torch.float32)

    o_grad = torch.randn((n0, n1, mhc_mult, h), dtype=torch.bfloat16)
    return [x, residual, post_layer_mix, comb_res_mix, o_grad]


def get_inputs():
    x, residual, post_layer_mix, comb_res_mix, o_grad = generate_mhc_post_test_data(n0, n1, h, mhc_mult)
    return [x, residual, post_layer_mix, comb_res_mix]


def get_init_inputs():
    return []
