"""Task07 mhc_post — 燧原 S60（GCU300 / triton_gcu 3.6）专版。

病根（真机探针，2026-08-24）：GCU 向量管线的 elementwise 混合写法（impl30
结构）46.9ms，输给 v0 eager 4.3ms —— 与 P800 同款 DSA 慢病。

翻盘结构（P800 方法论平移 + GCU 特化，全部真机实测）：
- 数学重排：out[r] = comb^T[r](4x4) @ res[r](4xH) + p[r](4x1) @ x[r](1xH)，
  G=16 行拼 block-diag 权重让 tops(dot) 管线吃掉计算，f32 dot 逐位精确
  （maxdiff=0）。
- GCU 特化（与 P800 关键差异）：
  * block-diag 权重在 kernel 内用纯 affine 载入 + 寄存器
    reshape/broadcast/where 构建——零 host 打包、零权重缓冲、零额外 launch。
    （P800 的 as_strided+copy_ 打包在 GCU 是 9.7ms 灾难路径；Triton pack
    kernel 590μs、eager diag_embed 9.8ms、[4G,4G] gather load 19ms、
    dot3d 216ms 均实测证死。）
  * H=1280 的 1024+256 两段融进单 kernel 单 launch（权重构建摊销）。
  * num_warps=1 铁律（max_threads_per_block=12；nw=4 慢 2 倍）。
  * G=64 撞 local memory 1.5MB 上限；G=8 触发 tops 小 tile 灾难路径
    （229ms）；G=16/32 等效，取 16（FLOP 减半）。
  * bf16 dot 编译结果数值损坏（maxdiff=0.125）且慢，禁用。
- 无 graph、无侧流、无裸 launch（S60 铁律，见 notes/s60_findings.md）。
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
def _mhc_post_kernel(res_ptr, x_ptr, post_ptr, comb_ptr, out_ptr,
                     G: tl.constexpr, H: tl.constexpr,
                     BH0: tl.constexpr, BH1: tl.constexpr):
    # One program = G consecutive rows x full H (two exact pow2 segments).
    # Block-diag weights are built in registers from plain affine loads:
    # c[i*4+n, j*4+m] = comb[g*G+i, m, n] if i==j else 0
    # p[i*4+n, j]     = post[g*G+i, n]    if i==j else 0
    g = tl.program_id(0)
    a = tl.arange(0, 4 * G)[:, None]
    b = tl.arange(0, 4 * G)[None, :]
    i3 = tl.arange(0, G)[:, None, None]
    n3 = tl.arange(0, 4)[None, :, None]
    m3 = tl.arange(0, 4)[None, None, :]
    ct3 = tl.load(comb_ptr + g * (16 * G) + i3 * 16 + m3 * 4 + n3)  # [G,n,m]
    cm2 = tl.reshape(ct3, (4 * G, 4))
    cfull = tl.reshape(
        tl.broadcast_to(cm2[:, None, :], (4 * G, G, 4)), (4 * G, 4 * G))
    c = tl.where((a // 4) == (b // 4), cfull, 0.0)
    pv = tl.load(post_ptr + g * (4 * G) + a)  # [4G,1]
    jcol = tl.arange(0, G)[None, :]
    p = tl.where((a // 4) == jcol, pv, 0.0)   # [4G,G]
    mg = tl.arange(0, G)[:, None]

    hb = tl.arange(0, BH0)[None, :]
    rt = tl.load(res_ptr + g * (G * 4 * H) + a * H + hb).to(tl.float32)
    xt = tl.load(x_ptr + g * (G * H) + mg * H + hb).to(tl.float32)
    o = tl.dot(c, rt) + tl.dot(p, xt)
    tl.store(out_ptr + g * (G * 4 * H) + a * H + hb, o.to(tl.bfloat16))

    hb1 = tl.arange(0, BH1)[None, :] + BH0
    rt1 = tl.load(res_ptr + g * (G * 4 * H) + a * H + hb1).to(tl.float32)
    xt1 = tl.load(x_ptr + g * (G * H) + mg * H + hb1).to(tl.float32)
    o1 = tl.dot(c, rt1) + tl.dot(p, xt1)
    tl.store(out_ptr + g * (G * 4 * H) + a * H + hb1, o1.to(tl.bfloat16))


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self._st = None
        self._raw = None

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        raw = self._raw
        if raw is not None and raw[0] == residual.shape:
            # Steady state: replay the exact steady-state launch path of
            # JITFunction.run on the cached CompiledKernel (same kernel,
            # live input tensors; skips only Python arg binding, 23->6us).
            (_, ck, stream, g0, tail, out) = raw
            ck.run(g0, 1, 1, stream, ck.function, ck.packed_metadata,
                   None, None, None,
                   residual, x, post_layer_mix, comb_res_mix, out, *tail)
            return out
        st = self._st
        if st is None or st[0] != residual.shape:
            rows = x.shape[0] * x.shape[1]
            H = x.shape[2]
            G = 16
            assert residual.shape[2] == 4 and rows % G == 0
            bh0 = 1 << (H.bit_length() - 1)
            bh1 = H - bh0
            assert bh1 > 0 and (bh1 & (bh1 - 1)) == 0
            st = (residual.shape, (rows // G,),
                  dict(G=G, H=H, BH0=bh0, BH1=bh1, num_warps=1),
                  torch.empty_like(residual))
            self._st = st
        _, grid, kw, out = st
        _mhc_post_kernel[grid](residual, x, post_layer_mix, comb_res_mix,
                               out, **kw)
        self._try_freeze(residual, kw, grid)
        return out

    def _try_freeze(self, residual, kw, grid):
        # Vendor stacks where the internals differ just keep the standard
        # kernel[grid](...) dispatch (identical Triton kernel either way).
        try:
            from triton.runtime import driver
            dev = driver.active.get_current_device()
            stream = driver.active.get_current_stream(dev)
            kc = _mhc_post_kernel.device_caches[dev][0]
            if len(kc) != 1:
                return
            ck = next(iter(kc.values()))
            _ = ck.function, ck.packed_metadata
            tail = (kw['G'], kw['H'], kw['BH0'], kw['BH1'])
            self._raw = (residual.shape, ck, stream, grid[0], tail,
                         torch.empty_like(residual))
        except Exception:
            self._raw = None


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
