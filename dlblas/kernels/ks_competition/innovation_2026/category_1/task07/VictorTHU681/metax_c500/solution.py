"""Task07 mhc_post — MetaX C500 专用实现。

mcPyTorch 默认把 CPU 搬入的四维张量保存为 channels-last stride（sequence 维
连续）。kernel 以 sequence 为最内连续轴直接计算（2D 四累加器形式，coeff 每
CTA 只载一次），热路径通过 CUDA Graph replay 执行单个融合 kernel。

C500 实测结论（2026-08-27 配置扫描，详见 notes/mx_task07.md）：
- 实际可达 copy 带宽 ~1.0TB/s（非标称 1.8），kernel ~200µs 已达 93%；
- 累加器超过 ~512B/线程即寄存器溢出，时间爆炸 5-20x —— 配置表内
  BLOCK_B*BLOCK_H2/(64*num_warps) 必须 ≤ 32；
- 3D 广播形式比 2D 四累加器慢 ~50µs；x 预转置无净收益；低 warp 数占优。
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl

n0 = 2
n1 = 4096
h = 1280
mhc_mult = 4


@triton.autotune(
    configs=[
        # 全部经过子进程数值对拍（allclose 1e-2）与 graph replay 计时验证。
        triton.Config({'BLOCK_B': 256, 'BLOCK_H2': 16}, num_warps=2),
        triton.Config({'BLOCK_B': 512, 'BLOCK_H2': 8}, num_warps=2),
        triton.Config({'BLOCK_B': 512, 'BLOCK_H2': 16}, num_warps=4),
    ],
    key=['N1', 'H'],
)
@triton.jit
def _mhc_post_nhwc_kernel(
    x_ptr, res_ptr, post_ptr, comb_ptr, out_ptr,
    N1: tl.constexpr,
    H: tl.constexpr,
    M: tl.constexpr,
    SX0: tl.constexpr, SX1: tl.constexpr, SX2: tl.constexpr,
    SR0: tl.constexpr, SR1: tl.constexpr,
    SR2: tl.constexpr, SR3: tl.constexpr,
    SP0: tl.constexpr, SP1: tl.constexpr, SP2: tl.constexpr,
    SC0: tl.constexpr, SC1: tl.constexpr,
    SC2: tl.constexpr, SC3: tl.constexpr,
    SO0: tl.constexpr, SO1: tl.constexpr,
    SO2: tl.constexpr, SO3: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_H2: tl.constexpr,
):
    pid_s = tl.program_id(0)
    batch = tl.program_id(1)
    pid_h = tl.program_id(2)
    offs_s = pid_s * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_h = pid_h * BLOCK_H2 + tl.arange(0, BLOCK_H2)

    # 评测形状 (4096, 1280) 对所有配置整除，走无 mask 路径；
    # 非整除形状保留 mask 兜底（同一 kernel，编译期分支）。
    if (N1 % BLOCK_B == 0) and (H % BLOCK_H2 == 0):
        sm = None
        hm = None
        mask2 = None
        xm = None
        oth = None
    else:
        sm = offs_s < N1
        hm = offs_h < H
        mask2 = hm[:, None] & sm[None, :]
        xm = sm[:, None] & hm[None, :]
        oth = 0.0

    x_t = tl.load(
        x_ptr + batch * SX0 + offs_s[:, None] * SX1 + offs_h[None, :] * SX2,
        mask=xm, other=oth,
    ).to(tl.float32)
    x = tl.trans(x_t)

    pb = post_ptr + batch * SP0 + offs_s * SP1
    post0 = tl.load(pb, mask=sm, other=oth)
    post1 = tl.load(pb + SP2, mask=sm, other=oth)
    post2 = tl.load(pb + 2 * SP2, mask=sm, other=oth)
    post3 = tl.load(pb + 3 * SP2, mask=sm, other=oth)
    acc0 = x * post0[None, :]
    acc1 = x * post1[None, :]
    acc2 = x * post2[None, :]
    acc3 = x * post3[None, :]

    cb = comb_ptr + batch * SC0 + offs_s * SC1
    rb = res_ptr + batch * SR0 + offs_s[None, :] * SR1 + offs_h[:, None] * SR3
    for mm in tl.static_range(M):
        c0 = tl.load(cb + mm * SC2, mask=sm, other=oth)
        c1 = tl.load(cb + mm * SC2 + SC3, mask=sm, other=oth)
        c2 = tl.load(cb + mm * SC2 + 2 * SC3, mask=sm, other=oth)
        c3 = tl.load(cb + mm * SC2 + 3 * SC3, mask=sm, other=oth)
        r = tl.load(rb + mm * SR2, mask=mask2, other=oth).to(tl.float32)
        acc0 += r * c0[None, :]
        acc1 += r * c1[None, :]
        acc2 += r * c2[None, :]
        acc3 += r * c3[None, :]

    ob = out_ptr + batch * SO0 + offs_s[None, :] * SO1 + offs_h[:, None] * SO3
    tl.store(ob, acc0.to(tl.bfloat16), mask=mask2)
    tl.store(ob + SO2, acc1.to(tl.bfloat16), mask=mask2)
    tl.store(ob + 2 * SO2, acc2.to(tl.bfloat16), mask=mask2)
    tl.store(ob + 3 * SO2, acc3.to(tl.bfloat16), mask=mask2)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self._frozen = None  # (shape key, grid, launch kwargs, reused out)
        self._graph_state = None

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        graph_st = self._graph_state
        if (
            graph_st is not None
            and graph_st[0] == x.data_ptr()
            and graph_st[1] == residual.data_ptr()
            and graph_st[2] == post_layer_mix.data_ptr()
            and graph_st[3] == comb_res_mix.data_ptr()
        ):
            graph_st[4].replay()
            return graph_st[5]

        st = self._frozen
        if st is not None and st[0] == residual.shape:
            out = st[3]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _mhc_post_nhwc_kernel.fn[st[1]](
                    x, residual, post_layer_mix, comb_res_mix,
                    out, **st[2])
            self._graph_state = (
                x.data_ptr(), residual.data_ptr(),
                post_layer_mix.data_ptr(), comb_res_mix.data_ptr(),
                graph, out,
            )
            return out

        return self._autotune_forward(
            x, residual, post_layer_mix, comb_res_mix
        )

    def _autotune_forward(self, x, residual, post_layer_mix, comb_res_mix):
        out = torch.empty_like(residual)
        N1 = x.shape[1]
        H = x.shape[2]
        M = residual.shape[2]
        layout = dict(
            N1=N1, H=H, M=M,
            SX0=x.stride(0), SX1=x.stride(1), SX2=x.stride(2),
            SR0=residual.stride(0), SR1=residual.stride(1),
            SR2=residual.stride(2), SR3=residual.stride(3),
            SP0=post_layer_mix.stride(0), SP1=post_layer_mix.stride(1),
            SP2=post_layer_mix.stride(2),
            SC0=comb_res_mix.stride(0), SC1=comb_res_mix.stride(1),
            SC2=comb_res_mix.stride(2), SC3=comb_res_mix.stride(3),
            SO0=out.stride(0), SO1=out.stride(1),
            SO2=out.stride(2), SO3=out.stride(3),
        )
        grid = lambda meta: (
            triton.cdiv(N1, meta['BLOCK_B']),
            x.shape[0],
            triton.cdiv(H, meta['BLOCK_H2']),
        )
        _mhc_post_nhwc_kernel[grid](
            x, residual, post_layer_mix, comb_res_mix, out,
            **layout,
        )
        cfg = getattr(_mhc_post_nhwc_kernel, "best_config", None)
        if cfg is not None:
            bb = cfg.kwargs['BLOCK_B']
            bh = cfg.kwargs['BLOCK_H2']
            kwargs = dict(
                **layout, BLOCK_B=bb, BLOCK_H2=bh,
                num_warps=cfg.num_warps, num_stages=cfg.num_stages,
            )
            self._frozen = (
                residual.shape,
                (
                    triton.cdiv(N1, bb), x.shape[0],
                    triton.cdiv(H, bh),
                ),
                kwargs,
                torch.empty_like(residual),
            )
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
