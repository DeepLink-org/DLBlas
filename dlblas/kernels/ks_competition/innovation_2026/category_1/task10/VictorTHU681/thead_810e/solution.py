"""Task10 head_compute_mix_bwd — triton 3.0 兼容变体（沐曦/昆仑芯 3.0.0、天数 3.1.0）。

与 3.6 主实现（impl/task10_head_compute_mix_bwd.py）的差异：
- 去掉 CUDA graph 捕获/replay 与指针键控 hot path，每次 forward 走普通
  kernel[grid] 调用（即主实现里的 eager miss 路径）；
- 输出缓冲按形状复用（kernel 每次全量重写，正确性不受影响）。
kernel 算法本体（单 program 融合 sigmoid backward + 双归约）与 ModelNew
语义、输出结构（gx, gs, gb 三元组）不变。
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mix_bwd_kernel(
    x_ptr,       # input_mix          [R, C] fp32 (contiguous)
    go_ptr,      # grad_out           [R, C] fp32
    scale_ptr,   # mhc_scale          [1]    fp32
    base_ptr,    # mhc_base           [C]    fp32
    gx_ptr,      # out: grad_input    [R, C] fp32
    gs_ptr,      # out: grad_scale    [1]    fp32
    gb_ptr,      # out: grad_base     [C]    fp32
    R,
    C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # Single-program kernel: the whole problem (R*C elements) is small enough
    # that one launch with in-register reductions beats any multi-kernel plan.
    scale = tl.load(scale_ptr)
    cols = tl.arange(0, C)
    base = tl.load(base_ptr + cols)

    acc_base = tl.zeros([C], dtype=tl.float32)
    acc_scale = tl.zeros([1], dtype=tl.float32)

    for r0 in range(0, R, BLOCK_R):
        rows = r0 + tl.arange(0, BLOCK_R)
        row_mask = rows < R
        offs = rows[:, None] * C + cols[None, :]
        mask = row_mask[:, None]

        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        go = tl.load(go_ptr + offs, mask=mask, other=0.0)

        sig = tl.sigmoid(x * scale + base[None, :])
        gz = go * sig * (1.0 - sig)

        tl.store(gx_ptr + offs, gz * scale, mask=mask)
        acc_base += tl.sum(gz, axis=0)
        acc_scale += tl.sum(gz * x)

    tl.store(gb_ptr + cols, acc_base)
    tl.store(gs_ptr + tl.arange(0, 1), acc_scale)


class ModelNew(nn.Module):
    """
    Triton implementation of the manual backward of mhc_head_compute_mix.
    One fused kernel (sigmoid backward + elementwise grads + both reductions),
    launched eagerly on every call; there is no torch-op fallback anywhere.
    """

    def __init__(self):
        super(ModelNew, self).__init__()
        self._outs = None
        self._r = 0
        self._block_r = 0

    def forward(
        self,
        input_mix: torch.Tensor,
        mhc_scale: torch.Tensor,
        mhc_base: torch.Tensor,
        grad_out: torch.Tensor,
    ):
        x = input_mix.contiguous()
        go = grad_out.contiguous()
        n0, n1, c = x.shape

        outs = self._outs
        if outs is None or outs[0].shape != x.shape:
            dev = x.device
            gx = torch.empty_like(x)
            gs = torch.empty(1, device=dev, dtype=torch.float32)
            gb = torch.empty(c, device=dev, dtype=torch.float32)
            outs = (gx, gs, gb)
            self._outs = outs
            self._r = n0 * n1
            self._block_r = min(2048, triton.next_power_of_2(self._r))
        gx, gs, gb = outs

        _mix_bwd_kernel[(1,)](
            x, go, mhc_scale, mhc_base, gx, gs, gb,
            self._r, C=c, BLOCK_R=self._block_r,
            num_warps=4, num_stages=1,
        )
        return outs


batch0 = 2
batch1 = 1024
mhc_mult = 4


def get_inputs():
    input_mix = torch.randn(batch0, batch1, mhc_mult, dtype=torch.float32)
    mhc_scale = torch.randn(1, dtype=torch.float32)
    mhc_base = torch.randn(mhc_mult, dtype=torch.float32)
    grad_out = torch.randn(batch0, batch1, mhc_mult, dtype=torch.float32)

    return [input_mix, mhc_scale, mhc_base, grad_out]


def get_init_inputs():
    return []
