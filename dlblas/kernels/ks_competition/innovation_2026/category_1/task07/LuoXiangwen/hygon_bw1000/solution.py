import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _mhc_post_kernel(
    comb_ptr,
    residual_ptr,
    post_ptr,
    x_ptr,
    out_ptr,
    stride_comb_n,
    stride_comb_j,
    stride_comb_i,
    stride_res_n,
    stride_res_j,
    stride_res_h,
    stride_post_n,
    stride_post_i,
    stride_xn,
    stride_xh,
    stride_out_n,
    stride_out_i,
    stride_out_h,
    H: tl.constexpr,
    HC: tl.constexpr,
    H_BLK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_j = tl.arange(0, HC)[:, None]
    offs_i = tl.arange(0, HC)[None, :]

    comb_ptrs = comb_ptr + pid_n * stride_comb_n + offs_j * stride_comb_j + offs_i * stride_comb_i
    comb_data = tl.load(comb_ptrs)

    post_ptrs = post_ptr + pid_n * stride_post_n + tl.arange(0, HC) * stride_post_i
    post_data = tl.load(post_ptrs)

    start_h = pid_h * H_BLK
    offs_h = start_h + tl.arange(0, H_BLK)
    h_mask = offs_h < H

    res_ptrs = residual_ptr + pid_n * stride_res_n + offs_j * stride_res_j + offs_h[None, :] * stride_res_h
    res_data = tl.load(res_ptrs, mask=h_mask[None, :], other=0.0)

    prod = comb_data[:, :, None] * res_data[:, None, :].to(tl.float32)
    term2 = tl.sum(prod, axis=0)

    x_ptrs = x_ptr + pid_n * stride_xn + offs_h * stride_xh
    x_data = tl.load(x_ptrs, mask=h_mask, other=0.0).to(tl.float32)

    result = post_data[:, None] * x_data[None, :] + term2

    out_ptrs = out_ptr + pid_n * stride_out_n + offs_j * stride_out_i + offs_h[None, :] * stride_out_h
    tl.store(out_ptrs, result.to(tl.bfloat16), mask=h_mask[None, :])


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self._out = None

    def forward(self, x, residual, post_layer_mix, comb_res_mix):
        n0, n1, h = x.shape
        mhc = residual.shape[2]
        N = n0 * n1
        x3 = x.reshape(N, h)
        res3 = residual.reshape(N, mhc, h)
        post3 = post_layer_mix.reshape(N, mhc)
        comb3 = comb_res_mix.reshape(N, mhc, mhc)
        if self._out is None or self._out.shape != (N, mhc, h) or self._out.device != x.device:
            self._out = torch.empty((N, mhc, h), dtype=torch.bfloat16, device=x.device)
        out = self._out
        BLOCK_H = 512
        grid = (N, triton.cdiv(h, BLOCK_H))
        _mhc_post_kernel[grid](
            comb3,
            res3,
            post3,
            x3,
            out,
            comb3.stride(0),
            comb3.stride(1),
            comb3.stride(2),
            res3.stride(0),
            res3.stride(1),
            res3.stride(2),
            post3.stride(0),
            post3.stride(1),
            x3.stride(0),
            x3.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            H=h,
            HC=mhc,
            H_BLK=BLOCK_H,
        )
        return out.reshape(n0, n1, mhc, h)


class ModelNew(Model):
    pass


def get_inputs():
    x = torch.randn(2, 4096, 1280, dtype=torch.bfloat16, device='cuda')
    residual = torch.randn(2, 4096, 4, 1280, dtype=torch.bfloat16, device='cuda')
    post_layer_mix = torch.randn(2, 4096, 4, 1, dtype=torch.float32, device='cuda')
    comb_res_mix = torch.randn(2, 4096, 4, 4, dtype=torch.float32, device='cuda')
    return [x, residual, post_layer_mix, comb_res_mix]


def get_init_inputs():
    return []
