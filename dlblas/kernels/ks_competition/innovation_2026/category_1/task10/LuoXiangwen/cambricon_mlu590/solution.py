import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_backward_kernel(
    input_ptr,
    grad_out_ptr,
    mhc_base_ptr,
    mhc_scale_ptr,
    out_grad_input_ptr,
    out_grad_scale_ptr,
    out_grad_base_ptr,
    M, N,
    stride_in_m, stride_in_n,
    stride_go_m, stride_go_n,
    stride_out_m, stride_out_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    input_idx = offs_m[:, None] * stride_in_m + offs_n[None, :] * stride_in_n
    go_idx = offs_m[:, None] * stride_go_m + offs_n[None, :] * stride_go_n
    out_idx = offs_m[:, None] * stride_out_m + offs_n[None, :] * stride_out_n

    x = tl.load(input_ptr + input_idx, mask=mask, other=0.0)
    go = tl.load(grad_out_ptr + go_idx, mask=mask, other=0.0)

    base = tl.load(mhc_base_ptr + offs_n, mask=mask_n, other=0.0)
    scale = mhc_scale_ptr

    z = x * scale + base[None, :]
    sigmoid = 1.0 / (1.0 + tl.exp(-z))
    s = sigmoid * (1.0 - sigmoid)

    gs = go * s

    tl.store(out_grad_input_ptr + out_idx, gs * scale, mask=mask)

    gmb_vec = tl.sum(gs, axis=0)
    tl.atomic_add(out_grad_base_ptr + offs_n, gmb_vec, mask=mask_n)

    tile_sum_m = tl.sum(gs * x, axis=1)
    tile_sum_all = tl.sum(tile_sum_m, axis=0)
    tl.atomic_add(out_grad_scale_ptr + 0, tile_sum_all)


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(
        self,
        input_mix: torch.Tensor,
        mhc_scale: torch.Tensor,
        mhc_base: torch.Tensor,
        grad_out: torch.Tensor,
    ):
        n0, n1, N = input_mix.shape
        M = n0 * n1

        x_flat = input_mix.view(M, N)
        go_flat = grad_out.view(M, N)

        grad_input_flat = torch.empty_like(x_flat)
        grad_mhc_base = torch.zeros_like(mhc_base)
        grad_mhc_scale = torch.zeros(1, dtype=input_mix.dtype, device=input_mix.device)

        stride_in_m, stride_in_n = x_flat.stride()
        stride_go_m, stride_go_n = go_flat.stride()
        stride_out_m, stride_out_n = grad_input_flat.stride()

        BLOCK_M = 256
        BLOCK_N = 4
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        fused_backward_kernel[grid](
            x_flat,
            go_flat,
            mhc_base,
            mhc_scale,
            grad_input_flat,
            grad_mhc_scale,
            grad_mhc_base,
            M, N,
            stride_in_m, stride_in_n,
            stride_go_m, stride_go_n,
            stride_out_m, stride_out_n,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=2,
        )

        grad_input_mix = grad_input_flat.view(n0, n1, N)

        return grad_input_mix, grad_mhc_scale.view(1), grad_mhc_base


class ModelNew(Model):
    pass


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
