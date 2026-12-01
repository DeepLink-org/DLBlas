import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_sigmoid_bwd_kernel(
    input_mix_ptr, mhc_scale_ptr, mhc_base_ptr, grad_out_ptr,
    grad_input_mix_ptr, grad_mhc_scale_ptr, grad_mhc_base_ptr,
    B, N, C,
    stride_in_b, stride_in_n, stride_in_c,
    stride_go_b, stride_go_n, stride_go_c,
    stride_out_b, stride_out_n, stride_out_c,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)

    n_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_offsets = tl.arange(0, BLOCK_C)
    b = pid_b

    mask_n = n_offsets < N
    mask_c = c_offsets < C
    mask = mask_n[:, None] & mask_c[None, :]

    in_ptrs = input_mix_ptr + b * stride_in_b + n_offsets[:, None] * stride_in_n + c_offsets[None, :] * stride_in_c
    go_ptrs = grad_out_ptr + b * stride_go_b + n_offsets[:, None] * stride_go_n + c_offsets[None, :] * stride_go_c
    out_ptrs = grad_input_mix_ptr + b * stride_out_b + n_offsets[:, None] * stride_out_n + c_offsets[None, :] * stride_out_c

    x = tl.load(in_ptrs, mask=mask, other=0.0)
    gout = tl.load(go_ptrs, mask=mask, other=0.0)

    scale = tl.load(mhc_scale_ptr)
    base_vec = tl.load(mhc_base_ptr + c_offsets, mask=mask_c, other=0.0)

    z = x * scale + base_vec
    s = 1.0 / (1.0 + tl.exp(-z))
    ds = s * (1.0 - s)
    g_common = gout * ds

    gim = g_common * scale
    tl.store(out_ptrs, gim, mask=mask)

    prod_sum_c = tl.sum(g_common * x, axis=1)
    prod_sum = tl.sum(prod_sum_c, axis=0)
    tl.atomic_add(grad_mhc_scale_ptr, prod_sum)

    base_partial = tl.sum(g_common, axis=0)
    tl.atomic_add(grad_mhc_base_ptr + c_offsets, base_partial, mask=mask_c)


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input_mix, mhc_scale, mhc_base, grad_out):
        B, N, C = input_mix.shape

        grad_input_mix = torch.empty_like(input_mix)
        grad_mhc_scale = torch.zeros_like(mhc_scale)
        grad_mhc_base = torch.zeros_like(mhc_base)

        s_in_b, s_in_n, s_in_c = input_mix.stride()
        s_go_b, s_go_n, s_go_c = grad_out.stride()
        s_out_b, s_out_n, s_out_c = grad_input_mix.stride()

        BLOCK_N = 128
        BLOCK_C = C
        grid = (triton.cdiv(N, BLOCK_N), B)

        fused_sigmoid_bwd_kernel[grid](
            input_mix, mhc_scale, mhc_base, grad_out,
            grad_input_mix, grad_mhc_scale, grad_mhc_base,
            B, N, C,
            s_in_b, s_in_n, s_in_c,
            s_go_b, s_go_n, s_go_c,
            s_out_b, s_out_n, s_out_c,
            BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
            num_warps=4,
            num_stages=2,
        )

        return grad_input_mix, grad_mhc_scale, grad_mhc_base


class ModelNew(Model):
    pass


def get_inputs():
    input_mix = torch.randn(2, 1024, 4, dtype=torch.float32, device='cuda')
    mhc_scale = torch.randn(1, dtype=torch.float32, device='cuda')
    mhc_base = torch.randn(4, dtype=torch.float32, device='cuda')
    grad_out = torch.randn(2, 1024, 4, dtype=torch.float32, device='cuda')
    return [input_mix, mhc_scale, mhc_base, grad_out]


def get_init_inputs():
    return []
