import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def mhc_post_fused_kernel(
    x_ptr,
    residual_ptr,
    post_ptr,
    comb_ptr,
    out_ptr,
    n0, n1, H,
    M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_ab = tl.program_id(2)

    a = pid_ab // n1
    b = pid_ab % n1

    n_start = pid_n * BLOCK_N
    c_start = pid_c * BLOCK_C

    n_offsets = n_start + tl.arange(0, BLOCK_N)
    c_offsets = c_start + tl.arange(0, BLOCK_C)

    n_mask = n_offsets < M
    c_mask = c_offsets < H

    ab_idx = a * n1 + b

    x_base = ab_idx * H
    resid_base = ab_idx * M * H
    post_base = ab_idx * M
    comb_base = ab_idx * M * M
    out_base = ab_idx * M * H

    acc = tl.zeros((BLOCK_N, BLOCK_C), dtype=tl.float32)

    for m in range(M):
        comb_ptrs = comb_base + m * M + n_offsets
        comb_vals = tl.load(comb_ptr + comb_ptrs, mask=n_mask, other=0.0)

        resid_ptrs = resid_base + m * H + c_offsets
        resid_vals_bf16 = tl.load(residual_ptr + resid_ptrs, mask=c_mask, other=tl.zeros((), dtype=tl.bfloat16))
        resid_vals = tl.cast(resid_vals_bf16, tl.float32)

        acc += comb_vals[:, None] * resid_vals[None, :]

    x_vals_bf16 = tl.load(x_ptr + x_base + c_offsets, mask=c_mask, other=tl.zeros((), dtype=tl.bfloat16))
    x_vals = tl.cast(x_vals_bf16, tl.float32)
    post_vals = tl.load(post_ptr + post_base + n_offsets, mask=n_mask, other=0.0)
    acc += post_vals[:, None] * x_vals[None, :]

    out_ptrs = out_base + n_offsets[:, None] * H + c_offsets[None, :]
    out_mask = n_mask[:, None] & c_mask[None, :]
    tl.store(out_ptr + out_ptrs, tl.cast(acc, tl.bfloat16), mask=out_mask)


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        n0, n1, h = x.shape
        mhc_mult = residual.shape[2]

        if post_layer_mix.dtype != torch.float32:
            post_layer_mix = post_layer_mix.float()
        if comb_res_mix.dtype != torch.float32:
            comb_res_mix = comb_res_mix.float()

        x_c = x.contiguous()
        residual_c = residual.contiguous()
        post_c = post_layer_mix.contiguous()
        comb_c = comb_res_mix.contiguous()

        out = torch.empty((n0, n1, mhc_mult, h), dtype=torch.bfloat16, device=x.device)

        if h >= 2048:
            BLOCK_C = 2048
        elif h >= 1024:
            BLOCK_C = 1024
        elif h >= 512:
            BLOCK_C = 512
        else:
            BLOCK_C = 256
        BLOCK_N = min(mhc_mult, 8)

        grid = (
            triton.cdiv(h, BLOCK_C),
            triton.cdiv(mhc_mult, BLOCK_N),
            n0 * n1,
        )

        mhc_post_fused_kernel[grid](
            x_c,
            residual_c,
            post_c,
            comb_c,
            out,
            n0, n1, h,
            M=mhc_mult, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
            num_warps=2, num_stages=2,
        )

        return out


class ModelNew(Model):
    pass


n0 = 2
n1 = 4096
h = 1280
mhc_mult = 4


def generate_mhc_post_test_data(
    n0: int,
    n1: int,
    h: int,
    mhc_mult: int,
) -> dict[str, torch.Tensor]:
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
