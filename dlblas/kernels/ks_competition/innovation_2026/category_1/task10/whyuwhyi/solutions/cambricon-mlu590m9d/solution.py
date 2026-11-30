# Cambricon MLU590-M9D evaluation reference.
import torch
import torch.nn as nn
import torch_mlu
import triton
import triton.language as tl


@triton.jit
def fused_sigmoid_bwd_kernel(
    input_ptr,          # *f32, shape [B0, B1, M]
    scale_ptr,          # scalar (passed as float)
    base_ptr,           # *f32, shape [M]
    grad_out_ptr,       # *f32, shape [B0, B1, M]
    grad_input_ptr,     # *f32, shape [B0, B1, M]
    grad_scale_ptr,     # *f32, shape [1]
    grad_base_ptr,      # *f32, shape [M]
    B0: tl.constexpr,
    B1: tl.constexpr,
    M: tl.constexpr,
    stride_b0: tl.constexpr,
    stride_b1: tl.constexpr,
    stride_m: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # 2D tiling over rows (R = B0 * B1) and last dimension M
    pid_r = tl.program_id(0)
    pid_m = tl.program_id(1)
    R = B0 * B1

    r_offsets = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    mask_r = r_offsets < R
    mask_m = m_offsets < M
    mask = mask_r[:, None] & mask_m[None, :]

    # Map flattened r to (b0, b1)
    b1_idx = r_offsets % B1
    b0_idx = r_offsets // B1

    offs = b0_idx[:, None] * stride_b0 + b1_idx[:, None] * stride_b1 + m_offsets[None, :] * stride_m

    # Load inputs
    x = tl.load(input_ptr + offs, mask=mask, other=0.0)
    go = tl.load(grad_out_ptr + offs, mask=mask, other=0.0)

    # Load scalar scale and vector base
    scale = scale_ptr
    base = tl.load(base_ptr + m_offsets, mask=mask_m, other=0.0)

    # Compute forward intermediates
    z = x * scale + base[None, :]
    s = tl.sigmoid(z)
    # grad_z = grad_out * sigmoid * (1 - sigmoid)
    gz = go * s * (1.0 - s)

    # grad_input_mix = grad_z * mhc_scale
    gi = gz * scale
    tl.store(grad_input_ptr + offs, gi, mask=mask)

    # grad_mhc_base = sum_{b0,b1} grad_z -> per m
    partial_base = tl.sum(gz, axis=0)  # [BLOCK_M]
    tl.atomic_add(grad_base_ptr + m_offsets, partial_base, mask=mask_m)

    # grad_mhc_scale = sum_{b0,b1,m} (grad_z * input_mix)
    # Fuse multiply into reduction to reduce register pressure
    partial_scale_rows = tl.sum(gz * x, axis=1)  # [BLOCK_R]
    sum_scale = tl.sum(partial_scale_rows, axis=0)  # scalar
    tl.atomic_add(grad_scale_ptr + 0, sum_scale)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        input_mix: torch.Tensor,
        mhc_scale: torch.Tensor,
        mhc_base: torch.Tensor,
        grad_out: torch.Tensor,
    ):
        # Shapes
        B0, B1, M = input_mix.shape
        # Prepare outputs
        grad_input_mix = torch.empty_like(input_mix)
        grad_mhc_scale = torch.zeros((1,), dtype=input_mix.dtype, device=input_mix.device)
        grad_mhc_base = torch.zeros((M,), dtype=input_mix.dtype, device=input_mix.device)

        # Strides in elements
        s0, s1, s2 = input_mix.stride()

        # Ensure scale is passed as a scalar to the kernel (robust to python float or tensor inputs)
        if isinstance(mhc_scale, torch.Tensor):
            # Support 0-d or 1-d with single element
            scale_val = float(mhc_scale.reshape(-1)[0].item())
        else:
            scale_val = float(mhc_scale)

        # Tuned launch parameters for typical small M to reduce wasted threads and atomics
        BLOCK_R = 256
        BLOCK_M = 8
        grid = (triton.cdiv(B0 * B1, BLOCK_R), triton.cdiv(M, BLOCK_M))
        fused_sigmoid_bwd_kernel[grid](
            input_mix,
            scale_val,
            mhc_base,
            grad_out,
            grad_input_mix,
            grad_mhc_scale,
            grad_mhc_base,
            B0,
            B1,
            M,
            s0,
            s1,
            s2,
            BLOCK_R=BLOCK_R,
            BLOCK_M=BLOCK_M,
            num_warps=2,
            num_stages=2,
        )
        return grad_input_mix, grad_mhc_scale, grad_mhc_base


batch0 = 2
batch1 = 1024
mhc_mult = 4


def get_inputs():
    shape = (batch0, batch1, mhc_mult)
    input_mix = torch.randn(*shape, dtype=torch.float32, device="mlu")
    mhc_scale = torch.randn(1, dtype=torch.float32, device="mlu")
    mhc_base = torch.randn(
        mhc_mult, dtype=torch.float32, device="mlu"
    )
    grad_out = torch.randn(*shape, dtype=torch.float32, device="mlu")
    return [input_mix, mhc_scale, mhc_base, grad_out]


def get_init_inputs():
    return []