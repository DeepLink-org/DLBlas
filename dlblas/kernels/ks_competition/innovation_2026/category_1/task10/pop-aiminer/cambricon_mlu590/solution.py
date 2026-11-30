import torch
import torch.nn as nn

import triton
import triton.language as tl


@triton.jit
def mhc_backward_kernel(
    input_ptr,            # *f32, [B0, B1, M]
    grad_out_ptr,         # *f32, [B0, B1, M]
    mhc_scale_ptr,        # *f32, [1]
    mhc_base_ptr,         # *f32, [M]
    grad_input_ptr,       # *f32, [B0, B1, M]
    grad_mhc_scale_ptr,   # *f32, [1]
    grad_mhc_base_ptr,    # *f32, [M]
    B0: tl.int32,
    B1: tl.int32,
    M: tl.int32,
    stride_in_b0: tl.int32,
    stride_in_b1: tl.int32,
    stride_in_m: tl.int32,
    stride_go_b0: tl.int32,
    stride_go_b1: tl.int32,
    stride_go_m: tl.int32,
    stride_gi_b0: tl.int32,
    stride_gi_b1: tl.int32,
    stride_gi_m: tl.int32,
    BLOCK_B1: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_b0 = tl.program_id(0)
    pid_b1 = tl.program_id(1)
    pid_m = tl.program_id(2)

    off_b1 = pid_b1 * BLOCK_B1 + tl.arange(0, BLOCK_B1)
    off_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    tl.multiple_of(off_b1, BLOCK_B1)
    tl.multiple_of(off_m, BLOCK_M)
    tl.max_contiguous(off_b1, BLOCK_B1)
    tl.max_contiguous(off_m, BLOCK_M)

    mask_b1 = off_b1 < B1
    mask_m = off_m < M
    mask = mask_b1[:, None] & mask_m[None, :]

    # Pointers to tiles
    in_ptrs = input_ptr + pid_b0 * stride_in_b0 + off_b1[:, None] * stride_in_b1 + off_m[None, :] * stride_in_m
    go_ptrs = grad_out_ptr + pid_b0 * stride_go_b0 + off_b1[:, None] * stride_go_b1 + off_m[None, :] * stride_go_m
    gi_ptrs = grad_input_ptr + pid_b0 * stride_gi_b0 + off_b1[:, None] * stride_gi_b1 + off_m[None, :] * stride_gi_m

    # Loads
    x = tl.load(in_ptrs, mask=mask, other=0.0)
    go = tl.load(go_ptrs, mask=mask, other=0.0)
    scale = tl.load(mhc_scale_ptr)  # scalar
    base_m = tl.load(mhc_base_ptr + off_m, mask=mask_m, other=0.0)

    # Compute sigmoid and gradients using built-in sigmoid for potential HW optimization
    z = x * scale + base_m[None, :]
    s = tl.sigmoid(z)
    gz = go * s * (1.0 - s)

    # grad_mhc_base: sum over (B0, B1) for each m. Reduce B1 within tile and atomically add.
    sum_gz_b1 = tl.sum(gz, axis=0)  # shape [BLOCK_M]
    tl.atomic_add(grad_mhc_base_ptr + off_m, sum_gz_b1, mask=mask_m)

    # grad_mhc_scale: sum over all elements of (gz * x)
    partial_m = tl.sum(gz * x, axis=0)       # [BLOCK_M]
    partial_scalar = tl.sum(partial_m, axis=0)  # scalar
    tl.atomic_add(grad_mhc_scale_ptr, partial_scalar)

    # grad_input_mix
    gi = gz * scale
    tl.store(gi_ptrs, gi, mask=mask)


class ModelNew(nn.Module):
    """
    Model that computes manual backward of mhc_head_compute_mix using a Triton kernel.
    """

    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(
        self,
        input_mix: torch.Tensor,
        mhc_scale,
        mhc_base: torch.Tensor,
        grad_out: torch.Tensor,
    ):
        # Fallback to PyTorch when Triton/MLU device not available
        dev_type = input_mix.device.type
        if dev_type not in ("cuda", "mlu"):
            z = input_mix * mhc_scale + mhc_base
            sigmoid = torch.sigmoid(z)
            grad_z = grad_out * sigmoid * (1 - sigmoid)
            grad_input_mix = grad_z * mhc_scale
            grad_mhc_base = grad_z.sum(dim=(0, 1), keepdim=True).view(-1)
            grad_mhc_scale = (grad_z * input_mix).sum(dim=(0, 1, 2), keepdim=True).view(1)
            return grad_input_mix, grad_mhc_scale, grad_mhc_base

        assert input_mix.dtype == torch.float32, "This kernel currently supports float32."
        assert grad_out.dtype == torch.float32
        B0, B1, M = input_mix.shape

        # Ensure parameters are on the correct device/dtype and shapes are expected
        if torch.is_tensor(mhc_scale):
            mhc_scale_c = mhc_scale.to(device=input_mix.device, dtype=input_mix.dtype).view(1).contiguous()
        else:
            mhc_scale_c = torch.tensor([float(mhc_scale)], device=input_mix.device, dtype=input_mix.dtype)
        mhc_base_c = mhc_base.to(device=input_mix.device, dtype=input_mix.dtype).contiguous()

        # Allocate outputs
        grad_input_mix = torch.empty_like(input_mix)
        grad_mhc_scale = torch.zeros((1,), dtype=input_mix.dtype, device=input_mix.device)
        grad_mhc_base = torch.zeros((M,), dtype=input_mix.dtype, device=input_mix.device)

        # Strides in elements
        s_in0, s_in1, s_in2 = input_mix.stride()
        s_go0, s_go1, s_go2 = grad_out.stride()
        s_gi0, s_gi1, s_gi2 = grad_input_mix.stride()

        # Launch configuration - tuned for better occupancy and throughput
        BLOCK_B1 = 256
        BLOCK_M = 16
        grid = (B0, triton.cdiv(B1, BLOCK_B1), triton.cdiv(M, BLOCK_M))

        mhc_backward_kernel[grid](
            input_mix, grad_out, mhc_scale_c, mhc_base_c,
            grad_input_mix, grad_mhc_scale, grad_mhc_base,
            B0, B1, M,
            s_in0, s_in1, s_in2,
            s_go0, s_go1, s_go2,
            s_gi0, s_gi1, s_gi2,
            BLOCK_B1=BLOCK_B1,
            BLOCK_M=BLOCK_M,
            num_warps=4,
            num_stages=2,
        )

        return grad_input_mix, grad_mhc_scale.view(1), grad_mhc_base.view(-1)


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