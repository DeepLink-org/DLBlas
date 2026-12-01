import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def mhc_backward_kernel(
    input_mix_ptr,
    mhc_scale_ptr,
    mhc_base_ptr,
    grad_out_ptr,
    grad_input_mix_ptr,
    grad_mhc_scale_ptr,
    grad_mhc_base_ptr,
    BATCH01,
    MHC_MULT,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = BATCH01 * MHC_MULT
    mask = offsets < total

    input_mix = tl.load(input_mix_ptr + offsets, mask=mask, other=0.0)
    grad_out = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0)

    k_idx = offsets % MHC_MULT
    mhc_base = tl.load(mhc_base_ptr + k_idx, mask=mask, other=0.0)
    mhc_scale = tl.load(mhc_scale_ptr)

    z = input_mix * mhc_scale + mhc_base
    sig = tl.sigmoid(z)
    grad_z = grad_out * sig * (1.0 - sig)

    grad_im = grad_z * mhc_scale
    tl.store(grad_input_mix_ptr + offsets, grad_im, mask=mask)

    tl.atomic_add(grad_mhc_base_ptr + k_idx, grad_z, mask=mask)

    contrib_scale = tl.sum(tl.where(mask, grad_z * input_mix, 0.0))
    tl.atomic_add(grad_mhc_scale_ptr, contrib_scale)


def mhc_backward(input_mix, mhc_scale, mhc_base, grad_out):
    batch0, batch1, mhc_mult = input_mix.shape
    batch01 = batch0 * batch1

    input_flat = input_mix.reshape(-1).contiguous()
    grad_out_flat = grad_out.reshape(-1).contiguous()

    grad_input_mix = torch.empty_like(input_flat)
    grad_mhc_scale = torch.zeros(1, dtype=input_mix.dtype, device=input_mix.device)
    grad_mhc_base = torch.zeros(mhc_mult, dtype=input_mix.dtype, device=input_mix.device)

    total = batch01 * mhc_mult
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(total, BLOCK_SIZE),)

    mhc_backward_kernel[grid](
        input_flat,
        mhc_scale,
        mhc_base,
        grad_out_flat,
        grad_input_mix,
        grad_mhc_scale,
        grad_mhc_base,
        batch01,
        mhc_mult,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return (
        grad_input_mix.view(batch0, batch1, mhc_mult),
        grad_mhc_scale.view(1),
        grad_mhc_base,
    )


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
        return mhc_backward(input_mix, mhc_scale, mhc_base, grad_out)


class ModelNew(Model):
    pass


batch0 = 2
batch1 = 1024
mhc_mult = 4


def get_inputs():
    input_mix = torch.randn(batch0, batch1, mhc_mult, dtype=torch.float32, device="cuda")
    mhc_scale = torch.randn(1, dtype=torch.float32, device="cuda")
    mhc_base = torch.randn(mhc_mult, dtype=torch.float32, device="cuda")
    grad_out = torch.randn(batch0, batch1, mhc_mult, dtype=torch.float32, device="cuda")
    return [input_mix, mhc_scale, mhc_base, grad_out]


def get_init_inputs():
    return []
