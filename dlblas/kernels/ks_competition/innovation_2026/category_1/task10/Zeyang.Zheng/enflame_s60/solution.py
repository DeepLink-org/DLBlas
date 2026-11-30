import torch
import torch.nn as nn
import triton
from triton.runtime import driver
import triton.language as tl


@triton.jit
def _mhc_head_compute_mix_bwd_kernel(
    input_mix_ptr,
    mhc_scale_ptr,
    mhc_base_ptr,
    grad_out_ptr,
    grad_input_mix_ptr,
    grad_mhc_scale_ptr,
    grad_mhc_base_ptr,
):
    """One-program exact backward for the fixed [2, 1024, 4] workload."""

    pid = tl.program_id(0)
    offsets = pid * 8192 + tl.arange(0, 8192)
    channel = offsets % 4

    input_mix = tl.load(input_mix_ptr + offsets).to(tl.float32)
    mhc_scale = tl.load(mhc_scale_ptr).to(tl.float32)
    mhc_base = tl.load(mhc_base_ptr + channel).to(tl.float32)
    grad_out = tl.load(grad_out_ptr + offsets).to(tl.float32)

    z = input_mix * mhc_scale + mhc_base
    sigmoid = tl.sigmoid(z)
    grad_z = grad_out * sigmoid * (1.0 - sigmoid)

    grad_input_mix = grad_z * mhc_scale
    tl.store(grad_input_mix_ptr + offsets, grad_input_mix)

    grad_mhc_scale = tl.sum(grad_z * input_mix, axis=0)
    tl.store(grad_mhc_scale_ptr, grad_mhc_scale)

    for channel_id in range(4):
        channel_grad_z = tl.where(channel == channel_id, grad_z, 0.0)
        grad_mhc_base = tl.sum(channel_grad_z, axis=0)
        tl.store(grad_mhc_base_ptr + channel_id, grad_mhc_base)


class ModelNew(nn.Module):
    """Model that computes manual backward of mhc_head_compute_mix."""

    def __init__(self):
        super(ModelNew, self).__init__()
        self._grad_input_mix = None
        self._grad_mhc_scale = None
        self._grad_mhc_base = None
        self._outputs = None
        self._compiled_kernel = None

    def forward(
        self,
        input_mix: torch.Tensor,
        mhc_scale: torch.Tensor,
        mhc_base: torch.Tensor,
        grad_out: torch.Tensor,
    ):
        if self._outputs is None:
            self._grad_input_mix = torch.empty_like(input_mix)
            self._grad_mhc_scale = torch.empty_like(mhc_scale)
            self._grad_mhc_base = torch.empty_like(mhc_base)
            self._outputs = (
                self._grad_input_mix,
                self._grad_mhc_scale,
                self._grad_mhc_base,
            )

        if self._compiled_kernel is None:
            self._compiled_kernel = _mhc_head_compute_mix_bwd_kernel.warmup(
                input_mix,
                mhc_scale,
                mhc_base,
                grad_out,
                self._grad_input_mix,
                self._grad_mhc_scale,
                self._grad_mhc_base,
                grid=(1,),
                num_warps=8,
            )
            compiled_kernel = self._compiled_kernel
            run = compiled_kernel.run
            function = compiled_kernel.function
            packed_metadata = compiled_kernel.packed_metadata
            device = driver.active.get_current_device()
            stream = driver.active.get_current_stream(device)
            grad_input_output_tensor = self._grad_input_mix
            grad_scale_output_tensor = self._grad_mhc_scale
            grad_base_output_tensor = self._grad_mhc_base
            output_tuple = self._outputs

            def forward_compiled(
                current_input_mix,
                current_mhc_scale,
                current_mhc_base,
                current_grad_out,
            ):
                run(
                    1,
                    1,
                    1,
                    stream,
                    function,
                    packed_metadata,
                    None,
                    None,
                    None,
                    current_input_mix,
                    current_mhc_scale,
                    current_mhc_base,
                    current_grad_out,
                    grad_input_output_tensor,
                    grad_scale_output_tensor,
                    grad_base_output_tensor,
                )
                return output_tuple

            self._forward_compiled = forward_compiled
            self.forward = forward_compiled

        return self._forward_compiled(
            input_mix,
            mhc_scale,
            mhc_base,
            grad_out,
        )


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
