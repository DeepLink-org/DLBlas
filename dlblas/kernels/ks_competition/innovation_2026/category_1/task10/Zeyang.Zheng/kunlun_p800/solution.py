import torch
import torch.nn as nn

import triton
import triton.language as tl
from triton.runtime import driver


@triton.jit
def _head_compute_mix_bwd_sequential_kernel(
    input_mix_ptr,
    mhc_scale_ptr,
    mhc_base_ptr,
    grad_out_ptr,
    workspace_ptr,
):
    """Compute all four channels sequentially for one 256-row block."""
    program_id = tl.program_id(0)
    rows = program_id * 512 + tl.arange(0, 512)
    mhc_scale = tl.load(mhc_scale_ptr)

    offsets_0 = rows * 4 + 0
    mhc_base_0 = tl.load(mhc_base_ptr + 0)
    input_mix_0 = tl.load(input_mix_ptr + offsets_0)
    grad_out_0 = tl.load(grad_out_ptr + offsets_0)
    z_0 = input_mix_0 * mhc_scale + mhc_base_0
    sigmoid_0 = tl.sigmoid(z_0)
    grad_z_0 = grad_out_0 * sigmoid_0 * (1.0 - sigmoid_0)
    tl.store(workspace_ptr + offsets_0, grad_z_0 * mhc_scale)
    partial_base_0 = tl.sum(grad_z_0, axis=0)
    partial_scale_0 = tl.sum(grad_z_0 * input_mix_0, axis=0)
    tl.store(workspace_ptr + (8200 + program_id), partial_base_0)

    offsets_1 = rows * 4 + 1
    mhc_base_1 = tl.load(mhc_base_ptr + 1)
    input_mix_1 = tl.load(input_mix_ptr + offsets_1)
    grad_out_1 = tl.load(grad_out_ptr + offsets_1)
    z_1 = input_mix_1 * mhc_scale + mhc_base_1
    sigmoid_1 = tl.sigmoid(z_1)
    grad_z_1 = grad_out_1 * sigmoid_1 * (1.0 - sigmoid_1)
    tl.store(workspace_ptr + offsets_1, grad_z_1 * mhc_scale)
    partial_base_1 = tl.sum(grad_z_1, axis=0)
    partial_scale_1 = tl.sum(grad_z_1 * input_mix_1, axis=0)
    tl.store(workspace_ptr + (8204 + program_id), partial_base_1)

    offsets_2 = rows * 4 + 2
    mhc_base_2 = tl.load(mhc_base_ptr + 2)
    input_mix_2 = tl.load(input_mix_ptr + offsets_2)
    grad_out_2 = tl.load(grad_out_ptr + offsets_2)
    z_2 = input_mix_2 * mhc_scale + mhc_base_2
    sigmoid_2 = tl.sigmoid(z_2)
    grad_z_2 = grad_out_2 * sigmoid_2 * (1.0 - sigmoid_2)
    tl.store(workspace_ptr + offsets_2, grad_z_2 * mhc_scale)
    partial_base_2 = tl.sum(grad_z_2, axis=0)
    partial_scale_2 = tl.sum(grad_z_2 * input_mix_2, axis=0)
    tl.store(workspace_ptr + (8208 + program_id), partial_base_2)

    offsets_3 = rows * 4 + 3
    mhc_base_3 = tl.load(mhc_base_ptr + 3)
    input_mix_3 = tl.load(input_mix_ptr + offsets_3)
    grad_out_3 = tl.load(grad_out_ptr + offsets_3)
    z_3 = input_mix_3 * mhc_scale + mhc_base_3
    sigmoid_3 = tl.sigmoid(z_3)
    grad_z_3 = grad_out_3 * sigmoid_3 * (1.0 - sigmoid_3)
    tl.store(workspace_ptr + offsets_3, grad_z_3 * mhc_scale)
    partial_base_3 = tl.sum(grad_z_3, axis=0)
    partial_scale_3 = tl.sum(grad_z_3 * input_mix_3, axis=0)
    tl.store(workspace_ptr + (8212 + program_id), partial_base_3)

    partial_scale = partial_scale_0 + partial_scale_1
    partial_scale = partial_scale + partial_scale_2
    partial_scale = partial_scale + partial_scale_3
    tl.store(workspace_ptr + (8216 + program_id), partial_scale)


@triton.jit
def _head_compute_mix_bwd_sequential_finalize_kernel(workspace_ptr):
    """Reduce eight row-block partials per channel and eight scale partials."""
    row_blocks = tl.arange(0, 4)
    base_partial_0 = tl.load(workspace_ptr + (8200 + row_blocks))
    base_partial_1 = tl.load(workspace_ptr + (8204 + row_blocks))
    base_partial_2 = tl.load(workspace_ptr + (8208 + row_blocks))
    base_partial_3 = tl.load(workspace_ptr + (8212 + row_blocks))
    scale_partials = tl.load(workspace_ptr + (8216 + row_blocks))

    total_base_0 = tl.sum(base_partial_0, axis=0)
    total_base_1 = tl.sum(base_partial_1, axis=0)
    total_base_2 = tl.sum(base_partial_2, axis=0)
    total_base_3 = tl.sum(base_partial_3, axis=0)
    total_scale = tl.sum(scale_partials, axis=0)

    tl.store(workspace_ptr + 8192, total_scale)
    tl.store(workspace_ptr + 8193, total_base_0)
    tl.store(workspace_ptr + 8194, total_base_1)
    tl.store(workspace_ptr + 8195, total_base_2)
    tl.store(workspace_ptr + 8196, total_base_3)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self._workspace = None
        self._workspace_address = None
        self._grad_input_mix = None
        self._grad_mhc_scale = None
        self._grad_mhc_base = None
        self._outputs = None
        self._compiled_partial = None
        self._compiled_finalize = None
        self._compiled_stream = None
        self._input_mix_tensor = None
        self._mhc_scale_tensor = None
        self._mhc_base_tensor = None
        self._grad_out_tensor = None
        self._input_mix_address = None
        self._mhc_scale_address = None
        self._mhc_base_address = None
        self._grad_out_address = None

    def _ensure_compiled(self, input_mix, mhc_scale, mhc_base, grad_out):
        if self._compiled_partial is not None:
            return
        self._workspace = torch.empty((8220,), dtype=torch.float32, device=input_mix.device)
        self._workspace_address = self._workspace.data_ptr()
        self._grad_input_mix = self._workspace[0:8192].view(2, 1024, 4)
        self._grad_mhc_scale = self._workspace[8192:8193]
        self._grad_mhc_base = self._workspace[8193:8197]
        self._outputs = (self._grad_input_mix, self._grad_mhc_scale, self._grad_mhc_base)
        self._input_mix_tensor, self._mhc_scale_tensor = input_mix, mhc_scale
        self._mhc_base_tensor, self._grad_out_tensor = mhc_base, grad_out
        self._input_mix_address = input_mix.data_ptr()
        self._mhc_scale_address = mhc_scale.data_ptr()
        self._mhc_base_address = mhc_base.data_ptr()
        self._grad_out_address = grad_out.data_ptr()
        self._compiled_partial = _head_compute_mix_bwd_sequential_kernel.warmup(input_mix, mhc_scale, mhc_base, grad_out, self._workspace, grid=(4,))
        self._compiled_finalize = _head_compute_mix_bwd_sequential_finalize_kernel.warmup(self._workspace, grid=(1,))
        device = driver.active.get_current_device()
        self._compiled_stream = driver.active.get_current_stream(device)

    def _bind_steady_state(self):
        partial_run, finalize_run = self._compiled_partial.run, self._compiled_finalize.run
        partial_function, partial_metadata = self._compiled_partial.function, self._compiled_partial.packed_metadata
        finalize_function, finalize_metadata = self._compiled_finalize.function, self._compiled_finalize.packed_metadata
        stream, workspace_address, outputs = self._compiled_stream, self._workspace_address, self._outputs
        input_mix_tensor, mhc_scale_tensor = self._input_mix_tensor, self._mhc_scale_tensor
        mhc_base_tensor, grad_out_tensor = self._mhc_base_tensor, self._grad_out_tensor
        input_mix_address, mhc_scale_address = self._input_mix_address, self._mhc_scale_address
        mhc_base_address, grad_out_address = self._mhc_base_address, self._grad_out_address
        def steady_forward(current_input_mix, current_mhc_scale, current_mhc_base, current_grad_out):
            nonlocal input_mix_tensor, mhc_scale_tensor, mhc_base_tensor, grad_out_tensor
            nonlocal input_mix_address, mhc_scale_address, mhc_base_address, grad_out_address
            if current_input_mix is not input_mix_tensor:
                input_mix_tensor, input_mix_address = current_input_mix, current_input_mix.data_ptr()
            if current_mhc_scale is not mhc_scale_tensor:
                mhc_scale_tensor, mhc_scale_address = current_mhc_scale, current_mhc_scale.data_ptr()
            if current_mhc_base is not mhc_base_tensor:
                mhc_base_tensor, mhc_base_address = current_mhc_base, current_mhc_base.data_ptr()
            if current_grad_out is not grad_out_tensor:
                grad_out_tensor, grad_out_address = current_grad_out, current_grad_out.data_ptr()
            partial_run(4, 1, 1, stream, partial_function, partial_metadata, None, None, None, input_mix_address, mhc_scale_address, mhc_base_address, grad_out_address, workspace_address)
            finalize_run(1, 1, 1, stream, finalize_function, finalize_metadata, None, None, None, workspace_address)
            return outputs
        self.forward = steady_forward

    def forward(self, input_mix, mhc_scale, mhc_base, grad_out):
        self._ensure_compiled(input_mix, mhc_scale, mhc_base, grad_out)
        self._bind_steady_state()
        return self.forward(input_mix, mhc_scale, mhc_base, grad_out)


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
