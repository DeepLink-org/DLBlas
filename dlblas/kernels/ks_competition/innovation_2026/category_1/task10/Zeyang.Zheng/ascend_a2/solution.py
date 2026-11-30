import torch
import torch.nn as nn
import torch_npu
import triton
import triton.language as tl


@triton.jit
def _head_compute_mix_bwd_partials_kernel(
    input_mix_ptr,
    mhc_scale_ptr,
    mhc_base_ptr,
    grad_out_ptr,
    workspace_ptr,
):
    grad_input_mix_ptr = workspace_ptr
    partials_ptr = workspace_ptr + 8200

    program_id = tl.program_id(0)
    rows = program_id * 256 + tl.arange(0, 256)
    channels = tl.arange(0, 4)
    offsets = rows[:, None] * 4 + channels[None, :]

    mhc_scale = tl.load(mhc_scale_ptr)
    mhc_base = tl.load(mhc_base_ptr + channels)[None, :]
    input_mix = tl.load(input_mix_ptr + offsets)
    grad_out = tl.load(grad_out_ptr + offsets)

    z = input_mix * mhc_scale + mhc_base
    sigmoid = tl.sigmoid(z)
    grad_z = grad_out * sigmoid * (1.0 - sigmoid)

    tl.store(grad_input_mix_ptr + offsets, grad_z * mhc_scale)
    partial_base = tl.sum(grad_z, axis=0)
    partial_scale = tl.sum(tl.sum(grad_z * input_mix, axis=0), axis=0)

    partial_offset = program_id * 8
    tl.store(partials_ptr + partial_offset, partial_scale)
    tl.store(partials_ptr + partial_offset + 1 + channels, partial_base)


@triton.jit
def _head_compute_mix_bwd_finalize_kernel(workspace_ptr):
    grad_mhc_scale_ptr = workspace_ptr + 8192
    grad_mhc_base_ptr = workspace_ptr + 8193
    partials_ptr = workspace_ptr + 8200

    partial_programs = tl.arange(0, 8)
    channels = tl.arange(0, 4)
    partial_scales = tl.load(partials_ptr + partial_programs * 8)
    partial_bases = tl.load(
        partials_ptr
        + partial_programs[:, None] * 8
        + 1
        + channels[None, :]
    )
    total_scale = tl.sum(partial_scales, axis=0)
    total_base = tl.sum(partial_bases, axis=0)
    tl.store(grad_mhc_scale_ptr, total_scale)
    tl.store(grad_mhc_base_ptr + channels, total_base)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self._workspace = torch.empty(
            (8264,), dtype=torch.float32, device="npu"
        )
        self._grad_input_mix = self._workspace[0:8192].view(2, 1024, 4)
        self._grad_mhc_scale = self._workspace[8192:8193]
        self._grad_mhc_base = self._workspace[8193:8197]

    def _capture_and_replay(
        self,
        input_mix: torch.Tensor,
        mhc_scale: torch.Tensor,
        mhc_base: torch.Tensor,
        grad_out: torch.Tensor,
    ):
        _head_compute_mix_bwd_partials_kernel.warmup(
            input_mix,
            mhc_scale,
            mhc_base,
            grad_out,
            self._workspace,
            grid=(8,),
            num_warps=16,
            num_stages=1,
            unit_flag=True,
        )
        _head_compute_mix_bwd_finalize_kernel.warmup(
            self._workspace,
            grid=(1,),
            num_warps=1,
            num_stages=1,
        )
        npu_graph = torch.npu.NPUGraph()
        with torch.npu.graph(npu_graph):
            _head_compute_mix_bwd_partials_kernel[(8,)](
                input_mix,
                mhc_scale,
                mhc_base,
                grad_out,
                self._workspace,
                num_warps=16,
                num_stages=1,
                unit_flag=True,
            )
            _head_compute_mix_bwd_finalize_kernel[(1,)](
                self._workspace,
                num_warps=1,
                num_stages=1,
            )

        def replay_or_recapture(
            current_input_mix: torch.Tensor,
            current_mhc_scale: torch.Tensor,
            current_mhc_base: torch.Tensor,
            current_grad_out: torch.Tensor,
            graph=npu_graph,
            captured_input_mix=input_mix,
            captured_mhc_scale=mhc_scale,
            captured_mhc_base=mhc_base,
            captured_grad_out=grad_out,
            grad_input_mix=self._grad_input_mix,
            grad_mhc_scale=self._grad_mhc_scale,
            grad_mhc_base=self._grad_mhc_base,
            recapture=self._capture_and_replay,
        ):
            if (
                current_input_mix is not captured_input_mix
                or current_mhc_scale is not captured_mhc_scale
                or current_mhc_base is not captured_mhc_base
                or current_grad_out is not captured_grad_out
            ):
                return recapture(
                    current_input_mix,
                    current_mhc_scale,
                    current_mhc_base,
                    current_grad_out,
                )
            graph.replay()
            return grad_input_mix, grad_mhc_scale, grad_mhc_base

        self.forward = replay_or_recapture
        return replay_or_recapture(input_mix, mhc_scale, mhc_base, grad_out)

    def forward(
        self,
        input_mix: torch.Tensor,
        mhc_scale: torch.Tensor,
        mhc_base: torch.Tensor,
        grad_out: torch.Tensor,
    ):
        return self._capture_and_replay(
            input_mix, mhc_scale, mhc_base, grad_out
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
