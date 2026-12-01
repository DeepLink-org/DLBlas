import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.runtime.driver import driver

@triton.jit
def head_compute_mix_bwd_kernel(
    input_mix_ptr,
    mhc_scale_ptr,
    mhc_base_ptr,
    grad_out_ptr,
    grad_input_mix_ptr,
    grad_mhc_scale_ptr,
    grad_mhc_base_ptr,
    MHC_MULT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)

    scale = tl.load(mhc_scale_ptr)

    mhc_idx = offs % MHC_MULT

    base = tl.load(mhc_base_ptr + mhc_idx)

    x = tl.load(input_mix_ptr + offs)
    go = tl.load(grad_out_ptr + offs)

    z = x * scale + base
    sig = tl.sigmoid(z)
    grad_z = go * sig * (1.0 - sig)

    tl.store(grad_input_mix_ptr + offs, grad_z * scale)

    grad_z_2d = tl.reshape(grad_z, (BLOCK_SIZE // MHC_MULT, MHC_MULT))
    grad_mhc_base = tl.sum(grad_z_2d, axis=0)
    tl.store(grad_mhc_base_ptr + tl.arange(0, MHC_MULT), grad_mhc_base)

    scale_grad = tl.sum(grad_z * x)
    tl.store(grad_mhc_scale_ptr, scale_grad)


class Model(nn.Module):

    def __init__(self):
        super(Model, self).__init__()
        self._compiled = None
        self._grad_input_mix = None
        self._grad_mhc_scale = None
        self._grad_mhc_base = None
        self._stream = None

    def forward(
        self,
        input_mix: torch.Tensor,
        mhc_scale: torch.Tensor,
        mhc_base: torch.Tensor,
        grad_out: torch.Tensor,
    ):
        if self._compiled is None:
            batch0, batch1, mhc_mult = input_mix.shape
            self._grad_input_mix = torch.empty_like(input_mix)
            self._grad_mhc_scale = torch.empty(1, dtype=input_mix.dtype, device=input_mix.device)
            self._grad_mhc_base = torch.empty(mhc_mult, dtype=input_mix.dtype, device=input_mix.device)
            head_compute_mix_bwd_kernel[(1,)](
                input_mix,
                mhc_scale,
                mhc_base,
                grad_out,
                self._grad_input_mix,
                self._grad_mhc_scale,
                self._grad_mhc_base,
                MHC_MULT=mhc_mult,
                BLOCK_SIZE=8192,
                num_warps=32,
            )
            dev = driver.active.get_current_device()
            stream = driver.active.get_current_stream(dev)
            compiled = list(head_compute_mix_bwd_kernel.cache[dev].values())[-1]
            self._run = compiled.run
            self._fn = compiled.function
            self._meta = compiled.packed_metadata
            self._stream = stream
            self._compiled = compiled
            return self._grad_input_mix, self._grad_mhc_scale, self._grad_mhc_base

        self._run(
            1, 1, 1, self._stream,
            self._fn, self._meta,
            None, None, None,
            input_mix, mhc_scale, mhc_base, grad_out,
            self._grad_input_mix, self._grad_mhc_scale, self._grad_mhc_base,
        )
        return self._grad_input_mix, self._grad_mhc_scale, self._grad_mhc_base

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

if __name__ == "__main__":
    torch.manual_seed(42)
    init_inputs = get_init_inputs()
    model = Model(*init_inputs).eval().cuda()
    inputs = get_inputs()
    inputs = [t.cuda() if torch.is_tensor(t) else t for t in inputs]
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)
