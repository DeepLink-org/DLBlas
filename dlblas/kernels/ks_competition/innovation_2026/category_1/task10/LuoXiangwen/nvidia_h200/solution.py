import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mhc_backward_kernel(
    input_mix_ptr,
    mhc_scale_ptr,
    mhc_base_ptr,
    grad_out_ptr,
    grad_input_mix_ptr,
    grad_mhc_base_ptr,
    grad_mhc_scale_ptr,
    MULT: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    offs_m = tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, MULT)

    scale = tl.load(mhc_scale_ptr)
    base = tl.load(mhc_base_ptr + offs_c)

    in_ptrs = input_mix_ptr + offs_m[:, None] * MULT + offs_c[None, :]
    go_ptrs = grad_out_ptr + offs_m[:, None] * MULT + offs_c[None, :]

    inp = tl.load(in_ptrs)
    go = tl.load(go_ptrs)

    z = inp * scale + base[None, :]
    sig = 1.0 / (1.0 + tl.exp(-z))
    gz = go * sig * (1.0 - sig)
    gim = gz * scale

    tl.store(grad_input_mix_ptr + offs_m[:, None] * MULT + offs_c[None, :], gim)

    acc_base = tl.sum(gz, axis=0)
    acc_scale_c = tl.sum(gz * inp, axis=0)
    tl.store(grad_mhc_base_ptr + offs_c, acc_base)
    tl.store(grad_mhc_scale_ptr, tl.sum(acc_scale_c))


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_mix, mhc_scale, mhc_base, grad_out):
        n = input_mix.numel()
        mult = mhc_base.numel()
        block_m = n // mult

        gim = torch.empty_like(input_mix)
        gbase = torch.empty(mult, device=input_mix.device, dtype=torch.float32)
        gscale = torch.empty(1, device=input_mix.device, dtype=torch.float32)

        _mhc_backward_kernel[(1,)](
            input_mix, mhc_scale, mhc_base, grad_out,
            gim, gbase, gscale,
            MULT=mult, BLOCK_M=block_m,
            num_warps=4,
        )
        return gim, gscale, gbase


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
    model = ModelNew().cuda().eval()
    with torch.no_grad():
        out = model(*get_inputs())
    print([o.shape for o in out])
