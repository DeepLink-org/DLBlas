import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mix_bwd_main_kernel(
    x_ptr,
    go_ptr,
    scale_ptr,
    base_ptr,
    gim_ptr,
    gbase_ptr,
    gpart_ptr,
    MHC: tl.constexpr,
    ROWS: tl.constexpr,
):
    # Elementwise grad_input_mix + two same-shape [MHC, ROWS] axis=1
    # reductions (gbase per-slot, gscale 4-partials).
    # XTriton cannot mix differently-shaped reductions in one kernel
    # (Legalize reduceNGroup consistency assertion), and a flat 8192-wide
    # fp32 tl.sum loses precision, so gscale is finished in a tiny 2nd kernel.
    slot = tl.arange(0, MHC)
    t = tl.arange(0, ROWS)
    offs2d = slot[:, None] + t[None, :] * MHC
    scale = tl.load(scale_ptr)
    base2 = tl.load(base_ptr + slot[:, None])
    x2 = tl.load(x_ptr + offs2d)
    go2 = tl.load(go_ptr + offs2d)
    z = x2 * scale + base2
    sig = tl.sigmoid(z)
    gz2 = go2 * sig * (1.0 - sig)
    tl.store(gim_ptr + offs2d, gz2 * scale)
    tl.store(gbase_ptr + slot, tl.sum(gz2, axis=1))
    tl.store(gpart_ptr + slot, tl.sum(gz2 * x2, axis=1))


@triton.jit
def _sum4_kernel(
    part_ptr,
    out_ptr,
    N: tl.constexpr,
):
    offs = tl.arange(0, N)
    v = tl.load(part_ptr + offs)
    tl.store(out_ptr, tl.sum(v, axis=0))


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_mix, mhc_scale, mhc_base, grad_out):
        batch0, batch1, mhc_mult = input_mix.shape
        rows = batch0 * batch1

        gim = torch.empty_like(input_mix)
        gbase = torch.empty(mhc_mult, dtype=torch.float32, device=input_mix.device)
        gpart = torch.empty(mhc_mult, dtype=torch.float32, device=input_mix.device)
        gscale = torch.empty(1, dtype=torch.float32, device=input_mix.device)

        _mix_bwd_main_kernel[(1,)](
            input_mix, grad_out, mhc_scale, mhc_base,
            gim, gbase, gpart,
            MHC=mhc_mult, ROWS=rows,
            num_warps=8,
            num_stages=1,
        )
        _sum4_kernel[(1,)](
            gpart, gscale,
            N=mhc_mult,
            num_warps=1,
            num_stages=1,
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
    torch.manual_seed(42)
    model = ModelNew().cuda().eval()
    with torch.no_grad():
        out = model(*get_inputs())
    print([o.shape for o in out])
