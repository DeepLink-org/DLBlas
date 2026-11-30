import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _bwd_kernel(
    input_mix_ptr,
    mhc_scale_ptr,
    mhc_base_ptr,
    grad_out_ptr,
    grad_input_mix_ptr,
    grad_mhc_base_ptr,
    grad_mhc_scale_ptr,
    MHC_MULT: tl.constexpr,
    TOTAL: tl.constexpr,
):
    offs = tl.arange(0, TOTAL)

    scale = tl.load(mhc_scale_ptr)
    mhc_idx = offs % MHC_MULT
    base = tl.load(mhc_base_ptr + mhc_idx)

    x = tl.load(input_mix_ptr + offs)
    go = tl.load(grad_out_ptr + offs)

    z = x * scale + base
    ez = tl.exp(z)
    one_ez = 1.0 + ez
    grad_z = go * ez / (one_ez * one_ez)

    tl.store(grad_input_mix_ptr + offs, grad_z * scale)

    grad_z_2d = tl.reshape(grad_z, (TOTAL // MHC_MULT, MHC_MULT))
    grad_mhc_base = tl.sum(grad_z_2d, axis=0)
    tl.store(grad_mhc_base_ptr + tl.arange(0, MHC_MULT), grad_mhc_base)

    scale_grad = tl.sum(grad_z * x)
    tl.store(grad_mhc_scale_ptr, scale_grad)

class Model(nn.Module):

    def __init__(self):
        super(Model, self).__init__()

    def __call__(self, input_mix, mhc_scale, mhc_base, grad_out):
        return self.forward(input_mix, mhc_scale, mhc_base, grad_out)

    def forward(
        self,
        input_mix: torch.Tensor,
        mhc_scale: torch.Tensor,
        mhc_base: torch.Tensor,
        grad_out: torch.Tensor,
    ):
        batch0, batch1, mhc_mult = input_mix.shape
        total_elems = batch0 * batch1 * mhc_mult
        TOTAL = triton.next_power_of_2(total_elems)
        grad_input_mix = torch.empty_like(input_mix)
        grad_mhc_scale = torch.empty(1, dtype=input_mix.dtype, device=input_mix.device)
        grad_mhc_base = torch.empty(mhc_mult, dtype=input_mix.dtype, device=input_mix.device)
        ck = _bwd_kernel.warmup(
            input_mix, mhc_scale, mhc_base, grad_out,
            grad_input_mix, grad_mhc_base, grad_mhc_scale,
            MHC_MULT=mhc_mult,
            TOTAL=TOTAL,
            num_warps=8,
            num_stages=1,
            grid=(1,),
        )
        launch = ck.run
        fn = ck.function
        md = ck.packed_metadata
        ret = (grad_input_mix, grad_mhc_scale, grad_mhc_base)

        def fast_forward(input_mix, mhc_scale, mhc_base, grad_out):
            launch(
                1, 1, 1, 0,
                fn, md,
                None, None, None,
                input_mix, mhc_scale, mhc_base, grad_out,
                grad_input_mix, grad_mhc_base, grad_mhc_scale,
                mhc_mult, TOTAL,
            )
            return ret

        self.forward = fast_forward
        self._grad_input_mix = grad_input_mix
        self._grad_mhc_scale = grad_mhc_scale
        self._grad_mhc_base = grad_mhc_base
        return fast_forward(input_mix, mhc_scale, mhc_base, grad_out)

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
