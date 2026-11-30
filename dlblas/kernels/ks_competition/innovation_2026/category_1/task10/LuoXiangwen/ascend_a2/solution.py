import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_bwd_kernel(
    input_mix_ptr, mhc_scale_ptr, mhc_base_ptr, grad_out_ptr,
    grad_input_mix_ptr, grad_mhc_scale_ptr, grad_mhc_base_ptr,
    counter_ptr, partial_ptr,
    n_rows,
    ROWS: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    MHC_MULT: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, MHC_MULT)
    rows = pid * ROWS + tl.arange(0, ROWS)
    ptrs = rows[:, None] * MHC_MULT + cols[None, :]

    if HAS_TAIL:
        rmask = rows < n_rows
        mask = rmask[:, None]
        x = tl.load(input_mix_ptr + ptrs, mask=mask, other=0.0)
        go = tl.load(grad_out_ptr + ptrs, mask=mask, other=0.0)
    else:
        x = tl.load(input_mix_ptr + ptrs)
        go = tl.load(grad_out_ptr + ptrs)

    scale = tl.load(mhc_scale_ptr)
    base = tl.load(mhc_base_ptr + cols)

    sig = tl.sigmoid(x * scale + base[None, :])
    grad_z = go * sig * (1.0 - sig)

    if HAS_TAIL:
        tl.store(grad_input_mix_ptr + ptrs, grad_z * scale, mask=mask)
    else:
        tl.store(grad_input_mix_ptr + ptrs, grad_z * scale)

    tl.store(partial_ptr + pid, tl.sum(grad_z * x))
    tl.store(partial_ptr + NUM_BLOCKS + pid * MHC_MULT + cols, tl.sum(grad_z, axis=0))

    count = tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    if count == NUM_BLOCKS - 1:
        tl.store(counter_ptr, 0)
        r_offs = tl.arange(0, NUM_BLOCKS)
        tl.store(grad_mhc_scale_ptr, tl.sum(tl.load(partial_ptr + r_offs)))
        for c in tl.static_range(MHC_MULT):
            base_vals = tl.load(partial_ptr + NUM_BLOCKS + r_offs * MHC_MULT + c)
            tl.store(grad_mhc_base_ptr + c, tl.sum(base_vals))


class Model(nn.Module):

    def __init__(self):
        super(Model, self).__init__()
        self._bufs = None
        self._key = None

    def forward(self, input_mix, mhc_scale, mhc_base, grad_out):
        n = input_mix.numel()
        mhc_mult = mhc_base.shape[0]
        key = (n, mhc_mult)
        if self._bufs is None or self._key != key:
            rows = 256
            dev = input_mix.device
            num_blocks = (n + rows * mhc_mult - 1) // (rows * mhc_mult)
            grid = (num_blocks,)
            self._bufs = (
                torch.empty_like(input_mix),
                torch.empty(1, dtype=torch.float32, device=dev),
                torch.empty(mhc_mult, dtype=torch.float32, device=dev),
                torch.zeros(num_blocks * (mhc_mult + 1), dtype=torch.float32, device=dev),
                torch.zeros(1, dtype=torch.int32, device=dev),
                grid,
                rows,
                num_blocks,
                mhc_mult,
                n // mhc_mult,
            )
            self._key = key
        grad_input_mix, grad_mhc_scale, grad_mhc_base, partial, counter, grid, rows, nb, mm, n_rows = self._bufs
        fused_bwd_kernel[grid](
            input_mix, mhc_scale, mhc_base, grad_out,
            grad_input_mix, grad_mhc_scale, grad_mhc_base,
            counter, partial, n_rows,
            ROWS=rows,
            NUM_BLOCKS=nb,
            MHC_MULT=mm,
            HAS_TAIL=(n % (rows * mm) != 0),
            num_warps=1,
        )
        return grad_input_mix, grad_mhc_scale, grad_mhc_base


class ModelNew(Model):
    pass


batch0 = 2
batch1 = 1024
mhc_mult = 4

def get_inputs():
    input_mix = torch.randn(batch0, batch1, mhc_mult, dtype=torch.float32, device="npu")
    mhc_scale = torch.randn(1, dtype=torch.float32, device="npu")
    mhc_base = torch.randn(mhc_mult, dtype=torch.float32, device="npu")
    grad_out = torch.randn(batch0, batch1, mhc_mult, dtype=torch.float32, device="npu")

    return [input_mix, mhc_scale, mhc_base, grad_out]

def get_init_inputs():
    return []

if __name__ == "__main__":
    torch.manual_seed(42)
    init_inputs = get_init_inputs()
    model = Model(*init_inputs).eval().npu()
    inputs = get_inputs()
    inputs = [t.npu() if torch.is_tensor(t) else t for t in inputs]
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)
