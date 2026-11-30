"""Fused MHC backward kernel in Triton - final optimized program.

Computes the manual backward of mhc_head_compute_mix:
  z = input_mix * mhc_scale + mhc_base
  sigmoid = sigmoid(z)
  grad_z = grad_out * sigmoid(z) * (1 - sigmoid(z))
  grad_input_mix = grad_z * mhc_scale
  grad_mhc_base = sum(grad_z, dim=(0,1))
  grad_mhc_scale = sum(grad_z * input_mix)

Optimizations:
  - Single fused Triton kernel replaces 7 PyTorch kernel launches
  - Element-interleaved 1D grid with block-level reductions
  - Tuned BLOCK_SIZE=512, num_warps=8 for H200
  - mhc_mult as constexpr for compile-time loop unrolling
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Reference model (for correctness validation) ----
class Model(nn.Module):
    """Reference PyTorch implementation."""

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_mix, mhc_scale, mhc_base, grad_out):
        z = input_mix * mhc_scale + mhc_base
        sigmoid = torch.sigmoid(z)
        grad_z = grad_out * sigmoid * (1 - sigmoid)
        grad_input_mix = grad_z * mhc_scale
        grad_mhc_base = grad_z.sum(dim=(0, 1), keepdim=True).view(-1)
        grad_mhc_scale = (grad_z * input_mix).sum(dim=(0, 1, 2), keepdim=True).view(1)
        return grad_input_mix, grad_mhc_scale, grad_mhc_base


# ---- Optimized Triton kernel ----
@triton.jit
def fused_mhc_backward_kernel(
    input_mix_ptr,
    mhc_scale_ptr,
    mhc_base_ptr,
    grad_out_ptr,
    grad_input_mix_ptr,
    grad_mhc_base_ptr,
    grad_mhc_scale_ptr,
    n_total,
    BLOCK_SIZE: tl.constexpr,
    MHC_MULT: tl.constexpr,
):
    """Fused MHC backward kernel with block-level reductions."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_total

    inp = tl.load(input_mix_ptr + offs, mask=mask, other=0.0)
    go = tl.load(grad_out_ptr + offs, mask=mask, other=0.0)
    scale = tl.load(mhc_scale_ptr)
    mhc_idx = offs % MHC_MULT
    base = tl.load(mhc_base_ptr + mhc_idx, mask=mask, other=0.0)

    z = inp * scale + base
    sig = tl.sigmoid(z)
    grad_z = go * sig * (1.0 - sig)
    grad_inp = grad_z * scale

    tl.store(grad_input_mix_ptr + offs, grad_inp, mask=mask)

    # Block-level reduction for grad_mhc_scale: sum(grad_z * inp)
    scale_contrib = tl.sum(tl.where(mask, grad_z * inp, 0.0), axis=0)
    tl.atomic_add(grad_mhc_scale_ptr, scale_contrib)

    # Block-level reduction per mhc bin for grad_mhc_base
    for j in tl.static_range(MHC_MULT):
        in_bin = mask & (mhc_idx == j)
        bin_sum = tl.sum(tl.where(in_bin, grad_z, 0.0), axis=0)
        tl.atomic_add(grad_mhc_base_ptr + j, bin_sum)


def mhc_backward_triton(
    input_mix: torch.Tensor,
    mhc_scale: torch.Tensor,
    mhc_base: torch.Tensor,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triton-based fused MHC backward.

    Args:
        input_mix: (n0, n1, mhc_mult) float32
        mhc_scale: (1,) float32
        mhc_base: (mhc_mult,) float32
        grad_out: (n0, n1, mhc_mult) float32

    Returns:
        grad_input_mix, grad_mhc_scale, grad_mhc_base
    """
    n0, n1, mhc_mult = input_mix.shape
    n_total = n0 * n1 * mhc_mult

    grad_input_mix = torch.empty_like(input_mix)
    grad_mhc_base = torch.zeros(mhc_mult, dtype=torch.float32, device=input_mix.device)
    grad_mhc_scale = torch.zeros(1, dtype=torch.float32, device=input_mix.device)

    BLOCK_SIZE = 512
    grid = (triton.cdiv(n_total, BLOCK_SIZE),)

    fused_mhc_backward_kernel[grid](
        input_mix,
        mhc_scale,
        mhc_base,
        grad_out,
        grad_input_mix,
        grad_mhc_base,
        grad_mhc_scale,
        n_total,
        BLOCK_SIZE=BLOCK_SIZE,
        MHC_MULT=mhc_mult,
        num_warps=8,
    )

    grad_mhc_base = grad_mhc_base.view(-1)
    grad_mhc_scale = grad_mhc_scale.view(1)

    return grad_input_mix, grad_mhc_scale, grad_mhc_base


# ---- Test inputs ----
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


# ---- Main: correctness check and benchmark ----
if __name__ == "__main__":
    import json
    import time

    device = "cuda"
    input_mix, mhc_scale, mhc_base, grad_out = [
        t.to(device) for t in get_inputs()
    ]

    # Correctness check
    ref_model = Model()
    with torch.no_grad():
        ref_gi, ref_gs, ref_gb = ref_model.forward(
            input_mix, mhc_scale, mhc_base, grad_out
        )
        tri_gi, tri_gs, tri_gb = mhc_backward_triton(
            input_mix, mhc_scale, mhc_base, grad_out
        )

    correct = True
    for name, ref, tri in [
        ("grad_input_mix", ref_gi, tri_gi),
        ("grad_mhc_scale", ref_gs, tri_gs),
        ("grad_mhc_base", ref_gb, tri_gb),
    ]:
        if not torch.allclose(ref, tri, atol=1e-5, rtol=1e-5):
            max_err = (ref - tri).abs().max().item()
            print(f"CORRECTNESS FAIL: {name} max_err={max_err:.2e}")
            correct = False

    print(f"CORRECTNESS: {'PASS' if correct else 'FAIL'}")

    # Benchmark
    warmup, reps = 200, 2000

    for _ in range(warmup):
        ref_model.forward(input_mix, mhc_scale, mhc_base, grad_out)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        ref_model.forward(input_mix, mhc_scale, mhc_base, grad_out)
    torch.cuda.synchronize()
    ref_latency = (time.perf_counter() - start) / reps * 1000

    for _ in range(warmup):
        mhc_backward_triton(input_mix, mhc_scale, mhc_base, grad_out)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        mhc_backward_triton(input_mix, mhc_scale, mhc_base, grad_out)
    torch.cuda.synchronize()
    tri_latency = (time.perf_counter() - start) / reps * 1000

    speedup = ref_latency / tri_latency
    compiled = True

    print(f"Ref latency: {ref_latency:.6f} ms")
    print(f"Triton latency: {tri_latency:.6f} ms")
    print(f"Speedup: {speedup:.4f}x")

    result = {
        "metrics": {
            "correctness": correct,
            "compiled": compiled,
            "speed_up": speedup,
        }
    }
    print(json.dumps(result))
