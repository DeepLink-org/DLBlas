import torch, torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def fused_sigmoid_backward_kernel(
    input_ptr,                # float32[B0*B1, M]
    grad_out_ptr,             # float32[B0*B1, M]
    mhc_scale_ptr,            # float32[1]
    mhc_base_ptr,             # float32[M]
    grad_input_ptr,           # float32[B0*B1, M]
    grad_mhc_scale_ptr,       # float32[1] (accumulator)
    grad_mhc_base_ptr,        # float32[M] (accumulator)
    N,                        # B0 * B1
    M,                        # mm
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    tl.multiple_of(offs_n, BLOCK_N)
    tl.multiple_of(offs_m, BLOCK_M)
    tl.max_contiguous(offs_n, BLOCK_N)
    tl.max_contiguous(offs_m, BLOCK_M)

    mask_n = offs_n < N
    mask_m = offs_m < M
    mask = mask_n[:, None] & mask_m[None, :]

    # Compute row-major pointers for flattened [N, M]
    base_row = offs_n[:, None] * M
    in_ptrs = input_ptr + base_row + offs_m[None, :]
    go_ptrs = grad_out_ptr + base_row + offs_m[None, :]
    gi_ptrs = grad_input_ptr + base_row + offs_m[None, :]

    # Load operands: stream activations/grads from L2, keep small base vector hot
    ms = tl.load(mhc_scale_ptr)  # scalar scale
    mb = tl.load(mhc_base_ptr + offs_m, mask=mask_m, other=0.0, cache_modifier=".ca")  # [BLOCK_M]
    x = tl.load(in_ptrs, mask=mask, other=0.0, cache_modifier=".cg")
    go = tl.load(go_ptrs, mask=mask, other=0.0, cache_modifier=".cg")

    # Forward: z = x * ms + mb; sigmoid(z)
    z = tl.fma(x, ms, mb[None, :])
    s = tl.sigmoid(z)

    # Backward components
    # ds = s - s*s, using FMA form for better scheduling: ds = fma(-s, s, s)
    ds = tl.fma(-s, s, s)
    gz = go * ds

    # grad_input_mix = grad_z * mhc_scale
    gin = gz * ms
    tl.store(gi_ptrs, gin, mask=mask, eviction_policy="evict_first")

    # grad_mhc_base = sum over N (per m tile)
    sum_base = tl.sum(gz, axis=0)  # [BLOCK_M]
    tl.atomic_add(grad_mhc_base_ptr + offs_m, sum_base, mask=mask_m)

    # grad_mhc_scale = sum over all (grad_z * input_mix) -> scalar
    contrib = gz * x  # [BLOCK_N, BLOCK_M]
    part_rows = tl.sum(contrib, axis=1)   # [BLOCK_N]
    part_scalar = tl.sum(part_rows, axis=0)  # scalar
    tl.atomic_add(grad_mhc_scale_ptr, part_scalar)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    def forward(self, input_mix, mhc_scale, mhc_base, grad_out):
        # Ensure contiguous tensors for simple pointer arithmetic
        x = input_mix.contiguous()
        go = grad_out.contiguous()
        base = mhc_base.contiguous()
        scale = mhc_scale.contiguous()

        B0, B1, M = x.shape
        N = B0 * B1

        # Allocate outputs
        grad_input = torch.empty_like(x)
        grad_mhc_base = torch.zeros_like(base)
        grad_mhc_scale = torch.zeros_like(scale)

        # Flatten first two dims for kernel
        x_flat = x.view(N, M)
        go_flat = go.view(N, M)
        grad_input_flat = grad_input.view(N, M)

        # Configure kernel launch - tune block sizes to minimize masked work on small M
        BLOCK_N = 256
        BLOCK_M = 4
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(M, BLOCK_M))

        fused_sigmoid_backward_kernel[grid](
            x_flat, go_flat, scale, base,
            grad_input_flat, grad_mhc_scale, grad_mhc_base,
            N, M,
            BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M,
            num_warps=4, num_stages=1
        )

        # Match reference return shapes
        return grad_input, grad_mhc_scale.view(1), grad_mhc_base.view(-1)

def get_inputs():
    b0, b1, mm = 2, 1024, 4
    input_mix = torch.randn(b0, b1, mm, device="cuda").to(torch.float32)
    mhc_scale = torch.randn(1, device="cuda").to(torch.float32)
    mhc_base = torch.randn(mm, device="cuda").to(torch.float32)
    grad_out = torch.randn(b0, b1, mm, device="cuda").to(torch.float32)
    return [input_mix, mhc_scale, mhc_base, grad_out]
def get_init_inputs(): return []