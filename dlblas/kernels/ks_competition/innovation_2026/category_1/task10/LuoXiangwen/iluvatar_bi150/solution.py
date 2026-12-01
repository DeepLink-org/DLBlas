import torch
import torch.nn as nn

import triton
import triton.language as tl


@triton.jit
def _fused_sigmoid_backward_kernel(
    input_ptr,           # float* [M, K]
    mhc_scale_ptr,       # float* [1]
    mhc_base_ptr,        # float* [K]
    grad_out_ptr,        # float* [M, K]
    grad_input_ptr,      # float* [M, K]
    grad_scale_ptr,      # float* [1]
    grad_base_ptr,       # float* [K]
    M, K,
    stride_in_m, stride_in_k,
    stride_go_m, stride_go_k,
    stride_gi_m, stride_gi_k,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_k = offs_k < K
    mask = mask_m[:, None] & mask_k[None, :]

    in_ptrs = input_ptr + offs_m[:, None] * stride_in_m + offs_k[None, :] * stride_in_k
    go_ptrs = grad_out_ptr + offs_m[:, None] * stride_go_m + offs_k[None, :] * stride_go_k
    gi_ptrs = grad_input_ptr + offs_m[:, None] * stride_gi_m + offs_k[None, :] * stride_gi_k

    x = tl.load(in_ptrs, mask=mask, other=0.0)
    gout = tl.load(go_ptrs, mask=mask, other=0.0)

    s = tl.load(mhc_scale_ptr)  # scalar
    b_k = tl.load(mhc_base_ptr + offs_k, mask=mask_k, other=0.0)

    # z = x * s + b_k, prefer FMA for better precision/perf
    z = tl.fma(x, s, b_k[None, :])

    # sigmoid and its derivative
    sig = 1.0 / (1.0 + tl.exp(-z))
    ds = sig * (1.0 - sig)

    # grad wrt z
    gz = gout * ds

    # grad_input_mix
    gi = gz * s
    tl.store(gi_ptrs, gi, mask=mask)

    # grad_mhc_base: sum over M (batch dims) per K
    gb = tl.sum(gz, axis=0)  # shape [BLOCK_K]
    tl.atomic_add(grad_base_ptr + offs_k, gb, mask=mask_k)

    # grad_mhc_scale: sum over all (gz * x)
    gscale_tile = tl.sum(tl.sum(gz * x, axis=0), axis=0)  # scalar
    tl.atomic_add(grad_scale_ptr, gscale_tile)


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input_mix, mhc_scale, mhc_base, grad_out):
        # Shapes
        b0, b1, k = input_mix.shape
        M = b0 * b1
        K = k

        # Flatten first two dims for coalesced access
        x2d = input_mix.reshape(M, K).contiguous()
        go2d = grad_out.reshape(M, K).contiguous()
        gi2d = torch.empty_like(x2d)

        grad_mhc_scale = torch.zeros((1,), device=input_mix.device, dtype=input_mix.dtype)
        grad_mhc_base = torch.zeros((K,), device=input_mix.device, dtype=input_mix.dtype)

        # Heuristic kernel configuration tuning by K
        if K <= 4:
            BLOCK_M, BLOCK_K, NUM_WARPS = 256, 4, 4
        elif K <= 8:
            BLOCK_M, BLOCK_K, NUM_WARPS = 256, 8, 4
        elif K <= 32:
            BLOCK_M, BLOCK_K, NUM_WARPS = 256, 32, 4
        elif K <= 64:
            BLOCK_M, BLOCK_K, NUM_WARPS = 128, 64, 4
        else:
            BLOCK_M, BLOCK_K, NUM_WARPS = 64, 128, 8

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))

        _fused_sigmoid_backward_kernel[grid](
            x2d, mhc_scale, mhc_base, go2d,
            gi2d, grad_mhc_scale, grad_mhc_base,
            M, K,
            x2d.stride(0), x2d.stride(1),
            go2d.stride(0), go2d.stride(1),
            gi2d.stride(0), gi2d.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
            num_warps=NUM_WARPS, num_stages=2,
        )

        grad_input_mix = gi2d.view(b0, b1, k)
        return grad_input_mix, grad_mhc_scale.view(1), grad_mhc_base.view(-1)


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
