import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_sigmoid_backward_kernel(
    input_ptr,              # float32*, [N, M] flattened as row-major
    grad_out_ptr,           # float32*, [N, M] flattened as row-major
    mhc_scale_ptr,          # float32*, [1]
    mhc_base_ptr,           # float32*, [M]
    grad_input_ptr,         # float32*, [N, M] flattened as row-major (output)
    grad_mhc_scale_ptr,     # float32*, [1] (output, atomic add)
    grad_mhc_base_ptr,      # float32*, [M] (output, atomic add)
    N,                      # int32
    M,                      # int32
    BLOCK_N: tl.constexpr,  # tile size along N
    BLOCK_M: tl.constexpr   # tile size along M
):
    # Program IDs
    bn = tl.program_id(0)
    bm = tl.program_id(1)

    # Offsets
    n_offsets = bn * BLOCK_N + tl.arange(0, BLOCK_N)
    m_offsets = bm * BLOCK_M + tl.arange(0, BLOCK_M)

    # Hints for better vectorization/coalescing
    tl.multiple_of(n_offsets, BLOCK_N)
    tl.multiple_of(m_offsets, BLOCK_M)
    tl.max_contiguous(m_offsets, BLOCK_M)

    # Masks
    n_mask = n_offsets < N
    m_mask = m_offsets < M
    mask2d = n_mask[:, None] & m_mask[None, :]

    # Flattened indices for [N, M] row-major
    idx = n_offsets[:, None] * M + m_offsets[None, :]

    # Load invariants
    scale = tl.load(mhc_scale_ptr)
    base = tl.load(mhc_base_ptr + m_offsets, mask=m_mask, other=0.0)

    # Load input tiles
    x = tl.load(input_ptr + idx, mask=mask2d, other=0.0)
    go = tl.load(grad_out_ptr + idx, mask=mask2d, other=0.0)

    # Forward: z = x * scale + base
    z = x * scale + base[None, :]

    # Sigmoid
    s = 1.0 / (1.0 + tl.exp(-z))

    # Backward
    gz = go * s * (1.0 - s)     # grad wrt z
    gi = gz * scale             # grad wrt input_mix

    # Store grad_input_mix
    tl.store(grad_input_ptr + idx, gi, mask=mask2d)

    # Reduce for grad_mhc_base over N -> vector over M
    sum_gz_m = tl.sum(gz, axis=0)
    tl.atomic_add(grad_mhc_base_ptr + m_offsets, sum_gz_m, mask=m_mask)

    # Reduce for grad_mhc_scale: sum over N and M of (gz * x)
    sum_scale_vec = tl.sum(gz * x, axis=0)          # vector over M
    sum_scale_scalar = tl.sum(sum_scale_vec, axis=0)  # scalar
    tl.atomic_add(grad_mhc_scale_ptr, sum_scale_scalar)


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_mix, mhc_scale, mhc_base, grad_out):
        # Ensure dtype/device consistency
        device = input_mix.device
        dtype = input_mix.dtype

        # Shapes
        B0, B1, M = input_mix.shape
        N = B0 * B1

        # Flatten to [N, M] row-major for kernel
        x = input_mix.contiguous().view(N, M)
        go = grad_out.contiguous().view(N, M)
        scale = mhc_scale.contiguous()
        base = mhc_base.contiguous()

        # Outputs
        grad_input_mix = torch.empty_like(input_mix)
        gi_flat = grad_input_mix.view(N, M)
        grad_mhc_base = torch.zeros(M, device=device, dtype=dtype)
        grad_mhc_scale = torch.zeros(1, device=device, dtype=dtype)

        # Kernel launch configuration
        BLOCK_N = 128
        BLOCK_M = 64
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(M, BLOCK_M))

        fused_sigmoid_backward_kernel[grid](
            x, go, scale, base,
            gi_flat, grad_mhc_scale, grad_mhc_base,
            N, M,
            BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M,
            num_warps=4, num_stages=2
        )

        return grad_input_mix, grad_mhc_scale, grad_mhc_base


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
    init_inputs = get_init_inputs()
    model = Model(*init_inputs).cuda().eval()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    print(out.shape if not isinstance(out, (tuple, list)) else [o.shape for o in out])
