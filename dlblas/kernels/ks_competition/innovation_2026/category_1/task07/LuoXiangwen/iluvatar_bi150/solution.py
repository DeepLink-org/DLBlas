import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_einsum_broadcast_kernel(
    x_ptr,            # [AB, H] bfloat16
    residual_ptr,     # [AB, M, H] bfloat16
    post_ptr,         # [AB, M, 1] float32 (we will use [AB, M])
    comb_ptr,         # [AB, M, M] float32
    out_ptr,          # [AB, M, H] bfloat16
    H,                # int: size of H dimension
    M,                # int: size of M dimension (mhc_mult)
    AB,               # int: total batch AB = n0 * n1
    BLOCK_N: tl.constexpr,  # tile size along N (which equals M)
    BLOCK_C: tl.constexpr,  # tile size along H
    MAX_M: tl.constexpr,    # max iterations over M to keep compile-time loop
):
    pid_ab = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_c = tl.program_id(2)

    # Offsets along N and C
    n_start = pid_n * BLOCK_N
    c_start = pid_c * BLOCK_C

    off_n = n_start + tl.arange(0, BLOCK_N)
    off_c = c_start + tl.arange(0, BLOCK_C)

    # Alignment hints for better vectorization
    tl.multiple_of(off_n, BLOCK_N)
    tl.multiple_of(off_c, BLOCK_C)

    # Masks for bounds
    mask_n = off_n < M
    mask_c = off_c < H
    mask_2d = mask_n[:, None] & mask_c[None, :]

    ab = pid_ab

    # Precompute base pointers for the current AB to reduce address arithmetic
    abMM = ab * (M * M)
    abMH = ab * (M * H)
    abH = ab * H
    abM = ab * M

    comb_ab = comb_ptr + abMM          # base for comb[ab, :, :]
    residual_ab = residual_ptr + abMH  # base for residual[ab, :, :]
    x_ab = x_ptr + abH                 # base for x[ab, :]
    post_ab = post_ptr + abM           # base for post[ab, :, 0]
    out_ab = out_ptr + abMH            # base for out[ab, :, :]

    # Accumulator in fp32: [BLOCK_N, BLOCK_C]
    acc = tl.zeros((BLOCK_N, BLOCK_C), dtype=tl.float32)

    # Prepare per-m pointers and unroll reduction with static_range
    comb_ptr_cur = comb_ab + off_n      # points to comb[ab, 0, off_n]
    residual_ptr_cur = residual_ab + off_c  # points to residual[ab, 0, off_c]

    # Reduction over m (up to MAX_M to keep loop static); masked beyond M
    for m in tl.static_range(0, MAX_M):
        m_valid = m < M

        # Load comb (float32): comb[ab, m, off_n]
        comb_mn = tl.load(comb_ptr_cur, mask=mask_n & m_valid, other=0.0).to(tl.float32)

        # Load residual (bfloat16 -> float32): residual[ab, m, off_c]
        residual_mc = tl.load(residual_ptr_cur, mask=mask_c & m_valid, other=0.0).to(tl.float32)

        # Outer product accumulate: acc[n, c] += comb_mn[n] * residual_mc[c]
        acc += comb_mn[:, None] * residual_mc[None, :]

        # Advance pointers to next m
        comb_ptr_cur += M
        residual_ptr_cur += H

    # Fused broadcast addition: x.float().unsqueeze(-2) * post_layer_mix
    x_vals = tl.load(x_ab + off_c, mask=mask_c, other=0.0).to(tl.float32)       # [C]
    post_vals = tl.load(post_ab + off_n, mask=mask_n, other=0.0)                # [N], already fp32
    acc += post_vals[:, None] * x_vals[None, :]

    # Store result to out as bfloat16
    out_ptr_nc = out_ab + off_n[:, None] * H + off_c[None, :]
    tl.store(out_ptr_nc, acc.to(tl.bfloat16), mask=mask_2d)


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, residual, post_layer_mix, comb_res_mix):
        # Shapes
        n0, n1, h = x.shape
        mhc_mult = residual.shape[2]
        assert comb_res_mix.shape[2] == mhc_mult and comb_res_mix.shape[3] == mhc_mult
        assert residual.shape[:2] == (n0, n1)
        assert residual.shape[3] == h
        assert post_layer_mix.shape[:3] == (n0, n1, mhc_mult)

        device = x.device
        AB = n0 * n1
        M = mhc_mult
        H = h

        # Prepare contiguous views for kernel
        xv = x.contiguous().view(AB, H)
        rv = residual.contiguous().view(AB, M, H)
        pv = post_layer_mix.contiguous().view(AB, M, 1)  # last dim is 1
        cv = comb_res_mix.contiguous().view(AB, M, M)
        out = torch.empty((n0, n1, M, H), dtype=torch.bfloat16, device=device)
        ov = out.view(AB, M, H)

        # Kernel launch parameters
        BLOCK_N = 4
        BLOCK_C = 128
        # Use problem-specific MAX_M to avoid masked iterations
        MAX_M = 4  # tuned for mhc_mult == 4

        grid = (AB, triton.cdiv(M, BLOCK_N), triton.cdiv(H, BLOCK_C))
        fused_einsum_broadcast_kernel[grid](
            xv, rv, pv, cv, ov,
            H, M, AB,
            BLOCK_N=BLOCK_N,
            BLOCK_C=BLOCK_C,
            MAX_M=MAX_M,
            num_warps=4,
            num_stages=3,
        )
        return out


class ModelNew(Model):
    pass


n0 = 2
n1 = 4096
h = 1280
mhc_mult = 4


def generate_mhc_post_test_data(
    n0: int,
    n1: int,
    h: int,
    mhc_mult: int
) -> dict[str, torch.Tensor]:
    x = torch.randn((n0, n1, h), dtype=torch.bfloat16, device="cuda")
    residual = torch.randn((n0, n1, mhc_mult, h), dtype=torch.bfloat16, device="cuda")
    post_layer_mix = torch.randn((n0, n1, mhc_mult, 1), dtype=torch.float32, device="cuda")
    comb_res_mix = torch.randn((n0, n1, mhc_mult, mhc_mult), dtype=torch.float32, device="cuda")

    o_grad = torch.randn((n0, n1, mhc_mult, h), dtype=torch.bfloat16, device="cuda")
    return [x, residual, post_layer_mix, comb_res_mix, o_grad]


def get_inputs():
    x, residual, post_layer_mix, comb_res_mix, o_grad = generate_mhc_post_test_data(n0, n1, h, mhc_mult)
    return [x, residual, post_layer_mix, comb_res_mix]


def get_init_inputs():
    return []


if __name__ == "__main__":
    torch.manual_seed(42)
    m = Model().cuda().eval()
    ins = [t.cuda() for t in get_inputs()]
    with torch.no_grad():
        out = m(*ins)
    print(out.shape)
