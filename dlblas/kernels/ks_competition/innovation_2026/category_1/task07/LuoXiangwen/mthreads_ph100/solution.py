import torch
import torch.nn as nn

import triton
import triton.language as tl


@triton.jit
def fused_einsum_postmul_kernel(
    x_ptr,                # (N0, N1, H) bfloat16
    residual_ptr,         # (N0, N1, MHC, H) bfloat16
    post_ptr,             # (N0, N1, MHC, 1) float32
    comb_ptr,             # (N0, N1, MHC, MHC) float32
    out_ptr,              # (N0, N1, MHC, H) bfloat16

    N0, N1, MHC, H,

    stride_x_a, stride_x_b, stride_x_h,
    stride_res_a, stride_res_b, stride_res_m, stride_res_h,
    stride_post_a, stride_post_b, stride_post_m, stride_post_one,
    stride_comb_a, stride_comb_b, stride_comb_m, stride_comb_n,
    stride_out_a, stride_out_b, stride_out_n, stride_out_h,

    BLOCK_C: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid0 = tl.program_id(0)  # covers (b, c-tile)
    pid1 = tl.program_id(1)  # covers a

    a = pid1
    num_cta_c = tl.cdiv(H, BLOCK_C)
    b = pid0 // num_cta_c
    c_block = pid0 % num_cta_c

    # Early exit for out-of-range a/b
    if (a >= N0) or (b >= N1):
        return

    # Indices within the tile
    n_idx = tl.arange(0, BLOCK_N)  # along MHC/N dimension
    c_idx = c_block * BLOCK_C + tl.arange(0, BLOCK_C)

    n_mask = n_idx < MHC
    c_mask = c_idx < H

    # Base offsets per (a, b)
    base_x = a * stride_x_a + b * stride_x_b
    base_res = a * stride_res_a + b * stride_res_b
    base_post = a * stride_post_a + b * stride_post_b
    base_comb = a * stride_comb_a + b * stride_comb_b
    base_out = a * stride_out_a + b * stride_out_b

    # Load x (bfloat16) -> float32, shape (BLOCK_C,)
    x_ptrs = x_ptr + base_x + c_idx * stride_x_h
    x_vec = tl.load(x_ptrs, mask=c_mask, other=0).to(tl.float32)

    # Load post_layer_mix (float32), shape (BLOCK_N,)
    post_ptrs = post_ptr + base_post + n_idx * stride_post_m  # last dim is size-1
    post_vec = tl.load(post_ptrs, mask=n_mask, other=0.0)

    # Build a small [BLOCK_M, BLOCK_N] tile of comb_res_mix and [BLOCK_M, BLOCK_C] tile of residual
    m_idx = tl.arange(0, BLOCK_M)
    m_mask = m_idx < MHC

    # comb_tile: [BLOCK_M, BLOCK_N], float32
    comb_ptrs = base_comb + m_idx[:, None] * stride_comb_m + n_idx[None, :] * stride_comb_n
    comb_tile = tl.load(comb_ptr + comb_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)

    # res_tile: [BLOCK_M, BLOCK_C], cast to float32
    res_ptrs = base_res + m_idx[:, None] * stride_res_m + c_idx[None, :] * stride_res_h
    res_tile = tl.load(residual_ptr + res_ptrs, mask=m_mask[:, None] & c_mask[None, :], other=0).to(tl.float32)

    # Compute acc = comb^T @ residual  -> [BLOCK_N, BLOCK_C]
    acc = tl.dot(tl.trans(comb_tile), res_tile)

    # Fused add: x.float().unsqueeze(-2) * post_layer_mix
    base_term = post_vec[:, None] * x_vec[None, :]

    out_f32 = acc + base_term

    # Store result as bfloat16
    out_ptrs = out_ptr + base_out + n_idx[:, None] * stride_out_n + c_idx[None, :] * stride_out_h
    tl.store(out_ptrs, out_f32.to(tl.bfloat16), mask=n_mask[:, None] & c_mask[None, :])


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, residual, post_layer_mix, comb_res_mix):
        # Shapes:
        # x:               (N0, N1, H)                bfloat16
        # residual:        (N0, N1, MHC, H)           bfloat16
        # post_layer_mix:  (N0, N1, MHC, 1)           float32
        # comb_res_mix:    (N0, N1, MHC, MHC)         float32
        N0, N1, H = x.shape
        MHC = residual.shape[2]
        assert residual.shape[:2] == (N0, N1)
        assert post_layer_mix.shape[:3] == (N0, N1, MHC)
        assert comb_res_mix.shape[:3] == (N0, N1, MHC)
        assert comb_res_mix.shape[3] == MHC

        # Allocate output
        out = torch.empty((N0, N1, MHC, H), device=x.device, dtype=torch.bfloat16)

        # Strides (in elements)
        stride_x_a, stride_x_b, stride_x_h = x.stride()
        stride_res_a, stride_res_b, stride_res_m, stride_res_h = residual.stride()
        stride_post_a, stride_post_b, stride_post_m, stride_post_one = post_layer_mix.stride()
        stride_comb_a, stride_comb_b, stride_comb_m, stride_comb_n = comb_res_mix.stride()
        stride_out_a, stride_out_b, stride_out_n, stride_out_h = out.stride()

        # Tiling parameters
        BLOCK_C = 128
        BLOCK_N = 4   # matches typical mhc_mult=4
        BLOCK_M = 4   # unroll along M dimension

        grid0 = N1 * triton.cdiv(H, BLOCK_C)
        grid1 = N0

        fused_einsum_postmul_kernel[(grid0, grid1)](
            x, residual, post_layer_mix, comb_res_mix, out,
            N0, N1, MHC, H,
            stride_x_a, stride_x_b, stride_x_h,
            stride_res_a, stride_res_b, stride_res_m, stride_res_h,
            stride_post_a, stride_post_b, stride_post_m, stride_post_one,
            stride_comb_a, stride_comb_b, stride_comb_m, stride_comb_n,
            stride_out_a, stride_out_b, stride_out_n, stride_out_h,
            BLOCK_C=BLOCK_C, BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M,
            num_warps=4, num_stages=2,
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
    device = "cuda"
    x = torch.randn((n0, n1, h), dtype=torch.bfloat16, device=device)
    residual = torch.randn((n0, n1, mhc_mult, h), dtype=torch.bfloat16, device=device)
    post_layer_mix = torch.randn((n0, n1, mhc_mult, 1), dtype=torch.float32, device=device)
    comb_res_mix = torch.randn((n0, n1, mhc_mult, mhc_mult), dtype=torch.float32, device=device)

    o_grad = torch.randn((n0, n1, mhc_mult, h), dtype=torch.bfloat16, device=device)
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
