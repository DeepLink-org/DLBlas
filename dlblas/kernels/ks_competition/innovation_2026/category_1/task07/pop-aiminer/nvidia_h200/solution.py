import torch, torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_einsum_add_kernel(
    x_ptr, residual_ptr, post_layer_mix_ptr, comb_res_mix_ptr, out_ptr,
    n1, mm, h,
    stride_x_a, stride_x_b, stride_x_c,
    stride_res_a, stride_res_b, stride_res_m, stride_res_c,
    stride_plm_a, stride_plm_b, stride_plm_m,
    stride_comb_a, stride_comb_b, stride_comb_m, stride_comb_n,
    stride_out_a, stride_out_b, stride_out_n, stride_out_c,
    BLOCK_C: tl.constexpr, BLOCK_N: tl.constexpr
):
    # Program IDs
    pid_ab = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_n = tl.program_id(2)

    # Decode batch dims from flattened pid_ab
    ab0 = pid_ab // n1
    ab1 = pid_ab % n1

    # Tile offsets
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Bounds masks
    c_mask = offs_c < h
    n_mask = offs_n < mm

    # Vectorization / contiguity hints
    tl.multiple_of(offs_c, 8)
    tl.multiple_of(offs_n, BLOCK_N)
    tl.max_contiguous(offs_c, BLOCK_C)
    tl.max_contiguous(offs_n, BLOCK_N)

    # Base offsets per tensor
    x_base    = ab0 * stride_x_a    + ab1 * stride_x_b
    res_base  = ab0 * stride_res_a  + ab1 * stride_res_b
    plm_base  = ab0 * stride_plm_a  + ab1 * stride_plm_b
    comb_base = ab0 * stride_comb_a + ab1 * stride_comb_b
    out_base  = ab0 * stride_out_a  + ab1 * stride_out_b

    # Precompute base pointers for tiled dimensions
    x_ptr_c      = x_ptr + x_base + offs_c * stride_x_c
    plm_ptr_n    = post_layer_mix_ptr + plm_base + offs_n * stride_plm_m
    comb_ptr_n0  = comb_res_mix_ptr + comb_base + offs_n * stride_comb_n
    res_ptr_c0   = residual_ptr + res_base + offs_c * stride_res_c
    out_tile_ptr = out_ptr + out_base + offs_n[:, None] * stride_out_n + offs_c[None, :] * stride_out_c

    # Load x slice (bf16 -> f32)
    x_vec_bf16 = tl.load(x_ptr_c, mask=c_mask, other=0)
    x_vec = x_vec_bf16.to(tl.float32)

    # Load post_layer_mix slice (float32), length mm across n dimension; last dim is size 1
    plm_vec = tl.load(plm_ptr_n, mask=n_mask, other=0.0)

    # Initialize accumulator with outer product: plm_vec[:, None] * x_vec[None, :]
    out_f32 = tl.fma(plm_vec[:, None], x_vec[None, :], tl.zeros((BLOCK_N, BLOCK_C), dtype=tl.float32))

    # Accumulate term2 = sum_m comb[ab, m, n] * residual[ab, m, c]
    if mm == 4:
        # Fully-unrolled fast path to reduce loop overhead and improve ILP
        comb0 = tl.load(comb_ptr_n0 + 0 * stride_comb_m, mask=n_mask, other=0.0)
        comb1 = tl.load(comb_ptr_n0 + 1 * stride_comb_m, mask=n_mask, other=0.0)
        comb2 = tl.load(comb_ptr_n0 + 2 * stride_comb_m, mask=n_mask, other=0.0)
        comb3 = tl.load(comb_ptr_n0 + 3 * stride_comb_m, mask=n_mask, other=0.0)

        res0 = tl.load(res_ptr_c0 + 0 * stride_res_m, mask=c_mask, other=0).to(tl.float32)
        res1 = tl.load(res_ptr_c0 + 1 * stride_res_m, mask=c_mask, other=0).to(tl.float32)
        res2 = tl.load(res_ptr_c0 + 2 * stride_res_m, mask=c_mask, other=0).to(tl.float32)
        res3 = tl.load(res_ptr_c0 + 3 * stride_res_m, mask=c_mask, other=0).to(tl.float32)

        out_f32 = tl.fma(comb0[:, None], res0[None, :], out_f32)
        out_f32 = tl.fma(comb1[:, None], res1[None, :], out_f32)
        out_f32 = tl.fma(comb2[:, None], res2[None, :], out_f32)
        out_f32 = tl.fma(comb3[:, None], res3[None, :], out_f32)
    else:
        if mm > 0:
            # General path with pointer increments and software pipelining
            comb_ptr_m = comb_ptr_n0
            res_ptr_m = res_ptr_c0
            comb_prev = tl.load(comb_ptr_m, mask=n_mask, other=0.0)
            res_prev = tl.load(res_ptr_m, mask=c_mask, other=0).to(tl.float32)
            comb_ptr_m += stride_comb_m
            res_ptr_m += stride_res_m
            for _ in range(1, mm):
                out_f32 = tl.fma(comb_prev[:, None], res_prev[None, :], out_f32)
                comb_prev = tl.load(comb_ptr_m, mask=n_mask, other=0.0)
                res_prev  = tl.load(res_ptr_m, mask=c_mask, other=0).to(tl.float32)
                comb_ptr_m += stride_comb_m
                res_ptr_m += stride_res_m
            out_f32 = tl.fma(comb_prev[:, None], res_prev[None, :], out_f32)
        # If mm == 0, fused term only

    # Store result as bf16 with proper 2D mask
    mask_2d = n_mask[:, None] & c_mask[None, :]
    tl.store(out_tile_ptr, out_f32.to(tl.bfloat16), mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self): 
        super(ModelNew, self).__init__()
    def forward(self, x, residual, post_layer_mix, comb_res_mix):
        # Shapes
        n0, n1, h = x.shape
        mm = residual.shape[2]

        # Output tensor
        out = torch.empty((n0, n1, mm, h), dtype=torch.bfloat16, device=x.device)

        # Strides
        sx0, sx1, sx2 = x.stride()
        sr0, sr1, sr2, sr3 = residual.stride()
        sp0, sp1, sp2, _ = post_layer_mix.stride()
        sc0, sc1, sc2, sc3 = comb_res_mix.stride()
        so0, so1, so2, so3 = out.stride()

        # Launch grid: (batch=n0*n1, tiles over h, tiles over mm)
        def grid(meta):
            return (n0 * n1, triton.cdiv(h, meta['BLOCK_C']), triton.cdiv(mm, meta['BLOCK_N']))

        fused_einsum_add_kernel[grid](
            x, residual, post_layer_mix, comb_res_mix, out,
            n1, mm, h,
            sx0, sx1, sx2,
            sr0, sr1, sr2, sr3,
            sp0, sp1, sp2,
            sc0, sc1, sc2, sc3,
            so0, so1, so2, so3,
            BLOCK_C=128, BLOCK_N=4,
            num_warps=4, num_stages=2
        )
        return out

def get_inputs():
    n0,n1,h,mm=2,4096,1280,4
    return [torch.randn((n0,n1,h),dtype=torch.bfloat16,device="cuda"), torch.randn((n0,n1,mm,h),dtype=torch.bfloat16,device="cuda"),
            torch.randn((n0,n1,mm,1),dtype=torch.float32,device="cuda"), torch.randn((n0,n1,mm,mm),dtype=torch.float32,device="cuda")]
def get_init_inputs(): return []