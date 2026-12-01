import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mhc_post_fused_kernel(
    x_ptr,      # (B, H)           bf16, B = n0*n1
    res_ptr,    # (B, 4, H)        bf16
    post_ptr,   # (B, 4)           fp32
    comb_ptr,   # (B, 4, 4)        fp32
    out_ptr,    # (B, 4, H)        bf16
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    hk = tl.program_id(0)  # h-chunk index (fastest varying -> adjacent CTAs stream one batch)
    b = tl.program_id(1)   # flattened (n0, n1) index

    offs_c = hk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_c = offs_c < H

    res_base = res_ptr + b * (4 * H)
    out_base = out_ptr + b * (4 * H)
    comb_base = comb_ptr + b * 16
    post_base = post_ptr + b * 4

    # term1 components: x[c] * post[n]  (fp32, matching reference numerics)
    x = tl.load(x_ptr + b * H + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    p0 = tl.load(post_base + 0).to(tl.float32)
    p1 = tl.load(post_base + 1).to(tl.float32)
    p2 = tl.load(post_base + 2).to(tl.float32)
    p3 = tl.load(post_base + 3).to(tl.float32)

    # residual rows for this batch: each row loaded ONCE, reused 4x from registers
    r0 = tl.load(res_base + 0 * H + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    r1 = tl.load(res_base + 1 * H + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    r2 = tl.load(res_base + 2 * H + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    r3 = tl.load(res_base + 3 * H + offs_c, mask=mask_c, other=0.0).to(tl.float32)

    # mixing weights: comb[m, n] lives at comb_base + m*4 + n
    c00 = tl.load(comb_base + 0).to(tl.float32)
    c10 = tl.load(comb_base + 4).to(tl.float32)
    c20 = tl.load(comb_base + 8).to(tl.float32)
    c30 = tl.load(comb_base + 12).to(tl.float32)
    c01 = tl.load(comb_base + 1).to(tl.float32)
    c11 = tl.load(comb_base + 5).to(tl.float32)
    c21 = tl.load(comb_base + 9).to(tl.float32)
    c31 = tl.load(comb_base + 13).to(tl.float32)
    c02 = tl.load(comb_base + 2).to(tl.float32)
    c12 = tl.load(comb_base + 6).to(tl.float32)
    c22 = tl.load(comb_base + 10).to(tl.float32)
    c32 = tl.load(comb_base + 14).to(tl.float32)
    c03 = tl.load(comb_base + 3).to(tl.float32)
    c13 = tl.load(comb_base + 7).to(tl.float32)
    c23 = tl.load(comb_base + 11).to(tl.float32)
    c33 = tl.load(comb_base + 15).to(tl.float32)

    # out[n, c] = sum_m comb[m, n] * res[m, c] + post[n] * x[c]   (fp32 accumulate)
    o0 = c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3 + p0 * x
    o1 = c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3 + p1 * x
    o2 = c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3 + p2 * x
    o3 = c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3 + p3 * x

    tl.store(out_base + 0 * H + offs_c, o0.to(tl.bfloat16), mask=mask_c)
    tl.store(out_base + 1 * H + offs_c, o1.to(tl.bfloat16), mask=mask_c)
    tl.store(out_base + 2 * H + offs_c, o2.to(tl.bfloat16), mask=mask_c)
    tl.store(out_base + 3 * H + offs_c, o3.to(tl.bfloat16), mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        n0, n1, h = x.shape

        if (
            x.dim() == 3
            and residual.dim() == 4
            and post_layer_mix.dim() == 4
            and comb_res_mix.dim() == 4
            and residual.shape[2] == 4
            and post_layer_mix.shape[2] == 4
            and post_layer_mix.shape[3] == 1
            and comb_res_mix.shape[2] == 4
            and comb_res_mix.shape[3] == 4
            and x.is_contiguous()
            and residual.is_contiguous()
            and post_layer_mix.is_contiguous()
            and comb_res_mix.is_contiguous()
            and n0 * n1 * 4 * h < 2**31
        ):
            B = n0 * n1
            out = torch.empty((n0, n1, 4, h), dtype=torch.bfloat16, device=x.device)
            BLOCK_H = 256  # 1280 % 256 == 0 -> 5 full chunks, coalesced vector access
            grid = (triton.cdiv(h, BLOCK_H), B)
            _mhc_post_fused_kernel[grid](
                x, residual, post_layer_mix, comb_res_mix, out,
                H=h, BLOCK_H=BLOCK_H,
                num_warps=2,
            )
            return out

        # Generic fallback: identical semantics to the reference implementation.
        term2 = torch.einsum('abmn,abmc->abnc', comb_res_mix, residual.float())
        return (x.float().unsqueeze(-2) * post_layer_mix + term2).bfloat16()


n0=2
n1=4096
h=1280
mhc_mult=4

def generate_mhc_post_test_data(
    n0: int,
    n1: int,
    h: int,
    mhc_mult: int
):
    x = torch.randn((n0, n1, h), dtype=torch.bfloat16)
    residual = torch.randn((n0, n1, mhc_mult, h), dtype=torch.bfloat16)
    post_layer_mix = torch.randn((n0, n1, mhc_mult, 1), dtype=torch.float32)
    comb_res_mix = torch.randn((n0, n1, mhc_mult, mhc_mult), dtype=torch.float32)

    o_grad = torch.randn((n0, n1, mhc_mult, h), dtype=torch.bfloat16)
    return [x,residual,post_layer_mix,comb_res_mix,o_grad]

def get_inputs():
    x,residual,post_layer_mix,comb_res_mix,o_grad = generate_mhc_post_test_data(n0, n1, h, mhc_mult)
    return [x,residual,post_layer_mix,comb_res_mix]

def get_init_inputs():
    return []
