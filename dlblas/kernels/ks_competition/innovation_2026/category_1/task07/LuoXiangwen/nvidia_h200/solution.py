import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mhc_post_kernel(
    x_ptr,
    residual_ptr,
    post_ptr,
    comb_ptr,
    out_ptr,
    H,
    MHC: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """Fused MHC-post kernel.

    Computes, for every batch b and output row n / column c:
        out[b, n, c] = x[b, c] * post[b, n] + sum_m comb[b, m, n] * residual[b, m, c]
    cast to bf16.  One program handles one batch element (grid = B), looping over
    the column dimension in BLOCK_C-sized chunks so comb/post are loaded once.
    """
    pid_b = tl.program_id(0)
    offs_m = tl.arange(0, MHC)
    offs_n = tl.arange(0, MHC)

    # comb[b]: (MHC, MHC) f32, loaded once per batch
    C = tl.load(comb_ptr + pid_b * (MHC * MHC) + offs_m[:, None] * MHC + offs_n[None, :])
    # post[b]: (MHC,) f32
    P = tl.load(post_ptr + pid_b * MHC + offs_n)

    for start in range(0, H, BLOCK_C):
        offs_c = start + tl.arange(0, BLOCK_C)
        r_ptrs = residual_ptr + pid_b * (MHC * H) + offs_m[:, None] * H + offs_c[None, :]
        x_ptrs = x_ptr + pid_b * H + offs_c

        if NEED_MASK:
            mask_c = offs_c < H
            R = tl.load(r_ptrs, mask=mask_c[None, :], other=0.0)
            X = tl.load(x_ptrs, mask=mask_c, other=0.0)
        else:
            R = tl.load(r_ptrs)
            X = tl.load(x_ptrs)

        Rf = R.to(tl.float32)
        Xf = X.to(tl.float32)

        # term2[n, c] = sum_m comb[b, m, n] * residual[b, m, c]
        term2 = tl.sum(C[:, :, None] * Rf[:, None, :], axis=0)
        out = (Xf[None, :] * P[:, None] + term2).to(tl.bfloat16)

        out_ptrs = out_ptr + pid_b * (MHC * H) + offs_n[:, None] * H + offs_c[None, :]
        if NEED_MASK:
            tl.store(out_ptrs, out, mask=mask_c[None, :])
        else:
            tl.store(out_ptrs, out)


def mhc_post_forward(x, residual, post_layer_mix, comb_res_mix, BLOCK_C=256, num_warps=2):
    x = x.contiguous()
    residual = residual.contiguous()
    post_layer_mix = post_layer_mix.contiguous()
    comb_res_mix = comb_res_mix.contiguous()

    n0, n1, h = x.shape
    MHC = comb_res_mix.shape[-1]
    B = n0 * n1

    out = torch.empty((n0, n1, MHC, h), device=x.device, dtype=torch.bfloat16)
    need_mask = (h % BLOCK_C) != 0

    _mhc_post_kernel[(B,)](
        x, residual, post_layer_mix, comb_res_mix, out,
        h, MHC=MHC, BLOCK_C=BLOCK_C, NEED_MASK=need_mask,
        num_warps=num_warps, num_stages=1,
    )
    return out


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, residual, post_layer_mix, comb_res_mix):
        return mhc_post_forward(x, residual, post_layer_mix, comb_res_mix)


class ModelNew(Model):
    pass


n0 = 2
n1 = 4096
h = 1280
mhc_mult = 4


def get_inputs():
    x = torch.randn((n0, n1, h), dtype=torch.bfloat16, device="cuda")
    residual = torch.randn((n0, n1, mhc_mult, h), dtype=torch.bfloat16, device="cuda")
    post_layer_mix = torch.randn((n0, n1, mhc_mult, 1), dtype=torch.float32, device="cuda")
    comb_res_mix = torch.randn((n0, n1, mhc_mult, mhc_mult), dtype=torch.float32, device="cuda")
    return [x, residual, post_layer_mix, comb_res_mix]


def get_init_inputs():
    return []


if __name__ == "__main__":
    model = ModelNew().cuda().eval()
    with torch.no_grad():
        out = model(*get_inputs())
    print(out.shape)
