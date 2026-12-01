import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def mhc_post_kernel(
    x_ptr, residual_ptr, post_ptr, comb_ptr, out_ptr,
    B, H,
    stride_x_b,
    stride_r_b, stride_r_m,
    stride_p_b, stride_p_m,
    stride_c_b, stride_c_m, stride_c_n,
    stride_o_b, stride_o_m,
    BLOCK_C: tl.constexpr,
    M: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)

    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < H
    m_idx = tl.arange(0, M)

    # x[b, c]
    x = tl.load(x_ptr + pid_b * stride_x_b + c_offs, mask=c_mask, other=0.0).to(tl.float32)

    # post[b, m]
    post = tl.load(post_ptr + pid_b * stride_p_b + m_idx * stride_p_m).to(tl.float32)

    # residual[b, m, c] -> four row loads (M == 4)
    r_base = residual_ptr + pid_b * stride_r_b
    r0 = tl.load(r_base + 0 * stride_r_m + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    r1 = tl.load(r_base + 1 * stride_r_m + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    r2 = tl.load(r_base + 2 * stride_r_m + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    r3 = tl.load(r_base + 3 * stride_r_m + c_offs, mask=c_mask, other=0.0).to(tl.float32)

    # comb[b, m, n] -> four row loads over n (M == 4)
    c_base = comb_ptr + pid_b * stride_c_b
    c0 = tl.load(c_base + 0 * stride_c_m + m_idx * stride_c_n).to(tl.float32)
    c1 = tl.load(c_base + 1 * stride_c_m + m_idx * stride_c_n).to(tl.float32)
    c2 = tl.load(c_base + 2 * stride_c_m + m_idx * stride_c_n).to(tl.float32)
    c3 = tl.load(c_base + 3 * stride_c_m + m_idx * stride_c_n).to(tl.float32)

    # term2[n, c] = sum_m comb[m, n] * residual[m, c]
    term2 = (
        c0[:, None] * r0[None, :]
        + c1[:, None] * r1[None, :]
        + c2[:, None] * r2[None, :]
        + c3[:, None] * r3[None, :]
    )

    # out[n, c] = x[c] * post[n] + term2[n, c]
    out = x[None, :] * post[:, None] + term2

    o_offs = pid_b * stride_o_b + m_idx[:, None] * stride_o_m + c_offs[None, :]
    tl.store(out_ptr + o_offs, out.to(tl.bfloat16), mask=c_mask[None, :])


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
        n0, n1, H = x.shape
        M = comb_res_mix.shape[2]
        assert M == 4, "kernel is specialized for mhc_mult == 4"
        B = n0 * n1

        xf = x.reshape(B, H)
        rf = residual.reshape(B, M, H)
        pf = post_layer_mix.reshape(B, M)
        cf = comb_res_mix.reshape(B, M, M)

        out = torch.empty((B, M, H), device=x.device, dtype=torch.bfloat16)

        BLOCK_C = 128
        grid = (triton.cdiv(H, BLOCK_C), B)
        mhc_post_kernel[grid](
            xf, rf, pf, cf, out,
            B, H,
            H,
            M * H, H,
            M, 1,
            M * M, M, 1,
            M * H, H,
            BLOCK_C=BLOCK_C, M=M,
            num_warps=1,
        )
        return out.reshape(n0, n1, M, H)


n0 = 2
n1 = 4096
h = 1280
mhc_mult = 4




def get_inputs():
    x, residual, post_layer_mix, comb_res_mix, o_grad = generate_mhc_post_test_data(n0, n1, h, mhc_mult)
    return [x, residual, post_layer_mix, comb_res_mix]


def get_init_inputs():
    return []


# ---- 以下输入定义取自官方 reference（打包时自动对齐）----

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
