import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def mhc_post_kernel(
    x_ptr, residual_ptr, plm_ptr, crm_ptr, output_ptr,
    N0, N1, H,
    x_s0, x_s1,
    res_s0, res_s1, res_s2,
    plm_s0, plm_s1,
    crm_s0, crm_s1, crm_s2,
    out_s0, out_s1, out_s2,
    BLOCK_C: tl.constexpr,
    MHC_MULT: tl.constexpr,
):
    ab = tl.program_id(0)
    c_id = tl.program_id(1)
    a = ab // N1
    b = ab % N1

    x_base = a * x_s0 + b * x_s1
    res_base = a * res_s0 + b * res_s1
    plm_base = a * plm_s0 + b * plm_s1
    crm_base = a * crm_s0 + b * crm_s1
    out_base = a * out_s0 + b * out_s1

    i_idx = tl.arange(0, MHC_MULT)
    m_idx = tl.arange(0, MHC_MULT)

    plm = tl.load(plm_ptr + plm_base + m_idx)

    c_offs = c_id * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < H

    x = tl.load(x_ptr + x_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)

    term2 = tl.zeros([MHC_MULT, BLOCK_C], dtype=tl.float32)
    for i in range(MHC_MULT):
        crm_i = tl.load(crm_ptr + crm_base + i * crm_s2 + m_idx)
        res_i = tl.load(residual_ptr + res_base + i * res_s2 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        term2 += crm_i[:, None] * res_i[None, :]

    out = x[None, :] * plm[:, None] + term2

    out_off = out_base + m_idx[:, None] * out_s2 + c_offs[None, :]
    tl.store(output_ptr + out_off, out.to(tl.bfloat16), mask=c_mask[None, :])


def mhc_post_triton(x, residual, post_layer_mix, comb_res_mix):
    x = x.contiguous()
    residual = residual.contiguous()
    post_layer_mix = post_layer_mix.contiguous()
    comb_res_mix = comb_res_mix.contiguous()
    n0, n1, h = x.shape
    mhc_mult = residual.shape[2]
    output = torch.empty((n0, n1, mhc_mult, h), dtype=torch.bfloat16, device=x.device)

    BLOCK_C = 512
    num_c_tiles = (h + BLOCK_C - 1) // BLOCK_C
    grid = (n0 * n1, num_c_tiles)

    mhc_post_kernel[grid](
        x, residual, post_layer_mix, comb_res_mix, output,
        n0, n1, h,
        x.stride(0), x.stride(1),
        residual.stride(0), residual.stride(1), residual.stride(2),
        post_layer_mix.stride(0), post_layer_mix.stride(1),
        comb_res_mix.stride(0), comb_res_mix.stride(1), comb_res_mix.stride(2),
        output.stride(0), output.stride(1), output.stride(2),
        BLOCK_C=BLOCK_C,
        MHC_MULT=mhc_mult,
        num_warps=2,
    )
    return output


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        return mhc_post_triton(x, residual, post_layer_mix, comb_res_mix)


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
    x = torch.randn((n0, n1, h), dtype=torch.bfloat16)
    residual = torch.randn((n0, n1, mhc_mult, h), dtype=torch.bfloat16)
    post_layer_mix = torch.randn((n0, n1, mhc_mult, 1), dtype=torch.float32)
    comb_res_mix = torch.randn((n0, n1, mhc_mult, mhc_mult), dtype=torch.float32)

    o_grad = torch.randn((n0, n1, mhc_mult, h), dtype=torch.bfloat16)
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
