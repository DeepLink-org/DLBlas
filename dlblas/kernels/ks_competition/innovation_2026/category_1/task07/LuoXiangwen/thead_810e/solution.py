import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mhc_post_kernel(
    x_ptr, residual_ptr, post_layer_mix_ptr, comb_res_mix_ptr, out_ptr,
    n0, n1, h, mhc_mult,
    stride_x_n0, stride_x_n1,
    stride_r_n0, stride_r_n1, stride_r_m,
    stride_p_n0, stride_p_n1, stride_p_m,
    stride_c_n0, stride_c_n1, stride_c_m, stride_c_n,
    stride_o_n0, stride_o_n1, stride_o_m,
    BLOCK_N: tl.constexpr,
):
    pid_batch = tl.program_id(0)
    a = pid_batch // n1
    b = pid_batch % n1

    c_offs = tl.arange(0, BLOCK_N) + tl.program_id(1) * BLOCK_N
    c_mask = c_offs < h

    x_base = x_ptr + a * stride_x_n0 + b * stride_x_n1
    r_base = residual_ptr + a * stride_r_n0 + b * stride_r_n1
    p_base = post_layer_mix_ptr + a * stride_p_n0 + b * stride_p_n1
    c_base = comb_res_mix_ptr + a * stride_c_n0 + b * stride_c_n1
    o_base = out_ptr + a * stride_o_n0 + b * stride_o_n1

    x_vals = tl.load(x_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)

    r0 = tl.load(r_base + 0 * stride_r_m + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    r1 = tl.load(r_base + 1 * stride_r_m + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    r2 = tl.load(r_base + 2 * stride_r_m + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    r3 = tl.load(r_base + 3 * stride_r_m + c_offs, mask=c_mask, other=0.0).to(tl.float32)

    p0 = tl.load(p_base + 0 * stride_p_m).to(tl.float32)
    cm00 = tl.load(c_base + 0 * stride_c_m + 0 * stride_c_n).to(tl.float32)
    cm01 = tl.load(c_base + 1 * stride_c_m + 0 * stride_c_n).to(tl.float32)
    cm02 = tl.load(c_base + 2 * stride_c_m + 0 * stride_c_n).to(tl.float32)
    cm03 = tl.load(c_base + 3 * stride_c_m + 0 * stride_c_n).to(tl.float32)
    acc0 = x_vals * p0 + cm00 * r0 + cm01 * r1 + cm02 * r2 + cm03 * r3
    tl.store(o_base + 0 * stride_o_m + c_offs, acc0.to(tl.bfloat16), mask=c_mask)

    p1 = tl.load(p_base + 1 * stride_p_m).to(tl.float32)
    cm10 = tl.load(c_base + 0 * stride_c_m + 1 * stride_c_n).to(tl.float32)
    cm11 = tl.load(c_base + 1 * stride_c_m + 1 * stride_c_n).to(tl.float32)
    cm12 = tl.load(c_base + 2 * stride_c_m + 1 * stride_c_n).to(tl.float32)
    cm13 = tl.load(c_base + 3 * stride_c_m + 1 * stride_c_n).to(tl.float32)
    acc1 = x_vals * p1 + cm10 * r0 + cm11 * r1 + cm12 * r2 + cm13 * r3
    tl.store(o_base + 1 * stride_o_m + c_offs, acc1.to(tl.bfloat16), mask=c_mask)

    p2 = tl.load(p_base + 2 * stride_p_m).to(tl.float32)
    cm20 = tl.load(c_base + 0 * stride_c_m + 2 * stride_c_n).to(tl.float32)
    cm21 = tl.load(c_base + 1 * stride_c_m + 2 * stride_c_n).to(tl.float32)
    cm22 = tl.load(c_base + 2 * stride_c_m + 2 * stride_c_n).to(tl.float32)
    cm23 = tl.load(c_base + 3 * stride_c_m + 2 * stride_c_n).to(tl.float32)
    acc2 = x_vals * p2 + cm20 * r0 + cm21 * r1 + cm22 * r2 + cm23 * r3
    tl.store(o_base + 2 * stride_o_m + c_offs, acc2.to(tl.bfloat16), mask=c_mask)

    p3 = tl.load(p_base + 3 * stride_p_m).to(tl.float32)
    cm30 = tl.load(c_base + 0 * stride_c_m + 3 * stride_c_n).to(tl.float32)
    cm31 = tl.load(c_base + 1 * stride_c_m + 3 * stride_c_n).to(tl.float32)
    cm32 = tl.load(c_base + 2 * stride_c_m + 3 * stride_c_n).to(tl.float32)
    cm33 = tl.load(c_base + 3 * stride_c_m + 3 * stride_c_n).to(tl.float32)
    acc3 = x_vals * p3 + cm30 * r0 + cm31 * r1 + cm32 * r2 + cm33 * r3
    tl.store(o_base + 3 * stride_o_m + c_offs, acc3.to(tl.bfloat16), mask=c_mask)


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
        n0, n1, h = x.shape
        mhc_mult = residual.shape[2]
        out = torch.empty((n0, n1, mhc_mult, h), dtype=torch.bfloat16, device=x.device)
        BLOCK_N = 512
        grid = (n0 * n1, triton.cdiv(h, BLOCK_N))
        _fused_mhc_post_kernel[grid](
            x, residual, post_layer_mix, comb_res_mix, out,
            n0, n1, h, mhc_mult,
            x.stride(0), x.stride(1),
            residual.stride(0), residual.stride(1), residual.stride(2),
            post_layer_mix.stride(0), post_layer_mix.stride(1), post_layer_mix.stride(2),
            comb_res_mix.stride(0), comb_res_mix.stride(1), comb_res_mix.stride(2), comb_res_mix.stride(3),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=2,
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
    ins = [t.cuda() if torch.is_tensor(t) else t for t in get_inputs()]
    with torch.no_grad():
        out = m(*ins)
    print(out.shape)
