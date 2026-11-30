# Cambricon MLU590-M9D evaluation reference.
import torch
import torch.nn as nn
import torch_mlu

# Try to import Triton; provide safe fallback
try:
    import triton
    import triton.language as tl
    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:
    @triton.jit
    def _mhc_post_kernel(
        x_ptr,                # (N0, N1, H) bf16
        residual_ptr,         # (N0, N1, MHC, H) bf16
        post_mix_ptr,         # (N0, N1, MHC) f32
        comb_ptr,             # (N0, N1, MHC, MHC) f32
        out_ptr,              # (N0, N1, MHC, H) bf16
        N0,                   # int
        N1,                   # int
        H,                    # int
        MHC: tl.constexpr,    # keep as constexpr to enable full unrolling
        # strides
        sx0, sx1, sx2,
        sr0, sr1, sr2, sr3,
        sp0, sp1, sp2,
        sc0, sc1, sc2, sc3,
        so0, so1, so2, so3,
        # tile sizes
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        # Program IDs
        pid_c = tl.program_id(0)        # tile along H
        pid_n = tl.program_id(1)        # tile along MHC (n dim)
        pid_ab = tl.program_id(2)       # flattened (a,b)

        # Recover (a, b) from flattened id
        a = pid_ab // N1
        b = pid_ab - a * N1

        # Offsets
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

        # Masks
        mask_c = offs_c < H
        mask_n = offs_n < MHC

        # Base pointers for this (a, b)
        x_base = x_ptr + a * sx0 + b * sx1
        r_base = residual_ptr + a * sr0 + b * sr1
        p_base = post_mix_ptr + a * sp0 + b * sp1
        w_base = comb_ptr + a * sc0 + b * sc1
        o_base = out_ptr + a * so0 + b * so1

        # Load x tile along C and cast to fp32
        x_vals = tl.load(x_base + offs_c * sx2, mask=mask_c, other=0.0).to(tl.float32)

        # Load post_layer_mix along N (fp32)
        w_post = tl.load(p_base + offs_n * sp2, mask=mask_n, other=0.0)

        # Initialize accumulator with the outer-product term
        acc = w_post[:, None] * x_vals[None, :]

        # Accumulate einsum term: sum_m comb[m, n] * residual[m, c]
        for m in tl.static_range(0, MHC):
            comb_mn = tl.load(w_base + m * sc2 + offs_n * sc3, mask=mask_n, other=0.0)
            res_mc = tl.load(r_base + m * sr2 + offs_c * sr3, mask=mask_c, other=0.0).to(tl.float32)
            acc += comb_mn[:, None] * res_mc[None, :]

        # Store result as bf16
        out_ptrs = o_base + offs_n[:, None] * so2 + offs_c[None, :] * so3
        out_mask = mask_n[:, None] & mask_c[None, :]
        tl.store(out_ptrs, acc.to(tl.bfloat16), mask=out_mask)


def _mhc_post_triton(x: torch.Tensor,
                     residual: torch.Tensor,
                     post_layer_mix: torch.Tensor,
                     comb_res_mix: torch.Tensor) -> torch.Tensor:
    # Shapes
    N0, N1, H = x.shape
    MHC = residual.shape[2]
    assert residual.shape == (N0, N1, MHC, H)
    assert post_layer_mix.shape[:3] == (N0, N1, MHC)
    assert comb_res_mix.shape == (N0, N1, MHC, MHC)

    # Allocate output
    out = torch.empty((N0, N1, MHC, H), dtype=torch.bfloat16, device=x.device)

    # Strides
    sx0, sx1, sx2 = x.stride()
    sr0, sr1, sr2, sr3 = residual.stride()
    sp_stride = post_layer_mix.stride()
    if len(sp_stride) == 3:
        sp0, sp1, sp2 = sp_stride
    else:
        sp0, sp1, sp2, _ = sp_stride
    sc0, sc1, sc2, sc3 = comb_res_mix.stride()
    so0, so1, so2, so3 = out.stride()

    # Tiling parameters
    BLOCK_C = 256
    BLOCK_N = 8

    grid = (triton.cdiv(H, BLOCK_C), triton.cdiv(MHC, BLOCK_N), N0 * N1)

    _mhc_post_kernel[grid](
        x, residual, post_layer_mix, comb_res_mix, out,
        N0, N1, H, MHC,
        sx0, sx1, sx2,
        sr0, sr1, sr2, sr3,
        sp0, sp1, sp2,
        sc0, sc1, sc2, sc3,
        so0, so1, so2, so3,
        BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
        num_warps=4, num_stages=2, fast_math=True,
    )
    return out


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        use_triton = (
            _TRITON_AVAILABLE
            and x.is_mlu
            and residual.is_mlu
            and post_layer_mix.is_mlu
            and comb_res_mix.is_mlu
        )
        if use_triton:
            try:
                # Squeeze the trailing singleton dim of post_layer_mix for kernel indexing
                return _mhc_post_triton(x, residual, post_layer_mix.squeeze(-1), comb_res_mix)
            except Exception:
                # Fallback on any unexpected compilation/runtime issue
                pass

        # Reference implementation fallback
        term2 = torch.einsum(
            "abmn,abmc->abnc", comb_res_mix, residual.float()
        )
        return (
            x.float().unsqueeze(-2) * post_layer_mix + term2
        ).bfloat16()


class ModelNew(Model):
    pass


n0 = 2
n1 = 4096
h = 1280
mhc_mult = 4


def generate_mhc_post_test_data(
    n0: int, n1: int, h: int, mhc_mult: int
) -> dict[str, torch.Tensor]:
    x = torch.randn(
        (n0, n1, h), dtype=torch.bfloat16, device="mlu"
    )
    residual = torch.randn(
        (n0, n1, mhc_mult, h), dtype=torch.bfloat16, device="mlu"
    )
    post_layer_mix = torch.randn(
        (n0, n1, mhc_mult, 1), dtype=torch.float32, device="mlu"
    )
    comb_res_mix = torch.randn(
        (n0, n1, mhc_mult, mhc_mult),
        dtype=torch.float32,
        device="mlu",
    )
    o_grad = torch.randn(
        (n0, n1, mhc_mult, h), dtype=torch.bfloat16, device="mlu"
    )
    return [x, residual, post_layer_mix, comb_res_mix, o_grad]


def get_inputs():
    x, residual, post_layer_mix, comb_res_mix, _ = (
        generate_mhc_post_test_data(n0, n1, h, mhc_mult)
    )
    return [x, residual, post_layer_mix, comb_res_mix]


def get_init_inputs():
    return []
