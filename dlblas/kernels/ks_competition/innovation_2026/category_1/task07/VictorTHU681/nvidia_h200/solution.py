import torch
import torch.nn as nn
import triton
import triton.language as tl

n0 = 2
n1 = 4096
h = 1280
mhc_mult = 4


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_H': 128}, num_warps=2),
        triton.Config({'BLOCK_H': 128}, num_warps=4),
        triton.Config({'BLOCK_H': 256}, num_warps=2),
        triton.Config({'BLOCK_H': 256}, num_warps=4),
        triton.Config({'BLOCK_H': 256}, num_warps=8),
        triton.Config({'BLOCK_H': 512}, num_warps=4),
        triton.Config({'BLOCK_H': 512}, num_warps=8),
        triton.Config({'BLOCK_H': 1024}, num_warps=4),
        triton.Config({'BLOCK_H': 1024}, num_warps=8),
        triton.Config({'BLOCK_H': 2048}, num_warps=8),
        triton.Config({'BLOCK_H': 2048}, num_warps=16),
    ],
    key=['H'],
)
@triton.jit
def _mhc_post_kernel(
    x_ptr, res_ptr, post_ptr, comb_ptr, out_ptr,
    H: tl.constexpr,
    M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    NT: tl.constexpr = (H + BLOCK_H - 1) // BLOCK_H
    row = pid // NT
    tile = pid % NT

    offs_h = tile * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_m = tl.arange(0, M)

    x_ptrs = x_ptr + row * H + offs_h

    if H % BLOCK_H == 0:
        hm = None
        xv = tl.load(x_ptrs).to(tl.float32)
    else:
        hm = offs_h < H
        xv = tl.load(x_ptrs, mask=hm, other=0.0).to(tl.float32)

    post = tl.load(post_ptr + row * M + offs_m)

    # out[n, c] = post[n] * x[c] + sum_m comb[m, n] * res[m, c]
    acc = post[:, None] * xv[None, :]
    for mm in tl.static_range(M):
        # comb[mm, :] -> weights for each output row n
        comb_m = tl.load(comb_ptr + row * (M * M) + mm * M + offs_m)
        rp = res_ptr + row * (M * H) + mm * H + offs_h
        if H % BLOCK_H == 0:
            res_m = tl.load(rp, eviction_policy='evict_first').to(tl.float32)
        else:
            res_m = tl.load(rp, mask=hm, other=0.0, eviction_policy='evict_first').to(tl.float32)
        acc += comb_m[:, None] * res_m[None, :]

    out_ptrs = out_ptr + row * (M * H) + offs_m[:, None] * H + offs_h[None, :]
    if H % BLOCK_H == 0:
        tl.store(out_ptrs, acc.to(tl.bfloat16), eviction_policy='evict_first')
    else:
        tl.store(out_ptrs, acc.to(tl.bfloat16), mask=hm[None, :], eviction_policy='evict_first')


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self._graph = None
        self._key = None
        self._out = None

    def _launch(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.empty_like(residual)
        rows = x.shape[0] * x.shape[1]
        H = x.shape[2]
        M = residual.shape[2]
        grid = lambda meta: (rows * triton.cdiv(H, meta['BLOCK_H']),)
        _mhc_post_kernel[grid](
            x, residual, post_layer_mix, comb_res_mix, out,
            H=H, M=M,
        )
        return out

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        # CUDA graph replay of the Triton kernel: eliminates per-call host
        # launch overhead. If input buffers ever change (different pointers
        # or shapes), the graph is re-captured, so results stay exact.
        key = (
            x.data_ptr(), residual.data_ptr(),
            post_layer_mix.data_ptr(), comb_res_mix.data_ptr(),
            x.shape, residual.shape,
        )
        if key != self._key:
            # Plain launch first: triggers autotune and returns a fresh,
            # independently-owned output for this call.
            out = self._launch(x, residual, post_layer_mix, comb_res_mix)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._out = self._launch(x, residual, post_layer_mix, comb_res_mix)
            self._graph = g
            self._key = key
            return out
        self._graph.replay()
        return self._out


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
    return [x, residual, post_layer_mix, comb_res_mix, o_grad]


def get_inputs():
    x, residual, post_layer_mix, comb_res_mix, o_grad = generate_mhc_post_test_data(n0, n1, h, mhc_mult)
    return [x, residual, post_layer_mix, comb_res_mix]


def get_init_inputs():
    return []
