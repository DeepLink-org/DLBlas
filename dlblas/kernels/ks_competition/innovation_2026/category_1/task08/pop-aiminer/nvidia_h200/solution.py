import torch, torch.nn as nn
import triton
import triton.language as tl

# Fused Triton kernel to compute pre, post, and comb with Sinkhorn iterations in a single launch.
@triton.jit
def fused_kernel(
    x_ptr,             # pointer to [N, mix_hc]
    base_ptr,          # pointer to [mix_hc]
    hc_scale_ptr,      # pointer to [3] (s0, s1, s2)
    pre_out_ptr,       # pointer to [N, hc]
    post_out_ptr,      # pointer to [N, hc]
    comb_out_ptr,      # pointer to [N, hc, hc]
    N,                 # total rows (b*s)
    mix_hc,            # mix_hc = (2 + hc) * hc
    hc,                # number of heads (hc_mult)
    eps,               # epsilon for numerical stability
    SINK_ITERS: tl.constexpr,  # total sinkhorn iterations (compile-time)
    BLOCK_H: tl.constexpr      # block size for hc dimension (compile-time)
):
    pid = tl.program_id(axis=0)
    # Guard against over-launch
    if pid >= N:
        return

    # Load scales
    s0 = tl.load(hc_scale_ptr + 0)
    s1 = tl.load(hc_scale_ptr + 1)
    s2 = tl.load(hc_scale_ptr + 2)

    # Row base offset in x
    row_off = pid * mix_hc

    # Offsets/masks for hc
    offs = tl.arange(0, BLOCK_H)
    mask_h = offs < hc

    # Compute pre = sigmoid(x[:hc]*s0 + base[:hc]) + eps
    x_pre = tl.load(x_ptr + row_off + offs, mask=mask_h, other=0.0)
    b_pre = tl.load(base_ptr + offs, mask=mask_h, other=0.0)
    pre_val = tl.sigmoid(x_pre * s0 + b_pre) + eps
    tl.store(pre_out_ptr + pid * hc + offs, pre_val, mask=mask_h)

    # Compute post = 2 * sigmoid(x[hc:2*hc]*s1 + base[hc:2*hc])
    x_post = tl.load(x_ptr + row_off + hc + offs, mask=mask_h, other=0.0)
    b_post = tl.load(base_ptr + hc + offs, mask=mask_h, other=0.0)
    post_val = 2.0 * tl.sigmoid(x_post * s1 + b_post)
    tl.store(post_out_ptr + pid * hc + offs, post_val, mask=mask_h)

    # Prepare indices for [hc, hc] tile
    r = tl.arange(0, BLOCK_H)
    c = tl.arange(0, BLOCK_H)
    row_mask = r < hc
    col_mask = c < hc
    mat_mask = row_mask[:, None] & col_mask[None, :]

    # Load raw and base for comb: raw.view(hc,hc) * s2 + base[2*hc:].view(hc,hc)
    # Indices mapping: offset = 2*hc + r*hc + c
    two_hc = 2 * hc
    raw_ptrs = x_ptr + row_off + two_hc + r[:, None] * hc + c[None, :]
    base2_ptrs = base_ptr + two_hc + r[:, None] * hc + c[None, :]
    comb = tl.load(raw_ptrs, mask=mat_mask, other=0.0) * s2 + tl.load(base2_ptrs, mask=mat_mask, other=0.0)

    # Stable exp with row-wise max; ignore OOB by setting them to -inf for the max
    neg_inf = -float('inf')
    comb_for_max = tl.where(mat_mask, comb, neg_inf)
    row_max = tl.max(comb_for_max, axis=1)
    comb = tl.exp(comb - row_max[:, None])
    # Zero out OOB before sums
    comb = tl.where(mat_mask, comb, 0.0)

    # First normalization: row-norm then add eps (only to valid lanes), then column-norm with +eps in denom
    row_sum = tl.sum(comb, axis=1)
    comb = comb / row_sum[:, None]
    # add eps to valid elements only to avoid polluting masked elements
    comb = tl.where(mat_mask, comb + eps, 0.0)
    col_sum = tl.sum(comb, axis=0)
    comb = comb / (col_sum[None, :] + eps)

    # Remaining Sinkhorn iterations: (row-norm with +eps denom) then (col-norm with +eps denom)
    if SINK_ITERS > 1:
        for _ in tl.static_range(0, SINK_ITERS - 1):
            row_sum = tl.sum(comb, axis=1)
            comb = comb / (row_sum[:, None] + eps)
            col_sum = tl.sum(comb, axis=0)
            comb = comb / (col_sum[None, :] + eps)

    # Store comb to output with masking
    out_ptrs = comb_out_ptr + pid * (hc * hc) + r[:, None] * hc + c[None, :]
    tl.store(out_ptrs, comb, mask=mat_mask)


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps

    def forward(self, mixes, hc_scale, hc_base):
        b, s, mix_hc = mixes.shape
        hc = self.hc_mult
        eps = float(self.eps)

        # Prepare inputs as float32 and contiguous for coalesced access
        x = mixes.reshape(-1, mix_hc).to(dtype=torch.float32).contiguous()
        base = hc_base.to(dtype=torch.float32).contiguous()
        # Allocate outputs
        N = x.shape[0]
        pre_out = torch.empty((N, hc), device=x.device, dtype=torch.float32)
        post_out = torch.empty((N, hc), device=x.device, dtype=torch.float32)
        comb_out = torch.empty((N, hc, hc), device=x.device, dtype=torch.float32)

        # Choose block size: power-of-two up to 128
        BLOCK_H = min(128, max(1, _next_pow2(hc)))

        # Launch kernel with a single CTA per sample
        if N > 0 and hc > 0:
            grid = (N,)
            fused_kernel[grid](
                x, base, hc_scale,
                pre_out, post_out, comb_out,
                N, mix_hc, hc, eps,
                SINK_ITERS=self.sinkhorn_iters,
                BLOCK_H=BLOCK_H,
                num_warps=1, num_stages=1
            )
        else:
            pre_out.zero_(); post_out.zero_(); comb_out.zero_()

        # Reshape back to expected outputs
        return pre_out.view(b, s, hc), post_out.view(b, s, hc), comb_out.view(b, s, hc, hc)


def get_init_inputs(): return [4, 20, 1e-6]
def get_inputs():
    hc = 4; mix_hc = (2 + hc) * hc; torch.manual_seed(0)
    return [torch.randn(2, 8, mix_hc, device="cuda").to(torch.float32),
            torch.tensor([0.5, 0.25, 1.0], dtype=torch.float32, device="cuda"),
            torch.randn(mix_hc, device="cuda").to(torch.float32) * 0.1]