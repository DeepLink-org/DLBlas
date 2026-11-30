import torch
import torch.nn as nn

# Try to import Triton. If unavailable, we will fall back to the reference PyTorch path.
try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except Exception:
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:
    @triton.jit
    def _sinkhorn_kernel(
        x_ptr,           # float32[N, MIX_HC]
        base_ptr,        # float32[MIX_HC]
        scale_ptr,       # float32[3]
        out_pre_ptr,     # float32[N, HC]
        out_post_ptr,    # float32[N, HC]
        out_comb_ptr,    # float32[N, HC, HC]
        N: tl.constexpr,           # number of rows (b*s)
        MIX_HC: tl.constexpr,      # mix_hc = (2 + HC) * HC
        HC: tl.constexpr,          # hc
        ITERS: tl.constexpr,       # sinkhorn_iters
        EPS: tl.constexpr,         # eps
    ):
        pid = tl.program_id(axis=0)
        if pid >= N:
            return

        # Offsets
        x_row_ptr = x_ptr + pid * MIX_HC
        out_pre_row_ptr = out_pre_ptr + pid * HC
        out_post_row_ptr = out_post_ptr + pid * HC
        out_comb_row_ptr = out_comb_ptr + pid * (HC * HC)

        # Load scales
        s0 = tl.load(scale_ptr + 0)
        s1 = tl.load(scale_ptr + 1)
        s2 = tl.load(scale_ptr + 2)

        # Common ranges
        h = tl.arange(0, HC)
        i = tl.arange(0, HC)[:, None]
        j = tl.arange(0, HC)[None, :]
        ij = i * HC + j

        # Pre: sigmoid(x[:, :hc] * s0 + base[:hc]) + eps
        x_pre = tl.load(x_row_ptr + h)
        base_pre = tl.load(base_ptr + h)
        pre = 1.0 / (1.0 + tl.exp(-(x_pre * s0 + base_pre))) + EPS
        tl.store(out_pre_row_ptr + h, pre)

        # Post: 2 * sigmoid(x[:, hc:2*hc] * s1 + base[hc:2*hc])
        x_post = tl.load(x_row_ptr + HC + h)
        base_post = tl.load(base_ptr + HC + h)
        post = 2.0 * (1.0 / (1.0 + tl.exp(-(x_post * s1 + base_post))))
        tl.store(out_post_row_ptr + h, post)

        # Comb raw: x[:, 2*hc:2*hc+hc*hc], base 2d
        x_raw = tl.load(x_row_ptr + 2 * HC + ij)
        base_2d = tl.load(base_ptr + 2 * HC + ij)
        comb = x_raw * s2 + base_2d

        # Stabilized exponentiation: subtract row-wise max over last dim (cols)
        row_max = tl.max(comb, axis=1)
        comb = tl.exp(comb - row_max[:, None])

        # First normalization steps:
        # Row-normalize (add eps to each element after division)
        row_sum = tl.sum(comb, axis=1)
        comb = comb / row_sum[:, None] + EPS
        # Column-normalize (divide by column sums + eps)
        col_sum = tl.sum(comb, axis=0)
        comb = comb / (col_sum[None, :] + EPS)

        # Remaining Sinkhorn iterations
        if ITERS > 1:
            for _ in range(ITERS - 1):
                row_sum = tl.sum(comb, axis=1)
                comb = comb / (row_sum[:, None] + EPS)
                col_sum = tl.sum(comb, axis=0)
                comb = comb / (col_sum[None, :] + EPS)

        # Store comb
        tl.store(out_comb_row_ptr + ij, comb)


class ModelNew(nn.Module):
    def __init__(self, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps

    def forward(
        self,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, mix_hc = mixes.shape
        hc = self.hc_mult
        eps = self.eps
        expected = (2 + hc) * hc
        if mix_hc != expected:
            raise ValueError(f"expected mix dim {expected}, got {mix_hc}")

        # Ensure dtypes and contiguity; keep device same as mixes
        x = mixes.reshape(-1, mix_hc).to(dtype=torch.float32)
        base = hc_base.to(dtype=torch.float32, device=x.device).contiguous()
        scales = hc_scale.to(dtype=torch.float32, device=x.device).contiguous()
        N = x.shape[0]

        use_triton = TRITON_AVAILABLE and x.is_contiguous() and base.is_contiguous() and scales.is_contiguous()
        if use_triton:
            # Allocate outputs
            pre = torch.empty((N, hc), dtype=torch.float32, device=x.device)
            post = torch.empty((N, hc), dtype=torch.float32, device=x.device)
            comb = torch.empty((N, hc, hc), dtype=torch.float32, device=x.device)

            # Launch kernel: one program per sample
            grid = (N,)
            _sinkhorn_kernel[grid](
                x, base, scales, pre, post, comb,
                N=N, MIX_HC=mix_hc, HC=hc, ITERS=self.sinkhorn_iters, EPS=eps,
                num_warps=1, num_stages=2
            )
            return pre.view(b, s, hc), post.view(b, s, hc), comb.view(b, s, hc, hc)

        # Fallback to reference PyTorch path if Triton unavailable
        x = x.to(dtype=torch.float32)
        base = base.to(dtype=torch.float32)
        s0, s1, s2 = scales[0], scales[1], scales[2]

        pre = torch.sigmoid(x[:, :hc] * s0 + base[:hc].unsqueeze(0)) + eps
        post = 2 * torch.sigmoid(x[:, hc: 2 * hc] * s1 + base[hc: 2 * hc].unsqueeze(0))
        raw = x[:, 2 * hc: 2 * hc + hc * hc]
        comb = raw.view(-1, hc, hc) * s2 + base[2 * hc: 2 * hc + hc * hc].view(1, hc, hc)

        row_max = comb.amax(dim=-1, keepdim=True)
        comb = torch.exp(comb - row_max)
        comb = comb / comb.sum(dim=-1, keepdim=True) + eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)

        for _ in range(self.sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)

        return pre.view(b, s, hc), post.view(b, s, hc), comb.view(b, s, hc, hc)


def get_init_inputs():
    """Returns positional args for Model.__init__: (hc_mult, sinkhorn_iters, eps)."""
    return [4, 20, 1e-6]


def get_inputs():
    """Returns positional args for Model.forward: (mixes, hc_scale, hc_base)."""
    hc = 4
    mix_hc = (2 + hc) * hc
    torch.manual_seed(0)
    mixes = torch.randn(2, 8, mix_hc, dtype=torch.float32)
    hc_scale = torch.tensor([0.5, 0.25, 1.0], dtype=torch.float32)
    hc_base = torch.randn(mix_hc, dtype=torch.float32) * 0.1
    return [mixes, hc_scale, hc_base]