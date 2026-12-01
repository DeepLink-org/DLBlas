import torch
import torch.nn as nn
import triton
import triton.language as tl

GCU_NUM_GRID = 24

LOG2_E = tl.constexpr(1.4426950408889634)


@triton.jit
def sinkhorn_kernel(
    mixes_ptr, base_ptr, scale_ptr,
    pre_ptr, post_ptr, comb_ptr,
    total, hc, mix_hc,
    sinkhorn_iters, eps,
    HC: tl.constexpr,
    NUM_SPC: tl.constexpr,
):
    pid = tl.program_id(0)
    off_h = tl.arange(0, HC)
    off_r = tl.arange(0, HC)
    off_c = tl.arange(0, HC)
    comb_out_off = off_r[:, None] * HC + off_c[None, :]
    comb_in_off = 2 * HC + comb_out_off

    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    for work_id in range(pid, total, NUM_SPC):
        if work_id < total:
            row_base = work_id * mix_hc

            pre_logits = tl.load(mixes_ptr + row_base + off_h)
            post_logits = tl.load(mixes_ptr + row_base + HC + off_h)
            base_pre = tl.load(base_ptr + off_h)
            base_post = tl.load(base_ptr + HC + off_h)
            raw = tl.load(mixes_ptr + row_base + comb_in_off)
            comb_base = tl.load(base_ptr + comb_in_off)

            pre = 1.0 / (1.0 + tl.math.exp2(-(pre_logits * s0 + base_pre) * LOG2_E)) + eps
            post = 2.0 / (1.0 + tl.math.exp2(-(post_logits * s1 + base_post) * LOG2_E))

            comb = raw * s2 + comb_base
            row_max = tl.max(comb, axis=1)
            comb = tl.math.exp2((comb - row_max[:, None]) * LOG2_E)
            row_sum = tl.sum(comb, axis=1)
            comb = comb / row_sum[:, None] + eps
            col_sum = tl.sum(comb, axis=0)
            comb = comb / (col_sum[None, :] + eps)

            for _ in range(sinkhorn_iters - 1):
                row_sum = tl.sum(comb, axis=1)
                comb = comb / (row_sum[:, None] + eps)
                col_sum = tl.sum(comb, axis=0)
                comb = comb / (col_sum[None, :] + eps)

            tl.store(pre_ptr + work_id * hc + off_h, pre)
            tl.store(post_ptr + work_id * hc + off_h, post)
            tl.store(comb_ptr + work_id * hc * hc + comb_out_off, comb)


class Model(nn.Module):
    def __init__(self, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps

    def forward(self, mixes, hc_scale, hc_base):
        b, s, mix_hc = mixes.shape
        hc = self.hc_mult
        eps = self.eps
        expected = (2 + hc) * hc
        if mix_hc != expected:
            raise ValueError(f"expected mix dim {expected}, got {mix_hc}")

        x = mixes.reshape(-1, mix_hc)
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        if not x.is_contiguous():
            x = x.contiguous()

        base = hc_base
        if base.dtype != torch.float32:
            base = base.to(torch.float32)
        if not base.is_contiguous():
            base = base.contiguous()

        scale = hc_scale
        if scale.dtype != torch.float32:
            scale = scale.to(torch.float32)
        if not scale.is_contiguous():
            scale = scale.contiguous()

        total = b * s
        pre = torch.empty((b, s, hc), device=x.device, dtype=torch.float32)
        post = torch.empty((b, s, hc), device=x.device, dtype=torch.float32)
        comb = torch.empty((b, s, hc, hc), device=x.device, dtype=torch.float32)

        grid_size = min(total, GCU_NUM_GRID)
        sinkhorn_kernel[(grid_size,)](
            x, base, scale, pre, post, comb,
            total, hc, mix_hc, self.sinkhorn_iters, eps,
            HC=hc, NUM_SPC=GCU_NUM_GRID, num_warps=1,
        )
        return pre, post, comb


class ModelNew(Model):
    pass


def get_init_inputs():
    return [4, 20, 1e-6]


def get_inputs():
    hc = 4
    mix_hc = (2 + hc) * hc
    torch.manual_seed(0)
    mixes = torch.randn(2, 8, mix_hc, dtype=torch.float32, device="cuda")
    hc_scale = torch.tensor([0.5, 0.25, 1.0], dtype=torch.float32, device="cuda")
    hc_base = torch.randn(mix_hc, dtype=torch.float32, device="cuda") * 0.1
    return [mixes, hc_scale, hc_base]


if __name__ == "__main__":
    torch.manual_seed(42)
    model = Model(*get_init_inputs()).eval().cuda()
    inputs = [t.cuda() if torch.is_tensor(t) else t for t in get_inputs()]
    with torch.no_grad():
        pre, post, comb = model(*inputs)
    print(pre.shape)
    print(post.shape)
    print(comb.shape)
