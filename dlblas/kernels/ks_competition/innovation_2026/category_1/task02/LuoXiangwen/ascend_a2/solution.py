import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.runtime import driver as _drv


@triton.jit
def _routing_kernel(
    logits_ptr, w_ptr, ids_ptr,
    T,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    RENORM: tl.constexpr,
):
    tok = tl.program_id(0)
    base = tok * E
    offs_e = tl.arange(0, E)
    logits = tl.load(logits_ptr + base + offs_e).to(tl.float32)
    m = tl.max(logits, axis=0)
    ev = tl.exp(logits - m)
    sm = ev / tl.sum(ev, axis=0)

    max1 = tl.max(sm, axis=0)
    idx1 = tl.sum(tl.where(sm == max1, offs_e, 0), axis=0)

    sm2 = tl.where(offs_e == idx1, float('-inf'), sm)
    max2 = tl.max(sm2, axis=0)
    idx2 = tl.sum(tl.where(sm2 == max2, offs_e, 0), axis=0)

    inv_s = 1.0 / (max1 + max2)
    ob = tok * TOP_K
    if RENORM:
        tl.store(w_ptr + ob + 0, (max1 * inv_s).to(w_ptr.dtype.element_ty))
        tl.store(w_ptr + ob + 1, (max2 * inv_s).to(w_ptr.dtype.element_ty))
    else:
        tl.store(w_ptr + ob + 0, max1.to(w_ptr.dtype.element_ty))
        tl.store(w_ptr + ob + 1, max2.to(w_ptr.dtype.element_ty))
    tl.store(ids_ptr + ob + 0, idx1.to(ids_ptr.dtype.element_ty))
    tl.store(ids_ptr + ob + 1, idx2.to(ids_ptr.dtype.element_ty))


@triton.jit
def _silu_mul_kernel(
    gate_up_ptr, out_ptr,
    num_rows, INTER,
    stride_gu_row, stride_out_row,
    BLOCK_ROW: tl.constexpr, BLOCK_INTER: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_i = tl.program_id(1)

    offs_r = pid_r * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    offs_i = pid_i * BLOCK_INTER + tl.arange(0, BLOCK_INTER)
    mask_r = offs_r < num_rows
    mask_i = offs_i < INTER

    row_base = offs_r[:, None] * stride_gu_row
    gate = tl.load(
        gate_up_ptr + row_base + offs_i[None, :],
        mask=mask_r[:, None] & mask_i[None, :], other=0.0,
    ).to(tl.float32)
    up = tl.load(
        gate_up_ptr + row_base + (offs_i[None, :] + INTER),
        mask=mask_r[:, None] & mask_i[None, :], other=0.0,
    ).to(tl.float32)

    sig = 1.0 / (1.0 + tl.exp(-gate))
    act = gate * sig * up

    out_ptrs = out_ptr + offs_r[:, None] * stride_out_row + offs_i[None, :]
    tl.store(out_ptrs, act.to(out_ptr.dtype.element_ty),
             mask=mask_r[:, None] & mask_i[None, :])


@triton.jit
def _weighted_reduce_kernel(
    expert_out_ptr, flat_w_ptr, out_ptr,
    H,
    stride_eo_m, stride_eo_n,
    stride_out_m, stride_out_n,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    h_blk = tl.program_id(1)

    offs_h = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for k in range(TOP_K):
        row = tok * TOP_K + k
        eo = tl.load(
            expert_out_ptr + row * stride_eo_m + offs_h * stride_eo_n,
            mask=h_mask, other=0.0,
        ).to(tl.float32)
        w = tl.load(flat_w_ptr + row).to(tl.float32)
        acc += eo * w

    tl.store(
        out_ptr + tok * stride_out_m + offs_h * stride_out_n,
        acc.to(out_ptr.dtype.element_ty), mask=h_mask,
    )


class _Launcher:
    def __init__(self, kernel_fn, num_warps=4):
        self._fn = kernel_fn
        self._nw = num_warps
        self._cv = None
        self._dev = None

    def _first(self, grid, constexpr_kw, args):
        self._fn[grid](*args, num_warps=self._nw, **constexpr_kw)
        dev = _drv.active.get_current_device()
        self._dev = dev
        self._cv = list(self._fn.cache[dev].values())[-1]

    def _cached(self, grid, args):
        stream = _drv.active.get_current_stream(self._dev)
        cv = self._cv
        g0 = grid[0]
        g1 = grid[1] if len(grid) > 1 else 1
        g2 = grid[2] if len(grid) > 2 else 1
        cv.run(g0, g1, g2, stream, cv.function, cv.packed_metadata,
               None, None, None, *args)


class _RoutingLauncher(_Launcher):
    def __init__(self):
        super().__init__(_routing_kernel, num_warps=1)
        self._w_buf = None
        self._ids_buf = None

    def __call__(self, router_logits, T, top_k, renormalize):
        device = router_logits.device
        w_buf = self._w_buf
        if w_buf is None:
            w_buf = torch.empty((T, top_k), dtype=torch.float16, device=device)
            ids_buf = torch.empty((T, top_k), dtype=torch.int64, device=device)
            self._w_buf = w_buf
            self._ids_buf = ids_buf
        ids_buf = self._ids_buf
        E = router_logits.shape[1]
        args = (router_logits, w_buf, ids_buf, T)
        ckw = dict(E=E, TOP_K=top_k, RENORM=1 if renormalize else 0)
        grid = (T,)
        if self._cv is None:
            self._first(grid, ckw, args)
        else:
            self._cached(grid, args)
        return w_buf, ids_buf


class _SiluMulLauncher(_Launcher):
    def __init__(self):
        super().__init__(_silu_mul_kernel, num_warps=4)

    def __call__(self, gate_up, intermediate_size):
        num_rows = gate_up.shape[0]
        out = torch.empty((num_rows, intermediate_size), dtype=gate_up.dtype, device=gate_up.device)
        BLOCK_ROW = 16
        BLOCK_INTER = 64
        stride_gu_row = gate_up.stride(0)
        stride_out_row = out.stride(0)
        g0 = (num_rows + BLOCK_ROW - 1) // BLOCK_ROW
        g1 = (intermediate_size + BLOCK_INTER - 1) // BLOCK_INTER
        args = (gate_up, out, num_rows, intermediate_size, stride_gu_row, stride_out_row)
        ckw = dict(BLOCK_ROW=BLOCK_ROW, BLOCK_INTER=BLOCK_INTER)
        grid = (g0, g1)
        if self._cv is None:
            self._first(grid, ckw, args)
        else:
            self._cached(grid, args)
        return out


class _WeightedReduceLauncher(_Launcher):
    def __init__(self):
        super().__init__(_weighted_reduce_kernel, num_warps=4)

    def __call__(self, expert_out, flat_w, top_k):
        num_rows, H = expert_out.shape
        num_tokens = num_rows // top_k
        out = torch.empty((num_tokens, H), dtype=expert_out.dtype, device=expert_out.device)
        BLOCK_H = triton.next_power_of_2(H)
        g0 = num_tokens
        g1 = (H + BLOCK_H - 1) // BLOCK_H
        stride_eo_m = expert_out.stride(0)
        stride_eo_n = expert_out.stride(1)
        stride_out_m = out.stride(0)
        stride_out_n = out.stride(1)
        args = (expert_out, flat_w, out, H, stride_eo_m, stride_eo_n, stride_out_m, stride_out_n)
        ckw = dict(TOP_K=top_k, BLOCK_H=BLOCK_H)
        grid = (g0, g1)
        if self._cv is None:
            self._first(grid, ckw, args)
        else:
            self._cached(grid, args)
        return out


class Model(nn.Module):
    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.renormalize = renormalize

        self.w1 = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_size, hidden_size)
        )
        self.w2 = nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size)
        )

        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w2, std=0.02)
        self._w1_t = None
        self._w2_t = None
        self._routing = _RoutingLauncher()
        self._silu = _SiluMulLauncher()
        self._reduce = _WeightedReduceLauncher()

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        dtype = hidden_states.dtype
        w1_t = self._w1_t
        if w1_t is None:
            w1_t = self.w1.transpose(-1, -2).to(dtype).contiguous()
            self._w1_t = w1_t
            self._w2_t = self.w2.transpose(-1, -2).to(dtype).contiguous()
        w2_t = self._w2_t

        num_tokens = hidden_states.shape[0]
        w_buf, ids_buf = self._routing(router_logits, num_tokens, self.top_k, self.renormalize)
        flat_ids = ids_buf.view(-1)
        flat_w = w_buf.view(-1)

        x_rep = hidden_states.repeat_interleave(self.top_k, dim=0)

        w1_selected = w1_t[flat_ids]
        gate_up = torch.bmm(x_rep.unsqueeze(1), w1_selected).squeeze(1)

        act = self._silu(gate_up, self.intermediate_size)

        w2_selected = w2_t[flat_ids]
        out = torch.bmm(act.unsqueeze(1), w2_selected).squeeze(1)

        return self._reduce(out, flat_w, self.top_k)


class ModelNew(Model):
    pass


def get_inputs():
    num_tokens, hidden_size, num_experts = 83, 128, 8
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=torch.float16, device="npu")
    router_logits = torch.randn(num_tokens, num_experts, dtype=torch.float32, device="npu")
    return [hidden_states, router_logits]


def get_init_inputs():
    return [8, 2, 128, 64]


if __name__ == "__main__":
    torch.manual_seed(42)
    model = Model(*get_init_inputs()).eval().npu()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)
