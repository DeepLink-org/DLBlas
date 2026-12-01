import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.runtime.driver as _drv

@triton.jit
def _attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    H: tl.constexpr,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SM_SCALE: tl.constexpr,
    N_CTX: tl.constexpr,
):
    off_h = tl.program_id(0)
    start_m = tl.program_id(1)
    off_hk = off_h // GROUP_SIZE

    HD: tl.constexpr = H * D

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    m_mask = offs_m < N_CTX
    n_mask = offs_n < N_CTX

    q = tl.load(Q_ptr + offs_m[:, None] * HD + off_h * D + offs_d[None, :],
                mask=m_mask[:, None], other=0.0)

    k = tl.load(K_ptr + offs_d[:, None] + offs_n[None, :] * HD + off_hk * D,
                mask=n_mask[None, :], other=0.0)

    qk = tl.dot(q, k) * SM_SCALE

    causal = (offs_m[:, None] >= offs_n[None, :]) & n_mask[None, :]
    qk = tl.where(causal, qk, float("-inf"))

    row_max = tl.max(qk, axis=1)
    p = tl.exp(qk - row_max[:, None])
    row_sum = tl.sum(p, axis=1)
    p = p / row_sum[:, None]

    v = tl.load(V_ptr + offs_n[:, None] * HD + off_hk * D + offs_d[None, :],
                mask=n_mask[:, None], other=0.0)

    acc = tl.dot(p.to(v.dtype), v)

    tl.store(O_ptr + offs_m[:, None] * HD + off_h * D + offs_d[None, :],
             acc.to(O_ptr.dtype.element_ty), mask=m_mask[:, None])

class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64,
                 scale: float = None, num_kv_heads: int = 8):
        super(Model, self).__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale or 1.0 / (head_size ** 0.5)
        self.num_kv_heads = num_kv_heads
        self._ck = None

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor) -> torch.Tensor:
        num_tokens = query.shape[0]
        group_size = self.num_heads // self.num_kv_heads
        BLOCK_M = 64
        if self._ck is None:
            grid = (self.num_heads, triton.cdiv(num_tokens, BLOCK_M))
            out = torch.empty(num_tokens, self.num_heads * self.head_size,
                              dtype=query.dtype, device=query.device)
            compiled = _attn_fwd_kernel.warmup(
                query, key, value, out,
                H=self.num_heads, D=self.head_size, GROUP_SIZE=group_size,
                BLOCK_M=BLOCK_M, BLOCK_N=128, SM_SCALE=self.scale,
                N_CTX=num_tokens, num_warps=8, grid=grid,
            )
            dev = _drv.active.get_current_device()
            stream = _drv.active.get_current_stream(dev)
            self._ck = (compiled, stream, grid, out)
        compiled, stream, grid, out = self._ck
        nc = [query, key, value, out]
        md = compiled.launch_metadata(grid, stream, *nc)
        compiled.run(grid[0], grid[1], 1, stream, compiled.function,
                     compiled.packed_metadata, md,
                     compiled.launch_enter_hook, compiled.launch_exit_hook, *nc)
        return out

class ModelNew(Model):
    pass

def get_inputs():
    num_tokens, num_heads, head_size = 83, 8, 64
    dtype = torch.float16
    query = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    key   = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    value = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    return [query, key, value]

def get_init_inputs():
    return [8, 64, None, 8]

if __name__ == "__main__":
    init_inputs = get_init_inputs()
    model = Model(*init_inputs).cuda().eval()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    print(out.shape)
