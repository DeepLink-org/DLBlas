import torch
import torch.nn as nn
import triton
import triton.language as tl


BLOCK_M = 16
BLOCK_N = 128
NUM_WARPS = 4


@triton.jit
def _attn_fwd_kernel(Q, K, V, O, scale, H, N,
                     HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    sm = H * HEAD_DIM
    sh = HEAD_DIM
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + offs_m[:, None] * sm + pid_h * sh + offs_d[None, :],
                mask=(offs_m < N)[:, None], other=0.0)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    for start_n in range(0, (pid_m + 1) * BLOCK_M, BLOCK_N):
        offs_k = start_n + tl.arange(0, BLOCK_N)
        kt = tl.load(K + offs_k[None, :] * sm + pid_h * sh + offs_d[:, None],
                     mask=(offs_k < N)[None, :], other=0.0)
        vv = tl.load(V + offs_k[:, None] * sm + pid_h * sh + offs_d[None, :],
                     mask=(offs_k < N)[:, None], other=0.0)
        s = tl.dot(q, kt) * scale
        s = tl.where((offs_m[:, None] >= offs_k[None, :]) & (offs_k[None, :] < N),
                     s, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_ij[:, None])
        l_ij = tl.sum(p, 1)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vv)
        m_i = m_ij
    acc = acc / l_i[:, None]
    tl.store(O + offs_m[:, None] * sm + pid_h * sh + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=(offs_m < N)[:, None])


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64,
                 scale: float = None, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale or 1.0 / (head_size ** 0.5)
        self.num_kv_heads = num_kv_heads
        self._out = None
        self._graph = None
        self._q_ref = None
        self._k_ref = None
        self._v_ref = None
        self._graph_disabled = False

    def _launch(self, query, key, value):
        N, H, D = query.shape
        grid = (triton.cdiv(N, BLOCK_M), H)
        _attn_fwd_kernel[grid](query, key, value, self._out, self.scale, H, N,
                               HEAD_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                               num_warps=NUM_WARPS)

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor) -> torch.Tensor:
        if self.num_kv_heads != self.num_heads:
            r = self.num_heads // self.num_kv_heads
            key = key.repeat_interleave(r, dim=1)
            value = value.repeat_interleave(r, dim=1)
        N, H, D = query.shape
        if self._out is None or self._out.shape != (N, H * D):
            self._out = torch.empty((N, H * D), dtype=query.dtype, device=query.device)
            self._graph = None
            self._q_ref = None

        if (not self._graph_disabled and
                (self._graph is None or query is not self._q_ref or
                 key is not self._k_ref or value is not self._v_ref)):
            for _ in range(3):
                self._launch(query, key, value)
            torch.cuda.synchronize()
            try:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._launch(query, key, value)
                self._graph = g
                self._q_ref = query
                self._k_ref = key
                self._v_ref = value
            except Exception:
                self._graph = None
                self._q_ref = None
                self._k_ref = None
                self._v_ref = None
                self._graph_disabled = True

        if self._graph is not None:
            self._graph.replay()
        else:
            self._launch(query, key, value)
        return self._out


def get_inputs():
    num_tokens, num_heads, head_size = 83, 8, 64
    dtype = torch.float16
    query = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    key = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    value = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cuda")
    return [query, key, value]


class ModelNew(Model):
    pass


def get_init_inputs():
    return [8, 64, None, 8]


if __name__ == "__main__":
    init_inputs = get_init_inputs()
    model = Model(*init_inputs).cuda().eval()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    print(out.shape)
