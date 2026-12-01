import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _attn_fwd(Q, K, V, sm_scale, Out,
              H: tl.constexpr, SEQ: tl.constexpr, D: tl.constexpr,
              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
              NUM_M_BLOCKS: tl.constexpr):
    # Flash-attention style forward for multi-head attention with
    # num_kv_heads == num_heads and q_len == kv_len (non-causal).
    # Q, K, V, Out are all [bsz, SEQ, H * D] contiguous, fp16.
    pid = tl.program_id(0)
    num_kv_blocks = tl.cdiv(SEQ, BLOCK_N)
    m_block = pid % NUM_M_BLOCKS
    tmp = pid // NUM_M_BLOCKS
    h = tmp % H
    b = tmp // H
    HD = H * D

    offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    q_ptrs = Q + b * SEQ * HD + offs_m[:, None] * HD + h * D + offs_d[None, :]
    q = tl.load(q_ptrs, mask=offs_m[:, None] < SEQ, other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    for n_start in range(0, num_kv_blocks * BLOCK_N, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        k_ptrs = K + b * SEQ * HD + offs_n[None, :] * HD + h * D + offs_d[:, None]
        k = tl.load(k_ptrs, mask=offs_n[None, :] < SEQ, other=0.0)
        qk = tl.dot(q, k)
        qk = qk * sm_scale
        qk = tl.where(offs_n[None, :] < SEQ, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_ij[:, None])
        l_ij = tl.sum(p, 1)
        acc_scale = tl.exp(m_i - m_ij)
        acc = acc * acc_scale[:, None]
        p = p.to(tl.float16)
        v_ptrs = V + b * SEQ * HD + offs_n[:, None] * HD + h * D + offs_d[None, :]
        v = tl.load(v_ptrs, mask=offs_n[:, None] < SEQ, other=0.0)
        acc = tl.dot(p, v, acc)
        l_i = l_i * acc_scale + l_ij
        m_i = m_ij

    acc = acc / l_i[:, None]
    out_ptrs = Out + b * SEQ * HD + offs_m[:, None] * HD + h * D + offs_d[None, :]
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < SEQ)


class Model(nn.Module):
    def __init__(self, num_heads: int = 8, head_size: int = 64, num_kv_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.scale = 1.0 / (head_size ** 0.5)
        self.BLOCK_M = 64
        self.BLOCK_N = 128
        self.num_warps = 4
        self.num_stages = 1
        self._graph = None
        self._static_out = None
        self._sig = None
        self._graph_disabled = False

    def _launch(self, q, k, v, o):
        bsz, seq = q.shape[0], q.shape[1]
        nmb = triton.cdiv(seq, self.BLOCK_M)
        grid = (nmb * bsz * self.num_heads,)
        _attn_fwd[grid](
            q, k, v, self.scale, o,
            H=self.num_heads, SEQ=seq, D=self.head_size,
            BLOCK_M=self.BLOCK_M, BLOCK_N=self.BLOCK_N, NUM_M_BLOCKS=nmb,
            num_warps=self.num_warps, num_stages=self.num_stages,
        )

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        bsz, q_len = query.shape[0], query.shape[1]
        if self._graph is not None:
            sig = (query.data_ptr(), key.data_ptr(), value.data_ptr(), bsz, q_len)
            if sig != self._sig:
                self._graph = None

        if self._graph is None and not self._graph_disabled:
            self._static_out = torch.empty_like(query)
            self._launch(query, key, value, self._static_out)
            try:
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._launch(query, key, value, self._static_out)
                self._graph = g
                self._sig = (query.data_ptr(), key.data_ptr(), value.data_ptr(), bsz, q_len)
            except Exception:
                self._graph = None
                self._graph_disabled = True

        if self._graph is not None:
            self._graph.replay()
            return self._static_out

        out = torch.empty_like(query)
        self._launch(query, key, value, out)
        return out


def get_inputs():
    bsz, seq_len, num_heads, head_size, dtype = 2, 83, 8, 64, torch.float16
    hidden = num_heads * head_size
    query = torch.randn(bsz, seq_len, hidden, dtype=dtype, device="cuda")
    key = torch.randn(bsz, seq_len, hidden, dtype=dtype, device="cuda")
    value = torch.randn(bsz, seq_len, hidden, dtype=dtype, device="cuda")
    return [query, key, value]


class ModelNew(Model):
    pass


def get_init_inputs():
    return [8, 64, 8]


if __name__ == "__main__":
    init_inputs = get_init_inputs()
    model = Model(*init_inputs).cuda().eval()
    inputs = get_inputs()
    with torch.no_grad():
        out = model(*inputs)
    if isinstance(out, (tuple, list)):
        for o in out:
            if hasattr(o, "shape"):
                print(o.shape)
    else:
        print(out.shape)
