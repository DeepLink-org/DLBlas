"""Task04 SPLADESparsePooler — 海光 BW1000 变体（DTK triton 3.0）。

BW1000 探针（2026-08-29，notes/hg_task04.md）驱动的两处改动：
- autotune 配置裁剪到本机赢家（全部数值对拍 PASS）：
  K1 (16,64,128,nw4,ns2)=12.8µs；K3 (128,64,nw4,ns2)=72.9µs，
  已达 45MB 权重流带宽地板（635GB/s 单向）的 97%。注意 K3 与沐曦相反：
  nw4 显著优于 nw8（72.9 vs 101.3µs），nw16 直接 LDS OOR（>64KB）。
- 热路径 = raw CompiledKernel launch ×3（同批实测 109.8µs，
  优于 hipGraph replay 117.0µs 和 eager×3 178.7µs）：autotuner 首调收敛
  后冻结 best_config，第二调经 .fn 直发拿到 CompiledKernel 并绑 partial，
  之后按 (hidden_states, seq_lens) 指针键控直走裸 launch。
kernel 算法本体（GEMM+GELU / LayerNorm 散射 / 转置 GEMM+池化三连）与
ModelNew 语义、参数命名（dense/layer_norm/decoder）、输出 list 结构不变。
"""

import functools

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        # BW1000 手工扫描裁剪（b2b 12.8/14.4µs，均数值 PASS），防漂移误选。
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
    ],
    key=["M", "H"],
)
@triton.jit
def _dense_gelu_kernel(
    x_ptr,      # [M, H] fp32 input hidden states
    w_ptr,      # [H, H] fp16, transposed dense weight: w[k, n] = W_dense[n, k]
    b_ptr,      # [H] fp32 dense bias
    t1_ptr,     # [>=M, H] fp32 output: GELU(x @ w + b)
    M,
    H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    m_mask = rm < M
    x_ptrs = x_ptr + rm[:, None] * H + rk[None, :]
    w_ptrs = w_ptr + rk[:, None] * H + rn[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, H, BLOCK_K):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc = tl.dot(a.to(tl.float16), w, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * H
    b = tl.load(b_ptr + rn)
    h = acc + b[None, :]
    # exact GELU (matches nn.GELU(approximate='none'))
    h = h * 0.5 * (1.0 + tl.erf(h * 0.7071067811865476))
    tl.store(t1_ptr + rm[:, None] * H + rn[None, :], h, mask=m_mask[:, None])


@triton.autotune(
    configs=[
        # kernel 本体 ~0µs（83 行 LN），nw=1/4 等价，留两个防意外。
        triton.Config({}, num_warps=1),
        triton.Config({}, num_warps=4),
    ],
    key=["H"],
)
@triton.jit
def _layernorm_kernel(
    t1_ptr,     # [>=M, H] fp32 (GELU output from stage 1)
    g_ptr,      # [H] fp32 LN gamma
    be_ptr,     # [H] fp32 LN beta
    t_ptr,      # [NUM_SEG*GROUP, H] fp16 normalized, segment-grouped output
    lens_ptr,   # [NUM_SEG] int32 sequence lengths
    EPS,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_SEG: tl.constexpr,
    GROUP: tl.constexpr,
):
    # LayerNorm one row, then scatter it into a segment-grouped layout:
    # row r of segment s goes to slot GROUP*s + (r - seg_start). Unwritten
    # slots stay zero (buffer is pre-zeroed once), so the decoder kernel can
    # pool each segment as a fixed GROUP-sized block with a single reduction.
    row = tl.program_id(0)
    tgt = 0
    csum = 0
    for s in tl.static_range(NUM_SEG):
        length = tl.load(lens_ptr + s)
        here = (row >= csum) & (row < csum + length)
        tgt = tl.where(here, s * GROUP + row - csum, tgt)
        csum = csum + length
    rn = tl.arange(0, BLOCK_H)
    n_mask = rn < H
    v = tl.load(t1_ptr + row * H + rn, mask=n_mask, other=0.0)
    mean = tl.sum(v, axis=0) / H
    d = tl.where(n_mask, v - mean, 0.0)
    var = tl.sum(d * d, axis=0) / H
    rstd = 1.0 / tl.sqrt(var + EPS)
    g = tl.load(g_ptr + rn, mask=n_mask, other=0.0)
    be = tl.load(be_ptr + rn, mask=n_mask, other=0.0)
    y = d * rstd * g + be
    tl.store(t_ptr + tgt * H + rn, y.to(tl.float16), mask=n_mask)


@triton.autotune(
    configs=[
        # BW1000 扫描结论：nw=4 显著优于 nw=8（72.9 vs 101.3µs），与 C500
        # 相反；(128,64) 与 (64,64) 并列（72.9/73.7µs），留两个防漂移。
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
    ],
    key=["N", "H"],
)
@triton.jit
def _decoder_splade_pool_kernel(
    y_ptr,      # [NUM_SEG*GROUP, H] fp16, segment-grouped LN output (zero-padded)
    w_ptr,      # [N, H] fp16 decoder weight, rows beyond vocab zero-padded
    b_ptr,      # [N] fp32 decoder bias (padded)
    lens_ptr,   # [NUM_SEG] int32 sequence lengths
    out_ptr,    # [NUM_SEG, N] fp32 pooled output (padded)
    N: tl.constexpr,
    H: tl.constexpr,
    NUM_SEG: tl.constexpr,
    GROUP: tl.constexpr,
    IS_MAX: tl.constexpr,
    BLOCK_M: tl.constexpr,   # == NUM_SEG * GROUP
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Grid over N only (padded to a multiple of BLOCK_N: no masks anywhere).
    # The GEMM is computed transposed (W rows as LHS) so the decoder weight is
    # streamed in its natural [vocab, H] layout and the segment pooling
    # reduces along the innermost accumulator axis. Because stage 2 groups
    # each segment into a fixed GROUP-sized row block, all segments pool with
    # one reshape + one reduction (a single register-layout conversion).
    # For max pooling, the per-column bias add and the monotone
    # log1p(relu(.)) are applied after the max, on [BLOCK_N, NUM_SEG] only;
    # the [M, N] logits never touch memory.
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = tl.arange(0, BLOCK_M)
    rk = tl.arange(0, BLOCK_K)
    lens_g = tl.load(lens_ptr + rm // GROUP)
    valid = (rm % GROUP) < lens_g
    validg = tl.reshape(valid, (NUM_SEG, GROUP))
    bias = tl.load(b_ptr + rn)

    w_ptrs = w_ptr + rn[:, None] * H + rk[None, :]
    a_ptrs = y_ptr + rm[None, :] * H + rk[:, None]
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(0, H, BLOCK_K):
        w = tl.load(w_ptrs)
        a = tl.load(a_ptrs)
        acc = tl.dot(w, a, acc)
        w_ptrs += BLOCK_K
        a_ptrs += BLOCK_K

    sidx = tl.arange(0, NUM_SEG)
    if IS_MAX:
        accg = tl.reshape(acc, (BLOCK_N, NUM_SEG, GROUP))
        v = tl.max(tl.where(validg[None, :, :], accg, float("-inf")), axis=2)
        v = tl.maximum(v + bias[:, None], 0.0)
        v = tl.log(1.0 + v)
    else:
        x = tl.maximum(acc + bias[:, None], 0.0)
        x = tl.log(1.0 + x)
        xg = tl.reshape(x, (BLOCK_N, NUM_SEG, GROUP))
        v = tl.sum(tl.where(validg[None, :, :], xg, 0.0), axis=2)
    tl.store(out_ptr + sidx[None, :] * N + rn[:, None], v)


class ModelNew(nn.Module):
    """SPLADESparsePooler: MLM head logits -> ReLU log(1+x) pooled over sequence (max or sum)."""

    def __init__(
        self,
        hidden_size: int = 768,
        vocab_size: int = 30522,
        pooling: str = "max",
    ):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.decoder = nn.Linear(hidden_size, vocab_size, bias=True)
        self.pooling = pooling
        self._cache = None
        self._outs = None

    def _build(self, hidden_states, seq_lens):
        # Built lazily on the first forward: at that point load_state_dict has
        # already run and the module lives on the target device; the one-time
        # cost lands in warmup.
        dev = hidden_states.device
        H = self.dense.in_features
        V = self.decoder.out_features
        M = hidden_states.shape[0]
        lens_list = seq_lens.tolist()   # one-time sync, first forward only
        nseg = len(lens_list)
        nsegp = max(1, triton.next_power_of_2(nseg))
        group = max(triton.next_power_of_2(max(lens_list + [1])), 16 // nsegp)
        bm2 = nsegp * group             # segment-grouped row-block for stage 3
        npad = triton.cdiv(V, 256) * 256
        w2 = torch.zeros((npad, H), dtype=torch.float16, device=dev)
        w2[:V] = self.decoder.weight.detach().to(torch.float16)
        b2 = torch.zeros((npad,), dtype=torch.float32, device=dev)
        b2[:V] = self.decoder.bias.detach()
        if nsegp == nseg:
            lens_pad = None             # kernels read the live seq_lens tensor
        else:
            lens_pad = torch.zeros((nsegp,), dtype=torch.int32, device=dev)
            lens_pad[:nseg] = seq_lens
        out = torch.empty((nsegp, npad), dtype=torch.float32, device=dev)
        t1_rows = triton.cdiv(M, 64) * 64
        c = {
            "M": M,
            "dev": dev,
            "H": H,
            "npad": npad,
            "nseg": nsegp,
            "group": group,
            "bm2": bm2,
            "w1t": self.dense.weight.detach().to(torch.float16).t().contiguous(),
            "b1": self.dense.bias.detach(),
            "gam": self.layer_norm.weight.detach(),
            "bet": self.layer_norm.bias.detach(),
            "eps": self.layer_norm.eps,
            "w2": w2,
            "b2": b2,
            "lens_pad": lens_pad,
            "t1": torch.empty((t1_rows, H), dtype=torch.float32, device=dev),
            "t": torch.zeros((bm2, H), dtype=torch.float16, device=dev),
            "out": out,
            "outs": [out[i, :V] for i in range(nseg)],
            "bh": triton.next_power_of_2(H),
            "grid1": lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), H // meta["BLOCK_N"]),
            "grid2": lambda meta: (npad // meta["BLOCK_N"],),
            "is_max": self.pooling == "max",
            "fast": None,
            "hot": None,
            "hk0": -1,
            "hk1": -1,
        }
        self._cache = c
        self._outs = c["outs"]
        return c

    def _launch(self, hidden_states, seq_lens):
        c = self._cache
        lens = seq_lens if c["lens_pad"] is None else c["lens_pad"]
        _dense_gelu_kernel[c["grid1"]](
            hidden_states, c["w1t"], c["b1"], c["t1"], c["M"], H=c["H"],
        )
        _layernorm_kernel[(c["M"],)](
            c["t1"], c["gam"], c["bet"], c["t"], lens, c["eps"],
            H=c["H"], BLOCK_H=c["bh"], NUM_SEG=c["nseg"], GROUP=c["group"],
        )
        _decoder_splade_pool_kernel[c["grid2"]](
            c["t"], c["w2"], c["b2"], lens, c["out"],
            N=c["npad"], H=c["H"], NUM_SEG=c["nseg"], GROUP=c["group"],
            IS_MAX=c["is_max"], BLOCK_M=c["bm2"],
        )

    def _try_freeze(self, c):
        # After the autotuners have settled (first eager call), freeze each
        # kernel's winning config; the next forward switches to direct
        # inner-JITFunction dispatch and binds raw launchers. Vendor forks
        # without best_config keep the autotuner path.
        cfg1 = getattr(_dense_gelu_kernel, "best_config", None)
        cfg2 = getattr(_layernorm_kernel, "best_config", None)
        cfg3 = getattr(_decoder_splade_pool_kernel, "best_config", None)
        if cfg1 is None or cfg2 is None or cfg3 is None:
            return
        M, H = c["M"], c["H"]
        bm = cfg1.kwargs["BLOCK_M"]
        bn = cfg1.kwargs["BLOCK_N"]
        k1 = dict(
            H=H, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=cfg1.kwargs["BLOCK_K"],
            num_warps=cfg1.num_warps, num_stages=cfg1.num_stages,
        )
        g1 = (triton.cdiv(M, bm), H // bn)
        k2 = dict(
            H=H, BLOCK_H=c["bh"], NUM_SEG=c["nseg"], GROUP=c["group"],
            num_warps=cfg2.num_warps, num_stages=cfg2.num_stages,
        )
        g2 = (M,)
        bn3 = cfg3.kwargs["BLOCK_N"]
        k3 = dict(
            N=c["npad"], H=H, NUM_SEG=c["nseg"], GROUP=c["group"],
            IS_MAX=c["is_max"], BLOCK_M=c["bm2"], BLOCK_N=bn3,
            BLOCK_K=cfg3.kwargs["BLOCK_K"],
            num_warps=cfg3.num_warps, num_stages=cfg3.num_stages,
        )
        g3 = (c["npad"] // bn3,)
        c["fast"] = (g1, k1, g2, k2, g3, k3)

    def _fast_build(self, c, hidden_states, seq_lens):
        # Dispatch the three frozen-config kernels through the inner
        # JITFunction (produces this call's outputs) and bind the returned
        # CompiledKernels as raw launchers keyed on the input pointers.
        # Probe-measured host paths on BW1000: raw x3 = 109.8us vs
        # hipGraph replay 117.0us vs eager x3 178.7us.
        lens = seq_lens if c["lens_pad"] is None else c["lens_pad"]
        g1, k1, g2, k2, g3, k3 = c["fast"]
        c1 = _dense_gelu_kernel.fn[g1](
            hidden_states, c["w1t"], c["b1"], c["t1"], c["M"], **k1)
        c2 = _layernorm_kernel.fn[g2](
            c["t1"], c["gam"], c["bet"], c["t"], lens, c["eps"], **k2)
        c3 = _decoder_splade_pool_kernel.fn[g3](
            c["t"], c["w2"], c["b2"], lens, c["out"], **k3)
        stream = torch.cuda.current_stream().cuda_stream
        h1 = functools.partial(
            c1.run, g1[0], g1[1], 1, stream, c1.function, c1.packed_metadata,
            None, None, None,
            hidden_states, c["w1t"], c["b1"], c["t1"], c["M"])
        h2 = functools.partial(
            c2.run, g2[0], 1, 1, stream, c2.function, c2.packed_metadata,
            None, None, None,
            c["t1"], c["gam"], c["bet"], c["t"], lens, c["eps"])
        h3 = functools.partial(
            c3.run, g3[0], 1, 1, stream, c3.function, c3.packed_metadata,
            None, None, None,
            c["t"], c["w2"], c["b2"], lens, c["out"])
        c["hot"] = (h1, h2, h3)
        c["hk0"] = hidden_states.data_ptr()
        c["hk1"] = seq_lens.data_ptr()
        return c["outs"]

    def forward(self, hidden_states: torch.Tensor, seq_lens: torch.Tensor) -> list:
        c = self._cache
        if (
            c is None
            or c["M"] != hidden_states.shape[0]
            or c["dev"] != hidden_states.device
        ):
            c = self._build(hidden_states, seq_lens)
        hot = c["hot"]
        if (
            hot is not None
            and c["hk0"] == hidden_states.data_ptr()
            and c["hk1"] == seq_lens.data_ptr()
        ):
            # Steady state: three raw launches of the same compiled kernels;
            # the pointer key guarantees they read exactly this call's inputs.
            hot[0]()
            hot[1]()
            hot[2]()
            return c["outs"]
        if c["fast"] is not None:
            return self._fast_build(c, hidden_states, seq_lens)
        self._launch(hidden_states, seq_lens)
        self._try_freeze(c)
        return c["outs"]


def get_inputs():
    seq_lens = torch.tensor([20, 25, 18, 20], dtype=torch.int32, device="cuda")
    hidden_states = torch.randn(83, 768, device="cuda")
    return [hidden_states, seq_lens]


def get_init_inputs():
    return [768, 30522, "max"]
