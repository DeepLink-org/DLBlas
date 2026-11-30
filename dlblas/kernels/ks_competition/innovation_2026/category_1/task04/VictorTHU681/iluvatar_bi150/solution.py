"""Task04 SPLADESparsePooler — 天数 BI150 变体（corex triton 3.1.0）。

基于 impl30 变体（三 kernel + 冻结 best_config 直走内层分发），叠加 BI150
实测收益项：
- autotune 裁剪到实测最优邻域（K3 的低 num_stages 是关键：ns3 244us ->
  ns2/ns1 172-180us；K2 指定 ns=2：51us vs 默认 107us），全部保留配置
  逐一验证过正确性（本机 autotuner 会把静默错码的配置当最快选走，
  任何新配置必须先对拍——教训来自 task02）；
- 探测式 CUDA graph：冻结快路径稳定后（同指针连续 3 次调用）capture 三连
  launch，成功则 replay（实测真实 kernel 的 eager 分发 ~130μs/次，replay
  吞吐 ~35μs）；capture 失败自动永久回 eager 快路径——两条路径同一批
  Triton kernel。
曾试 K1+K2 融合单 kernel（增广 dot 折 bias + gamma/beta 折进 K3，规避本机
[None,:] 列广播错码），官方口径 4.33x 略逊于本版 4.63x（全宽设计 CTA 数
6 << 72，16 SM 吃不满），变体存 task04_splade_fused_variant.py。
kernel 算法本体（GEMM+GELU / LayerNorm 散射 / 转置 GEMM+池化三连）与
ModelNew 语义、参数命名（dense/layer_norm/decoder）、输出 list 结构不变。
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        # BI150 四波热时钟在管线重扫（_p04_k3scan.py，busy-fill event 计时，
        # 每配置先对拍全 0 差）：此前 solo 扫描的 119-130us 混入 500MHz
        # 空闲态采样，热时钟真实排序为 (32,64,64,nw8,ns1)=16.0us、
        # (16,128,64,nw8,ns1)=16.1us、(16,64,64,nw4,ns1)=16.2us、
        # (16,128,64,nw8,ns2)=16.7us（旧冠军 (16,64,32,nw4,ns4)=23.6us）。
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=2),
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
        # BI150 实测：ns=2 明显优于默认（51us vs 107us）
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=1, num_stages=2),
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
        # BI150 实测：低 num_stages 是关键（ns3 的 244us -> ns2/ns1 的 172-180us），
        # 全部配置正确性验证过（max_diff 与 eager 基线一致）
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=1),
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
        self._graph = None
        self._gkey = None
        self._gcount = 0
        self._graph_ok = True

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
        }
        self._cache = c
        self._outs = c["outs"]
        self._graph = None
        self._gkey = None
        self._gcount = 0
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
        # kernel's winning config and switch to direct inner-JITFunction
        # dispatch. Vendor forks without best_config keep the autotuner path.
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

    def _fast_launch(self, hidden_states, seq_lens, c, fast):
        # Steady state: three standard kernel[grid](...) dispatches with
        # frozen winning configs; same kernels, live input tensors.
        lens = seq_lens if c["lens_pad"] is None else c["lens_pad"]
        g1, k1, g2, k2, g3, k3 = fast
        _dense_gelu_kernel.fn[g1](
            hidden_states, c["w1t"], c["b1"], c["t1"], c["M"], **k1)
        _layernorm_kernel.fn[g2](
            c["t1"], c["gam"], c["bet"], c["t"], lens, c["eps"], **k2)
        _decoder_splade_pool_kernel.fn[g3](
            c["t"], c["w2"], c["b2"], lens, c["out"], **k3)

    def forward(self, hidden_states: torch.Tensor, seq_lens: torch.Tensor) -> list:
        key = (hidden_states.data_ptr(), seq_lens.data_ptr())
        graph = self._graph
        if graph is not None and key == self._gkey:
            # Replay the captured launch sequence of the same Triton kernels
            # on the same input/output buffers: identical math, minimal host
            # overhead.
            graph.replay()
            return self._outs
        c = self._cache
        if (
            c is None
            or c["M"] != hidden_states.shape[0]
            or c["dev"] != hidden_states.device
        ):
            c = self._build(hidden_states, seq_lens)
        fast = c["fast"]
        if fast is None:
            self._launch(hidden_states, seq_lens)
            self._try_freeze(c)
            return c["outs"]
        if key == self._gkey:
            self._gcount += 1
        else:
            self._gkey = key
            self._gcount = 1
            self._graph = None
        if self._graph_ok and self._gcount >= 3:
            # Input pointers are stable and autotuning has settled: try to
            # capture the three frozen launches into a CUDA graph. On any
            # capture failure fall back permanently to the eager fast path
            # (same Triton kernels either way).
            try:
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    self._fast_launch(hidden_states, seq_lens, c, fast)
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._fast_launch(hidden_states, seq_lens, c, fast)
                self._graph = g
            except Exception:
                self._graph_ok = False
                self._graph = None
                self._fast_launch(hidden_states, seq_lens, c, fast)
                return c["outs"]
            g.replay()
            return c["outs"]
        self._fast_launch(hidden_states, seq_lens, c, fast)
        return c["outs"]


def get_inputs():
    seq_lens = torch.tensor([20, 25, 18, 20], dtype=torch.int32, device="cuda")
    hidden_states = torch.randn(83, 768, device="cuda")
    return [hidden_states, seq_lens]


def get_init_inputs():
    return [768, 30522, "max"]
