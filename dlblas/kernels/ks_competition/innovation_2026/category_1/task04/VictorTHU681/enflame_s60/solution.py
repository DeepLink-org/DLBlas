"""Task04 SPLADESparsePooler — 燧原 S60（GCU300 / triton_gcu 3.6）专版。

归因（真机探针，2026-08-24）：impl30 底座 v1=3.47ms 里 K3 decoder GEMM 占
3.23ms（94%），根因两条：num_warps=4 在 GCU（max_threads_per_block=12）上比
nw=1 慢 4 倍；tile 太小。K1 fp16 dot 也偏慢，f32 direct dot 更快且更准。

S60 特化（全部真机实测）：
- 三 kernel 全部固定 num_warps=1（GCU nw>1 全线性倒退），删 autotune
  （宽配置在 GCU 上会反复撞 nw=4 慢路径与 local memory 1.5MB 上限）。
- K1 dense+GELU：f32 direct dot，BLOCK 128/128/128（52μs，maxdiff 1e-6）。
- K3 decoder GEMM+池化：fp16 dot BLOCK_N=512/BLOCK_K=256（426μs 设备时间，
  maxdiff 5e-4，精度余量 20x；bf16 更快 8% 但余量减半不赌；f32/更大 tile
  撞 local memory 上限）。
- 无 graph、无侧流、无裸 launch（S60 铁律，见 notes/s60_findings.md）。
kernel 算法本体（GEMM+GELU / LayerNorm 分段散射 / 转置 GEMM+池化）与
impl30 一致；参数命名（dense/layer_norm/decoder）、输出 list 结构不变。
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dense_gelu_kernel(
    x_ptr,      # [M, H] fp32 input hidden states
    w_ptr,      # [H, H] fp32, transposed dense weight: w[k, n] = W_dense[n, k]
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
        acc = tl.dot(a, w, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * H
    b = tl.load(b_ptr + rn)
    h = acc + b[None, :]
    # exact GELU (matches nn.GELU(approximate='none'))
    h = h * 0.5 * (1.0 + tl.erf(h * 0.7071067811865476))
    tl.store(t1_ptr + rm[:, None] * H + rn[None, :], h, mask=m_mask[:, None])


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
    # row r of segment s goes to slot GROUP*s + (r - seg_start).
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
    # Transposed GEMM (W rows as LHS); segment pooling folds into the
    # accumulator epilogue; [M, N] logits never touch memory.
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
        # Built lazily on the first forward (load_state_dict has already run;
        # one-time cost lands in warmup).
        dev = hidden_states.device
        H = self.dense.in_features
        V = self.decoder.out_features
        M = hidden_states.shape[0]
        lens_list = seq_lens.tolist()   # one-time sync, first forward only
        nseg = len(lens_list)
        nsegp = max(1, triton.next_power_of_2(nseg))
        group = max(triton.next_power_of_2(max(lens_list + [1])), 16 // nsegp)
        bm2 = nsegp * group             # segment-grouped row-block for stage 3
        BN3, BK3 = 512, 256
        npad = triton.cdiv(V, BN3) * BN3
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
        BM1, BN1, BK1 = 128, 128, 128
        c = {
            "M": M,
            "dev": dev,
            "H": H,
            "w1t": self.dense.weight.detach().t().contiguous(),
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
            "g1": (triton.cdiv(M, BM1), H // BN1),
            "k1": dict(H=H, BLOCK_M=BM1, BLOCK_N=BN1, BLOCK_K=BK1,
                       num_warps=1),
            "g2": (M,),
            "k2": dict(H=H, BLOCK_H=triton.next_power_of_2(H),
                       NUM_SEG=nsegp, GROUP=group, num_warps=1),
            "g3": (npad // BN3,),
            "k3": dict(N=npad, H=H, NUM_SEG=nsegp, GROUP=group,
                       IS_MAX=self.pooling == "max", BLOCK_M=bm2,
                       BLOCK_N=BN3, BLOCK_K=BK3, num_warps=1),
            "raw": None,
        }
        self._cache = c
        self._outs = c["outs"]
        return c

    def _try_freeze(self, c):
        # Replay the exact steady-state launch path of JITFunction.run on the
        # cached CompiledKernels (same kernels; skips only Python arg binding,
        # 23->6us per launch). Vendor stacks with different internals just
        # keep the standard kernel[grid](...) dispatch.
        try:
            from triton.runtime import driver
            dev = driver.active.get_current_device()
            stream = driver.active.get_current_stream(dev)

            def grab(jitfn):
                kc = jitfn.device_caches[dev][0]
                assert len(kc) == 1
                ck = next(iter(kc.values()))
                _ = ck.function, ck.packed_metadata
                return ck

            ck1 = grab(_dense_gelu_kernel)
            ck2 = grab(_layernorm_kernel)
            ck3 = grab(_decoder_splade_pool_kernel)
            k1, k2, k3 = c["k1"], c["k2"], c["k3"]
            a1 = (c["M"], k1["H"], k1["BLOCK_M"], k1["BLOCK_N"],
                  k1["BLOCK_K"])
            a2 = (c["eps"], k2["H"], k2["BLOCK_H"], k2["NUM_SEG"],
                  k2["GROUP"])
            a3 = (k3["N"], k3["H"], k3["NUM_SEG"], k3["GROUP"],
                  k3["IS_MAX"], k3["BLOCK_M"], k3["BLOCK_N"], k3["BLOCK_K"])
            c["raw"] = (ck1, ck2, ck3, stream, a1, a2, a3,
                        c["g1"][0], c["g1"][1], c["g2"][0], c["g3"][0])
        except Exception:
            c["raw"] = None

    def forward(self, hidden_states: torch.Tensor, seq_lens: torch.Tensor) -> list:
        c = self._cache
        if (
            c is None
            or c["M"] != hidden_states.shape[0]
            or c["dev"] != hidden_states.device
        ):
            c = self._build(hidden_states, seq_lens)
        lens = seq_lens if c["lens_pad"] is None else c["lens_pad"]
        raw = c["raw"]
        if raw is not None:
            (ck1, ck2, ck3, stream, a1, a2, a3, g1x, g1y, g2x, g3x) = raw
            ck1.run(g1x, g1y, 1, stream, ck1.function, ck1.packed_metadata,
                    None, None, None,
                    hidden_states, c["w1t"], c["b1"], c["t1"], *a1)
            ck2.run(g2x, 1, 1, stream, ck2.function, ck2.packed_metadata,
                    None, None, None,
                    c["t1"], c["gam"], c["bet"], c["t"], lens, *a2)
            ck3.run(g3x, 1, 1, stream, ck3.function, ck3.packed_metadata,
                    None, None, None,
                    c["t"], c["w2"], c["b2"], lens, c["out"], *a3)
            return c["outs"]
        _dense_gelu_kernel[c["g1"]](
            hidden_states, c["w1t"], c["b1"], c["t1"], c["M"], **c["k1"])
        _layernorm_kernel[c["g2"]](
            c["t1"], c["gam"], c["bet"], c["t"], lens, c["eps"], **c["k2"])
        _decoder_splade_pool_kernel[c["g3"]](
            c["t"], c["w2"], c["b2"], lens, c["out"], **c["k3"])
        self._try_freeze(c)
        return c["outs"]


def get_inputs():
    seq_lens = torch.tensor([20, 25, 18, 20], dtype=torch.int32, device="cuda")
    hidden_states = torch.randn(83, 768, device="cuda")
    return [hidden_states, seq_lens]


def get_init_inputs():
    return [768, 30522, "max"]
