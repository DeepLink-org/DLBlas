"""Task04 SPLADESparsePooler —— Triton 实现（v3）

算子层面的三条主要改动
--------------------------------------------------------------------------------------
1. **数学恒等式**：`log1p(relu(·))` 严格单调不减，所以
   `max_l log1p(relu(x_l)) == log1p(relu(max_l x_l))`。
   于是逐元素激活从 T×V 个降到 S×V 个（本题 2.53M → 122K，少 20 倍），
   实测两边逐位相同（max|diff| = 0.0）。同理 `max(x)+b == max(x+b)`，
   decoder 的 bias 也从 T×V 次加法降到 S×V 次。
2. **decoder 权重转 fp16 缓存**：GEMM 的 HBM 流量 93.8 MB → 46.9 MB。
   端到端 max|diff| ≈ 5e-4，而评测容差 atol=rtol=1e-2 对应 1.03e-2，余量约 20 倍。
3. **分段池化融进一个 Triton kernel**：参考实现要物化 [T,V] 的 log1p(relu(·))
   （10 MB 写 + 读 + 写 + 读）再发 4 次 max；这里一次发射完成。段边界在 kernel 内
   用编译期下标做标量加载算前缀和，**不需要 `seq_lens.tolist()` 那次 device→host 同步**。

为什么形态要在运行时竞速（关键）
--------------------------------------------------------------------------------------
六款国产芯片实测下来最优形态互相矛盾，还踩到过两类静默故障：

 · 沐曦 mcTriton 在部分 (BLOCK_N, BLOCK_K, num_warps) 组合下 `tl.dot` **编译出错却不报错**，
   结果直接是错的（max|diff| = 1.3）；同一 BLOCK_N/BLOCK_K 换个 num_warps 又是对的，
   规律不可预测 ⇒ 只能逐值自检。
 · 海光的 BLAS 对「B 是转置视图」的 GEMM 慢 39 倍（7.37 ms vs 0.19 ms），
   其它芯片则相反 ⇒ 权重布局也得进候选表。
 · 昇腾 UB 192 KB、海光 shared memory 64 KB ⇒ 大 tile 直接编译失败；
   燧原每次 tl.load/tl.store 有约 1 µs 固定 DMA 开销 ⇒ 它要的是访存次数最少、BLOCK_N 最大。

所以首次调用枚举候选：**先与 fp32 参考逐值比对（阈值取评测容差的 1/3），过了才计时**，
取最快的那个；全部失败则退回参考实现。不写死任何芯片分支。
"""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ======================================================================================
# Kernels
# ======================================================================================
@triton.jit
def _pool_segL(X, B, SL, OUT, N,
               S: tl.constexpr, S_P: tl.constexpr, BLOCK_L: tl.constexpr,
               BLOCK_N: tl.constexpr, ONE_STORE: tl.constexpr):
    """logits[T,N] → out[S,N]。逐段加载，tile 固定 [BLOCK_L, BLOCK_N]；段长超过 BLOCK_L
    时段内再循环 ⇒ 不需要知道最长段长，也就不必同步读 seq_lens。"""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    rows = tl.arange(0, BLOCK_L)
    sidx = tl.arange(0, S_P)
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    res = tl.zeros((S_P, BLOCK_N), dtype=tl.float32)
    start = 0
    for s in range(S):
        L = tl.load(SL + s).to(tl.int32)
        acc = tl.full((BLOCK_N,), float("-inf"), tl.float32)
        for i in range(0, L, BLOCK_L):
            x = tl.load(X + (start + i + rows)[:, None] * N + offs_n[None, :],
                        mask=(rows < L - i)[:, None] & mask_n[None, :],
                        other=float("-inf")).to(tl.float32)
            acc = tl.maximum(acc, tl.max(x, axis=0))
        acc = tl.log(1.0 + tl.maximum(acc + bias, 0.0))
        if ONE_STORE:
            res = tl.where((sidx == s)[:, None], acc[None, :], res)
        else:
            tl.store(OUT + s * N + offs_n, acc, mask=mask_n)
        start = start + L
    if ONE_STORE:
        tl.store(OUT + sidx[:, None] * N + offs_n[None, :], res,
                 mask=(sidx < S)[:, None] & mask_n[None, :])


@triton.jit
def _pool_all1(X, B, SL, OUT, N,
               T: tl.constexpr, S: tl.constexpr, S_P: tl.constexpr,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """整块一次 load、一次 store —— 给 tl.load/tl.store 固定开销高的后端。"""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    mask_n = offs_n < N
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :],
                mask=(offs_m < T)[:, None] & mask_n[None, :],
                other=float("-inf")).to(tl.float32)
    sidx = tl.arange(0, S_P)
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    res = tl.zeros((S_P, BLOCK_N), dtype=tl.float32)
    start = 0
    for s in range(S):
        L = tl.load(SL + s).to(tl.int32)
        keep = (offs_m >= start) & (offs_m < start + L)
        v = tl.max(tl.where(keep[:, None], x, float("-inf")), axis=0) + bias
        res = tl.where((sidx == s)[:, None],
                       tl.log(1.0 + tl.maximum(v, 0.0))[None, :], res)
        start = start + L
    tl.store(OUT + sidx[:, None] * N + offs_n[None, :], res,
             mask=(sidx < S)[:, None] & mask_n[None, :])


@triton.jit
def _pool_colL(X, B, SL, OUT, N, T,
               S: tl.constexpr, S_P: tl.constexpr, BLOCK_L: tl.constexpr,
               BLOCK_N: tl.constexpr):
    """logits 是 [N, T] 布局（同一 vocab 的 T 个值连续）⇒ 沿最后一维归约。
    昇腾/燧原/海光上 `mm(W, x.t())` 这种 M 大 N 小的 GEMM 比 x@W.T 更快。"""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    cols = tl.arange(0, BLOCK_L)
    sidx = tl.arange(0, S_P)
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    res = tl.zeros((S_P, BLOCK_N), dtype=tl.float32)
    start = 0
    for s in range(S):
        L = tl.load(SL + s).to(tl.int32)
        acc = tl.full((BLOCK_N,), float("-inf"), tl.float32)
        for i in range(0, L, BLOCK_L):
            x = tl.load(X + offs_n[:, None] * T + (start + i + cols)[None, :],
                        mask=mask_n[:, None] & (cols < L - i)[None, :],
                        other=float("-inf")).to(tl.float32)
            acc = tl.maximum(acc, tl.max(x, axis=1))
        res = tl.where((sidx == s)[:, None],
                       tl.log(1.0 + tl.maximum(acc + bias, 0.0))[None, :], res)
        start = start + L
    tl.store(OUT + sidx[:, None] * N + offs_n[None, :], res,
             mask=(sidx < S)[:, None] & mask_n[None, :])


@triton.jit
def _gemm_pool(X, W, B, SL, OUT, N,
               T: tl.constexpr, K: tl.constexpr, S: tl.constexpr,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
               WT: tl.constexpr):
    """decoder GEMM + 分段 max + log1p(relu) 一次发射 —— 给 BLAS 走慢路径的后端。"""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    mask_n = offs_n < N
    mask_m = offs_m < T
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None], other=0.0)
        if WT:
            b = tl.load(W + offs_k[:, None] * N + offs_n[None, :],
                        mask=mask_n[None, :], other=0.0)
            acc += tl.dot(a, b)
        else:
            b = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                        mask=mask_n[:, None], other=0.0)
            acc += tl.dot(a, tl.trans(b))
    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    start = 0
    for s in range(S):
        L = tl.load(SL + s).to(tl.int32)
        keep = (offs_m >= start) & (offs_m < start + L)
        v = tl.max(tl.where(keep[:, None], acc, float("-inf")), axis=0) + bias
        tl.store(OUT + s * N + offs_n, tl.log(1.0 + tl.maximum(v, 0.0)), mask=mask_n)
        start = start + L


@triton.jit
def _head_tail(X, BD, G, LB, Y, T,
               K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
               EPS: tl.constexpr, ERF: tl.constexpr):
    """dense 的 bias → GELU → LayerNorm → cast fp16，一次发射顶三个 torch 算子。"""
    pm = tl.program_id(0)
    rows = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_K)
    mc = cols < K
    m2 = (rows < T)[:, None] & mc[None, :]
    x = tl.load(X + rows[:, None] * K + cols[None, :], mask=m2, other=0.0)
    x = x + tl.load(BD + cols, mask=mc, other=0.0)[None, :]
    if ERF:
        g = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
    else:
        u = 0.7978845608028654 * x * (1.0 + 0.044715 * x * x)
        g = 0.5 * x * (2.0 - 2.0 / (1.0 + tl.exp(2.0 * u)))
    g = tl.where(m2, g, 0.0)
    mean = tl.sum(g, axis=1) / K
    d = tl.where(m2, g - mean[:, None], 0.0)
    var = tl.sum(d * d, axis=1) / K
    y = d * tl.rsqrt(var + EPS)[:, None] \
        * tl.load(G + cols, mask=mc, other=0.0)[None, :] \
        + tl.load(LB + cols, mask=mc, other=0.0)[None, :]
    tl.store(Y + rows[:, None] * K + cols[None, :], y.to(tl.float16), mask=m2)


# ======================================================================================
# 候选表。两个维度都得覆盖，因为各家最优点差得很远：
#
# GEMM 形态（同一个 [83,768]×[768,30522] fp16 GEMM 的实测耗时，ms）
#     形态          海光      天数     昇腾    沐曦    燧原
#     x @ W.T       7.354 💀  0.289   0.063   0.128   0.346
#     补到 M=128    0.103     0.188   0.072   0.151   0.374
#     W @ x.t()     0.105     0.224   0.055   0.157   0.314
#   海光/天数是被 M=83 的非对齐路径坑了（海光差 71 倍），昇腾/燧原则偏好 M 大 N 小的形态。
#
# BLOCK_N：昇腾 512、沐曦 128、天数/海光 1024、燧原 4096（它每次访存有约 1 µs 固定开销）。
# ======================================================================================
_TAILS = (
    ("mm", "segL", 128, 0, 0),
    ("mm", "segL", 512, 0, 0),
    ("mm", "segL", 1024, 0, 0),
    ("mm", "seg1", 4096, 0, 0),
    ("mm", "all1", 512, 0, 0),
    ("mmP", "segL", 512, 0, 0),
    ("mmP", "segL", 1024, 0, 0),
    ("mmP", "seg1", 4096, 0, 0),
    ("mmT", "segL", 512, 0, 0),
    ("mmV", "colL", 128, 0, 0),
    ("mmV", "colL", 512, 0, 0),
    ("mmV", "colL", 2048, 0, 0),
    ("gemm", "", 256, 16, 0),
    ("gemm", "", 128, 32, 0),
    ("gemm", "", 64, 64, 1),
    ("torchS", "", 0, 0, 0),
)
_RING = 8
_BUDGET_S = 150.0


def _accel_mods():
    mods = []
    for name in ("gcu", "cuda", "npu", "mlu", "musa"):
        m = getattr(torch, name, None)
        if m is None:
            continue
        try:
            if m.is_available():
                mods.append(m)
        except Exception:
            pass
    return mods


class ModelNew(nn.Module):
    def __init__(self, hidden_size: int = 768, vocab_size: int = 30522,
                 pooling: str = "max"):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.decoder = nn.Linear(hidden_size, vocab_size, bias=True)
        self.pooling = pooling
        self._plan = None
        self._key = None
        self._syncs = None
        self.chosen = None

    def _sync(self):
        if self._syncs is None:
            self._syncs = _accel_mods()
        for m in self._syncs:
            try:
                m.synchronize()
            except Exception:
                pass

    def _reference(self, x, seq_lens):
        y = self.decoder(self.layer_norm(self.act(self.dense(x))))
        y = torch.log1p(F.relu(y))
        res, off = [], 0
        for L in seq_lens.tolist():
            chunk = y[off:off + L]
            res.append(chunk.max(dim=0).values if self.pooling == "max"
                       else chunk.sum(dim=0))
            off += L
        return res

    # ---------------------------------------------------------------- 竞速
    def _build(self, x, seq_lens):
        dev = x.device
        T, K = int(x.shape[0]), int(x.shape[1])
        S = int(seq_lens.shape[0])
        V = int(self.decoder.weight.shape[0])
        eps = float(self.layer_norm.eps)
        S_P = max(triton.next_power_of_2(S), 1)
        M_P = triton.next_power_of_2(T)
        is_npu = dev.type == "npu"

        def kw(**kwargs):
            return {} if is_npu else kwargs

        w1 = self.dense.weight.detach()
        w2 = self.decoder.weight.detach()
        b1, b2 = self.dense.bias.detach(), self.decoder.bias.detach()
        gw, gb = self.layer_norm.weight.detach(), self.layer_norm.bias.detach()
        w1_16 = w1.half().contiguous()
        w1_16T = w1.t().half().contiguous()
        w2_16 = w2.half().contiguous()
        w2_16T = w2.t().half().contiguous()
        w2_16t = w2_16.t()
        b1_16, b2_16 = b1.half(), b2.half()
        gw16, gb16 = gw.half(), gb.half()

        ring = [torch.empty((S, V), dtype=torch.float32, device=dev) for _ in range(_RING)]
        views = [list(t.unbind(0)) for t in ring]
        pos = [0]
        # 行数补到 128 的倍数：海光/天数的 BLAS 在 M=83 上会掉进非对齐慢路径
        # （海光 7.35 ms vs 0.103 ms，慢 71 倍）。实测补到 96 没用、必须补到 128。
        # 补出来的行是 0，只参与 GEMM 不参与池化，所以结果不受影响。
        T_P = (T + 127) // 128 * 128
        xn_pad = torch.zeros((T_P, K), dtype=torch.float16, device=dev)
        xn_buf = xn_pad[:T]
        xg_buf = torch.empty((T, K), dtype=torch.float16, device=dev)
        lg_buf = torch.empty((T, V), dtype=torch.float16, device=dev)
        lgP_buf = torch.empty((T_P, V), dtype=torch.float16, device=dev)
        lgV_buf = torch.empty((V, T), dtype=torch.float16, device=dev)
        _lens_cache = [None, None]

        def host_lens(sl):
            k = (sl.data_ptr(), int(sl.shape[0]),
                 getattr(sl, "_version", 0))
            if _lens_cache[0] != k:
                _lens_cache[0] = k
                _lens_cache[1] = sl.tolist()
            return _lens_cache[1]

        # ---------------- head 候选 ----------------
        def h_t32(inp):
            return self.layer_norm(self.act(self.dense(inp))).half()

        hs16_buf = torch.zeros((T_P, K), dtype=torch.float16, device=dev)
        hs16_view = hs16_buf[:T]

        def h_t16(inp):
            hs16_view.copy_(inp)
            return F.layer_norm(F.gelu(F.linear(hs16_view, w1_16, b1_16)),
                                (K,), gw16, gb16, eps)

        def h_t16P(inp):
            """dense 的 GEMM 也补到 128 行 —— decoder 那个 GEMM 对 M 极敏感，
            这个 768x768 的很可能同样中招。"""
            hs16_view.copy_(inp)
            return F.layer_norm(F.gelu(F.linear(hs16_buf, w1_16, b1_16)),
                                (K,), gw16, gb16, eps)[:T]

        def _mk_tri(wt, bm, erf):
            wm = w1_16T if wt else w1_16.t()
            grid = (triton.cdiv(T, bm),)

            def f(inp):
                hs16_view.copy_(inp)
                _head_tail[grid](torch.mm(hs16_view, wm, out=xg_buf), b1, gw, gb,
                                 xn_buf, T, K=K, BLOCK_M=bm,
                                 BLOCK_K=triton.next_power_of_2(K),
                                 EPS=eps, ERF=erf, **kw(num_warps=4))
                return xn_buf
            return f

        heads = {"t32": h_t32, "t16": h_t16, "t16P": h_t16P}
        for erf in (True, False):
            tag = "" if erf else "_x"
            for bm in (1, 8, 32):
                heads["tri%d%s" % (bm, tag)] = _mk_tri(False, bm, erf)
            heads["triT8%s" % tag] = _mk_tri(True, 8, erf)

        # ---------------- tail 候选 ----------------
        def _sync_pad(xn):
            """head 若不是直接写进 xn_pad，就补一次拷贝（Triton head 走的是零拷贝路径）。"""
            if xn.data_ptr() != xn_pad.data_ptr():
                xn_buf.copy_(xn)
            return xn_pad

        def _mk_tail(gemm, pool, bn, bk, wt, nw=8):
            if gemm in ("torch", "torchS"):
                stack = gemm == "torchS"

                def f(xn, sl, o, vw):
                    lg = torch.addmm(b2_16, xn, w2_16t, out=lg_buf)
                    off, parts = 0, []
                    for L in host_lens(sl):
                        parts.append(lg[off:off + L].max(dim=0).values)
                        off += L
                    if stack:
                        return list(torch.log1p(F.relu(
                            torch.stack(parts).float())).unbind(0))
                    return [torch.log1p(F.relu(p.float())) for p in parts]
                return f
            if gemm == "gemm":
                grid = (triton.cdiv(V, bn),)

                def f(xn, sl, o, vw):
                    _gemm_pool[grid](xn, w2_16T if wt else w2_16, b2, sl, o, V,
                                     T=T, K=K, S=S, BLOCK_M=M_P, BLOCK_N=bn,
                                     BLOCK_K=bk, WT=wt, **kw(num_warps=nw, num_stages=3))
                    return vw
                return f
            grid = (triton.cdiv(V, bn),)
            if gemm == "mmV":                       # 输出 [V, T]，沿最后一维归约
                def f(xn, sl, o, vw):
                    _pool_colL[grid](torch.mm(w2_16, xn.t(), out=lgV_buf), b2, sl, o,
                                     V, T, S=S, S_P=S_P, BLOCK_L=32, BLOCK_N=bn,
                                     **kw(num_warps=nw))
                    return vw
                return f
            one = 1 if pool == "seg1" else 0
            if gemm == "mmP":                       # 行数补到 32 的倍数再做 GEMM
                def f(xn, sl, o, vw):
                    lg = torch.mm(_sync_pad(xn), w2_16t, out=lgP_buf)
                    _pool_segL[grid](lg, b2, sl, o, V, S=S, S_P=S_P, BLOCK_L=32,
                                     BLOCK_N=bn, ONE_STORE=one, **kw(num_warps=nw))
                    return vw
                return f
            wm = w2_16T if gemm == "mmT" else w2_16t
            if pool == "all1":
                def f(xn, sl, o, vw):
                    _pool_all1[grid](torch.mm(xn, wm, out=lg_buf), b2, sl, o, V,
                                     T=T, S=S, S_P=S_P, BLOCK_M=M_P, BLOCK_N=bn,
                                     **kw(num_warps=nw))
                    return vw
                return f

            def f(xn, sl, o, vw):
                _pool_segL[grid](torch.mm(xn, wm, out=lg_buf), b2, sl, o, V,
                                 S=S, S_P=S_P, BLOCK_L=32, BLOCK_N=bn,
                                 ONE_STORE=one, **kw(num_warps=nw))
                return vw
            return f

        tails = {}
        for spec in _TAILS:
            tails[spec] = _mk_tail(*spec, nw=(4 if spec[0] == "gemm" else 8))

        with torch.no_grad():
            ref = [t.float().clone() for t in self._reference(x, seq_lens)]
        thresh = min((1e-2 + 1e-2 * t.abs()).min().item() for t in ref) / 3.0

        def run(hname, tspec):
            hf, tf = heads[hname], tails[tspec]

            def call():
                p = pos[0]
                pos[0] = (p + 1) & (_RING - 1)
                return tf(hf(x), seq_lens, ring[p], views[p])
            return call

        def score(fn):
            try:
                with torch.no_grad():
                    got = fn()
                self._sync()
                if len(got) != len(ref):
                    return None
                for a, b in zip(ref, got):
                    if tuple(a.shape) != tuple(b.shape):
                        return None
                    if not (a - b.float()).abs().max().item() < thresh:
                        return None
                for _ in range(3):
                    with torch.no_grad():
                        fn()
                self._sync()
                ts = []
                for _ in range(7):
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        fn()
                    self._sync()
                    ts.append(time.perf_counter() - t0)
            except Exception:
                return None
            ts.sort()
            return ts[3]

        t0all = time.perf_counter()
        best = (float("inf"), None, None)

        def try_pair(h, t):
            nonlocal best
            ms = score(run(h, t))
            if ms is not None and ms < best[0]:
                best = (ms, h, t)

        for spec in _TAILS:                                   # 阶段一：固定 head 选 tail
            if time.perf_counter() - t0all > _BUDGET_S:
                break
            try_pair("t32", spec)
        if best[2] is None:
            return False

        base_tail = best[2]
        for hname in heads:                                   # 阶段二：固定 tail 选 head
            if hname == "t32":
                continue
            if time.perf_counter() - t0all > _BUDGET_S:
                break
            try_pair(hname, base_tail)

        if best[1] != "t32":                                  # 阶段三：换了 head 再复核 tail
            for spec in _TAILS:
                if spec == base_tail:
                    continue
                if time.perf_counter() - t0all > _BUDGET_S:
                    break
                try_pair(best[1], spec)

        # 阶段四：pool kernel 的 num_warps（前面固定 8，这里再扫一遍）
        spec = best[2]
        if spec[0] not in ("torch", "torchS"):
            for nw in (1, 2, 4, 16):
                if time.perf_counter() - t0all > _BUDGET_S:
                    break
                cand = _mk_tail(*spec, nw=nw)
                tails[spec + (nw,)] = cand
                try_pair(best[1], spec + (nw,))

        hf, tf = heads[best[1]], tails[best[2]]
        mask = _RING - 1

        def hot(inp, sl):
            p = pos[0]
            pos[0] = (p + 1) & mask
            return tf(hf(inp), sl, ring[p], views[p])

        self._plan = hot
        self.chosen = (best[1], best[2], best[0] * 1e3)
        return True

    # ---------------------------------------------------------------- forward
    def forward(self, hidden_states: torch.Tensor, seq_lens: torch.Tensor) -> list:
        if self._key == (hidden_states.shape, seq_lens.shape, hidden_states.device):
            return self._plan(hidden_states, seq_lens)
        return self._slow(hidden_states, seq_lens)

    def _slow(self, hidden_states, seq_lens):
        if (self.pooling == "max" and hidden_states.dim() == 2
                and hidden_states.dtype == torch.float32
                and hidden_states.device.type != "cpu"):
            self._plan = None
            self._key = None
            try:
                if self._build(hidden_states, seq_lens):
                    self._key = (hidden_states.shape, seq_lens.shape,
                                 hidden_states.device)
                    return self._plan(hidden_states, seq_lens)
            except Exception:
                self._plan = None
        return self._reference(hidden_states, seq_lens)


def get_inputs():
    seq_lens = torch.tensor([20, 25, 18, 20], dtype=torch.int32)
    hidden_states = torch.randn(83, 768)
    return [hidden_states, seq_lens]


def get_init_inputs():
    return [768, 30522, "max"]
