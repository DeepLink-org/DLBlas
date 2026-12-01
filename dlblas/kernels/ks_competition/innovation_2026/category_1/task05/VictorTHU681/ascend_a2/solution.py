"""Task05 MusicFlamingoRoPE — 昇腾 910B3 变体（triton-ascend 3.2 + NPUGraph）。

与 impl30 变体的差异：
- 每 program 行数 R 从固定 8 改为 autotune {4, 8}（40 AIV 上 program 数
  决定波次与单程序时长的折中，warmup 实测选择；无 num_warps 变体）；
- 冻结 best_config 后指针键控 NPUGraph capture+replay（JIT 分发 ~132us ->
  replay ~50us）。miss 路径真实 eager launch，capture 前侧流预热 3 次。
kernel 算法本体（单 kernel exp2 重算频率）、buffer 注册与 ModelNew 语义不变。
"""

import math

import torch
import torch_npu  # noqa: F401  (registers the npu backend)
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"R": 4}),
        triton.Config({"R": 8}),
    ],
    key=["N"],
)
@triton.jit
def _rope_cos_sin_kernel(
    ts_ptr,
    cos_ptr,
    sin_ptr,
    LOG2_INV,  # -2*log2(base)/dim
    B_SCALE,   # 1/max_seq_len
    S_SCALE,   # 2*pi/max_seq_len
    N,         # total rows = B * seq_len
    S: tl.constexpr,  # seq_len
    D: tl.constexpr,  # dim: width of each half of the output row
    W: tl.constexpr,  # 2*dim: full output row width
    R: tl.constexpr,  # (b, s) rows handled per program
):
    # R flat (b, s) rows per program; the whole reference graph (~12 kernels)
    # collapses into this single launch.
    pid = tl.program_id(0)
    rows = pid * R + tl.arange(0, R)
    rmask = rows < N
    ts = tl.load(ts_ptr + rows, mask=rmask, other=0.0)
    angle = ts * -6.283185307179586

    bf = (rows // S).to(tl.float32) * B_SCALE  # b / max_seq_len
    sf = (rows % S).to(tl.float32) * S_SCALE   # s / max_seq_len * 2*pi

    j = tl.arange(0, W)
    k = ((j % D) // 2).to(tl.float32)          # repeat_interleave(2) index
    inv_freq = tl.math.exp2(k * LOG2_INV)      # base ** (-2k/dim)
    v = tl.where(j[None, :] < D, bf[:, None], sf[:, None]) \
        * inv_freq[None, :] * angle[:, None]

    o = rows[:, None] * W + j[None, :]
    tl.store(cos_ptr + o, tl.cos(v), mask=rmask[:, None])
    tl.store(sin_ptr + o, tl.sin(v), mask=rmask[:, None])


class ModelNew(nn.Module):
    """MusicFlamingoRotaryEmbedding fused into a single Triton kernel.

    Buffers inv_freq / position_angles are registered exactly like the
    reference for state_dict alignment; the kernel recomputes inv_freq via
    exp2 (well within 1e-2 tolerance) so it needs no buffer loads.
    """

    def __init__(
        self,
        dim: int = 64,
        max_seq_len: int = 256,
        base: float = 10000.0,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (
            torch.arange(0, dim, 2, dtype=torch.float) / dim
        ))
        self.register_buffer("inv_freq", inv_freq)

        positions = torch.arange(max_seq_len, dtype=torch.float)
        positions_norm = positions / max_seq_len * (2 * math.pi)
        position_angles = positions_norm.unsqueeze(-1) * inv_freq
        position_angles = position_angles.repeat_interleave(2, dim=-1)
        self.register_buffer("position_angles", position_angles)

        self._dim = dim
        self._width = 2 * dim
        self._log2_inv = -2.0 * math.log2(base) / dim
        self._b_scale = 1.0 / max_seq_len
        self._s_scale = 2.0 * math.pi / max_seq_len
        self._buf_key = None
        self._buf = None
        self._frozen = None
        self._graphs = {}
        # hot tuple: (ts_ptr, bound replay, (cos, sin))
        self._hot = None

    def forward(self, timestamps: torch.Tensor, seq_len: int):
        hot = self._hot
        if hot is not None and timestamps.data_ptr() == hot[0]:
            hot[1]()
            return hot[2]
        return self._miss(timestamps, seq_len)

    def _miss(self, timestamps, seq_len):
        b = timestamps.shape[0]
        key = (b, seq_len)
        if key != self._buf_key:
            dev = timestamps.device
            cos = torch.empty(
                b, seq_len, self._width, device=dev, dtype=torch.float32
            )
            sin = torch.empty(
                b, seq_len, self._width, device=dev, dtype=torch.float32
            )
            self._buf = ((cos, sin), b * seq_len)
            self._buf_key = key
            self._frozen = None
            self._graphs.clear()
            self._hot = None
        outs, n = self._buf
        cos, sin = outs

        st = self._frozen
        if st is None:
            # Autotuner benchmarks the R variants on the first call
            # (untimed warmup).
            _rope_cos_sin_kernel[lambda meta: (triton.cdiv(n, meta["R"]),)](
                timestamps, cos, sin,
                self._log2_inv, self._b_scale, self._s_scale,
                n, S=seq_len, D=self._dim, W=self._width,
            )
            cfg = getattr(_rope_cos_sin_kernel, "best_config", None)
            if cfg is None:
                # fork without best_config: stay on the autotuner path
                return outs
            r = cfg.kwargs["R"]
            kwargs = dict(S=seq_len, D=self._dim, W=self._width, R=r)
            st = ((triton.cdiv(n, r),), kwargs, True)
            self._frozen = st
            ran_eager = True
        else:
            ran_eager = False
        grid, kwargs, _ = st

        def _launch():
            _rope_cos_sin_kernel.fn[grid](
                timestamps, cos, sin,
                self._log2_inv, self._b_scale, self._s_scale, n, **kwargs)

        if not ran_eager:
            # Real eager launch producing this call's outputs.
            _launch()
        gkey = (timestamps.data_ptr(), key)
        g = self._graphs.get(gkey)
        if g is None and len(self._graphs) < 4:
            # torch_npu capture protocol: warm on a side stream, then record
            # (capture itself does not execute the kernel).
            s = torch.npu.Stream()
            s.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(s):
                for _ in range(3):
                    _launch()
            torch.npu.current_stream().wait_stream(s)
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                _launch()
            self._graphs[gkey] = g
        if g is not None:
            self._hot = (gkey[0], g.replay, outs)
        return outs


def get_inputs():
    # timestamps: [batch_size, seq_len] — normalized song timestamps per time step
    B, SEQ = 4, 32
    timestamps = torch.rand(B, SEQ, device="npu")
    return [timestamps, SEQ]


def get_init_inputs():
    return [64, 256, 10000.0]
