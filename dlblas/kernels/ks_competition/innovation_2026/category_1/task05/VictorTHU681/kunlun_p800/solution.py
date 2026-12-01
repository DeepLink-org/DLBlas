# XPU-FIX: tl.math.exp2 实测精度损坏(相对误差72x, p5探针) → 等价替换 exp(x*ln2)
"""Task05 MusicFlamingoRoPE — 昆仑芯 P800（flagtree 0.5.1+xpu3.0）盲交变体。

从 impl30/task05_music_flamingo_rope.py 出发，按 notes/flaggems_xpu.md 铁律改造
（结构参照 FlagGems 官方 kunlunxin rope 特化版的 flat block-DMA 快路径思想，
出处：src/flag_gems/runtime/backend/_kunlunxin/fused/rotary_embedding.py，
仅借鉴策略，代码为独立实现）：
- 输出 store 为 [R, W] 2D affine store（行内 W 连续、行间 stride 恰为 W，
  目标区域整体连续）；program 基址提升进标量指针。离线编译探针（i4 无卡
  编译，flagtree 0.5.1+xpu3.0 全管线）证实 tl.reshape 在 XPU vector 管线
  触发 GlobalEncodingAttr UNREACHABLE，而 broadcast 2D 计算 + 2D affine
  store 可编，故弃用 reshape-flat-store 初版；
- R（每 program 行数）取整除 N 的 2 的幂，flat 块 R*W ≤ 8192 封顶，且优先
  保证 grid ≥ 12（12 cluster 都有活干）；无 mask（整除，地址全部精确）；
- 去 num_warps（XPU 忽略）。
exp2/sin/cos 均为纯向量管线 libdevice 路径（无 tl.dot，不经过 SDNN 查表），
且 exp2 输入 k*LOG2_INV ≤ 0 天然处于安全域。重算式 RoPE 无任何 gather。
buffer 注册（inv_freq / position_angles）与 reference 完全一致。
CUDA 上该形态照常正确（A100 trt30 验证口径）。

v2（性能打磨，2026-08-23）：稳态改走 CompiledKernel 裸 runner 直调
（task03 验证的技术：首调标准 JIT 编译后缓存 ck[grid] runner + stream，
跳过 JIT run 的 ~25μs 稳态分发；triton 3.0 launcher 只收非 constexpr 实参）。
ts 行加载本就是每 program 一条连续 [R] DMA，输出为 [R,W] 连续 affine store，
kernel 本体不动。

v3（grid 形状扫描，真机 quick 口径）：R=8/grid=16 时 12 cluster 跑 2 个
wave，关键路径 16 行；R=4/grid=32（3 wave × 4 行 = 12 行关键路径）实测
93.9μs 胜 R=8 的 99μs；R=16/grid=8（1 wave 但 4 cluster 闲置）103μs 最差。
每行向量成本 ~1.2μs、wave 固定开销数 μs → R=2（6 wave）必更差，不试。
定档 R=4（grid 下限从 12 提到 24 实现）。
"""

import math

import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.runtime import driver


@triton.jit
def _rope_cos_sin_kernel(
    ts_ptr,
    cos_ptr,
    sin_ptr,
    LOG2_INV,  # -2*log2(base)/dim
    B_SCALE,   # 1/max_seq_len
    S_SCALE,   # 2*pi/max_seq_len
    S: tl.constexpr,  # seq_len
    D: tl.constexpr,  # dim: width of each half of the output row
    W: tl.constexpr,  # 2*dim: full output row width
    R: tl.constexpr,  # (b, s) rows handled per program (divides total rows)
    F: tl.constexpr,  # R * W: flat elements stored per program
):
    pid = tl.program_id(0)
    # Program bases hoisted to scalars; ts read is one contiguous [R] load,
    # cos/sin writes are [R, W] affine 2D stores over a contiguous region
    # (row stride == row width): no tl.reshape anywhere.
    tsb = ts_ptr + pid * R
    cb = cos_ptr + pid * F
    sb = sin_ptr + pid * F

    rr = tl.arange(0, R)
    ts = tl.load(tsb + rr)
    angle = ts * -6.283185307179586

    rows = pid * R + rr
    bf = (rows // S).to(tl.float32) * B_SCALE  # b / max_seq_len
    sf = (rows % S).to(tl.float32) * S_SCALE   # s / max_seq_len * 2*pi

    j = tl.arange(0, W)
    k = ((j % D) // 2).to(tl.float32)          # repeat_interleave(2) index
    inv_freq = tl.exp(( k * LOG2_INV ) * 0.6931471805599453)      # base ** (-2k/dim)
    v = tl.where(j[None, :] < D, bf[:, None], sf[:, None]) \
        * inv_freq[None, :] * angle[:, None]

    idx2 = rr[:, None] * W + j[None, :]
    tl.store(cb + idx2, tl.cos(v))
    tl.store(sb + idx2, tl.sin(v))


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
        self._st = None

    def forward(self, timestamps: torch.Tensor, seq_len: int):
        st = self._st
        if st is not None and st[0] == (timestamps.shape[0], seq_len):
            # 稳态：裸 runner 直调（编译产物 + stream 已缓存）。
            _, runner, stream, cos, sin = st
            runner(timestamps, cos, sin,
                   self._log2_inv, self._b_scale, self._s_scale,
                   stream=stream)
            return cos, sin

        b = timestamps.shape[0]
        dev = timestamps.device
        w = self._width
        cos = torch.empty(b, seq_len, w, device=dev, dtype=torch.float32)
        sin = torch.empty(b, seq_len, w, device=dev, dtype=torch.float32)
        n = b * seq_len
        # Heuristic: R = largest power-of-two divisor of n keeping the
        # flat block <= 8192 elements and grid >= 2x the 12 XPU clusters
        # (n=128 -> R=4, grid=32; real-machine sweep beat R=8/R=16 by
        # shortening the per-cluster critical path to 12 rows).
        r = 1
        while (n % (r * 2) == 0 and (r * 2) * w <= 8192
               and n // (r * 2) >= 24):
            r *= 2
        grid = (n // r,)
        # 首调：标准 JIT 路径完成编译 + 实际执行，随后捕获裸 runner。
        ck = _rope_cos_sin_kernel[grid](
            timestamps, cos, sin,
            self._log2_inv, self._b_scale, self._s_scale,
            S=seq_len, D=self._dim, W=w, R=r, F=r * w, num_stages=1,
        )
        stream = driver.active.get_current_stream(
            driver.active.get_current_device())
        # runner 参数 = 声明序的非 constexpr 实参（3.0 launcher 不收 constexpr）
        self._st = ((b, seq_len), ck[(grid[0], 1, 1)], stream, cos, sin)
        return cos, sin


def get_inputs():
    # timestamps: [batch_size, seq_len] — normalized song timestamps per time step
    B, SEQ = 4, 32
    timestamps = torch.rand(B, SEQ, device="cuda")
    return [timestamps, SEQ]


def get_init_inputs():
    return [64, 256, 10000.0]
