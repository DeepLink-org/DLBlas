"""Task10 head_compute_mix_bwd — 昆仑芯 P800（flagtree 0.5.1+xpu3.0）真机验证版。

真机定位记录（p6/p7 探针，2026-08-23）：
- 多 program 下宽度 1 的标量 store 静默编译错（同 program 槽位互相覆盖、跨
  program 串写），元素级宽 store 正确 → 放弃两 kernel"窄 partial"方案；
- 单 program 下任意宽度 store 正确（p6）；512 宽归约精确（p5）。

演进（全部真机实测，quick 口径 --warmup 20 --repeat 50）：
- v1（16 段 × 段内 5 次掩码归约，grid=1）：1.55x，~207μs。80 个串行归约槽
  是主瓶颈（task01 发现 1：归约延迟 ~1.3μs/槽@512 宽 grid=1）。
- v2（[16,512] 2D slab axis=1 归约，grid=1）：编译崩溃 CoreTiling.cpp:205
  UNREACHABLE（"Not All Reduce Op can be Optimized"）——grid=(1,) 下 2D
  归约不可用，勿再试。
- v3（归约外提：循环内只做元素级向量累加，循环外 5 次归约；+裸 runner）：
  2.92x，v1=110μs。归约槽 80→5。
- 变体实测打平：单段 8192 宽 115.6μs（向量 op 成本按宽度线性计，大块只省
  指令数不省时间）；两 kernel 拆分（元素级摊 12 cluster + grid=1 归约）
  113.8μs（元素级串行不是主项，多付一次 launch 抵消收益）。
- v5（本版）：v3 基础上砍尾部窄 store 固定延迟——gb 四路由 4 条宽度 1
  store 合成 1 条 4 宽 store（grid=1 任意宽度安全）：110→75.4μs
  （4.28x）。窄 store 固定成本 ~11μs/条，是微型 kernel 的隐形大头。
  注意：bb 改单条 512 宽 %-索引 gather load（tl.load(base_ptr + col)）
  真机静默错值（gx maxdiff 0.085）——%-gather load 在含 static_range
  循环的 kernel 里不可用（task08 的 lane load 在其无环境 kernel 中却
  正确，缺陷上下文相关），保留宽度 1 load + where 链展开。
- v5b chunk 扫描：512→2048（16 段→4 段）再 -14μs = 61.6μs（5.40x，
  每段循环固定成本 ~1.2μs）；4096 回落 71.7μs（疑似 LM 溢出：
  ~7 个活跃向量 × 16KB ≈ 112KB）。**定档 chunk=2048**。
稳态 CompiledKernel 裸 runner 直调（task03 技术：缓存 ck[grid] runner +
stream，跳过 JIT run 的 ~25μs 稳态分发；triton 3.0 launcher 只收非
constexpr 实参）。sigmoid 走纯向量管线（无 tl.dot，不经 SDNN 查表，
p5 实测精确）。
地板论证：v1=61.6μs = harness ~27 + 单 launch 裸分发 ~17 + kernel 本体
~17（4 段×(2 load+9 向量 op+1 store) + 5 归约槽 + 2 尾 store），
固定成本占 71%，已贴单 launch 结构地板。
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.runtime import driver


@triton.jit
def _mix_bwd_kernel(
    x_ptr,       # input_mix        [R*C] fp32 (contiguous)
    go_ptr,      # grad_out         [R*C] fp32
    scale_ptr,   # mhc_scale        [1]   fp32
    base_ptr,    # mhc_base         [C]   fp32
    gx_ptr,      # out: grad_input  [R*C] fp32
    gs_ptr,      # out: grad_scale  [1]   fp32
    gb_ptr,      # out: grad_base   [C]   fp32
    C: tl.constexpr,
    CHUNK: tl.constexpr,
    NCHUNK: tl.constexpr,
):
    scale = tl.load(scale_ptr)
    f = tl.arange(0, CHUNK)
    col = f % C
    # 注意：bb = tl.load(base_ptr + col) 的 %-索引 gather load 在本 kernel
    # 真机静默错值（gx maxdiff 0.085），只能用宽度 1 load + where 链展开。
    b0 = tl.load(base_ptr)
    bb = tl.where(col == 0, b0, 0.0)
    for i in tl.static_range(1, C):
        bi = tl.load(base_ptr + i)
        bb = tl.where(col == i, bi, bb)

    # 循环内零归约：只做元素级向量累加（跨迭代向量累加安全，task08 同型）。
    acc_gz = tl.zeros([CHUNK], tl.float32)
    acc_sx = tl.zeros([CHUNK], tl.float32)
    for k in tl.static_range(NCHUNK):          # 升序（铁律 2）
        base = k * CHUNK                        # 标量基址（铁律 1）
        x = tl.load(x_ptr + base + f)
        go = tl.load(go_ptr + base + f)
        sig = tl.sigmoid(x * scale + bb)
        gz = go * (sig - sig * sig)
        tl.store(gx_ptr + base + f, gz * scale)
        acc_gz += gz
        acc_sx += gz * x

    # 全 kernel 仅 5 个串行归约槽（v1 为 80）。
    acc_b0 = tl.sum(tl.where(col == 0, acc_gz, 0.0), axis=0)
    acc_b1 = tl.sum(tl.where(col == 1, acc_gz, 0.0), axis=0)
    acc_b2 = tl.sum(tl.where(col == 2, acc_gz, 0.0), axis=0)
    acc_b3 = tl.sum(tl.where(col == 3, acc_gz, 0.0), axis=0)
    acc_s = tl.sum(acc_sx, axis=0)

    # gb 合成一条 4 宽 store（grid=1 任意宽度安全）
    i4 = tl.arange(0, C)
    gbv = tl.where(i4 == 0, acc_b0,
          tl.where(i4 == 1, acc_b1,
          tl.where(i4 == 2, acc_b2, acc_b3)))
    tl.store(gb_ptr + i4, gbv)
    one = tl.arange(0, 1)
    tl.store(gs_ptr + one, acc_s + tl.zeros([1], tl.float32))


class ModelNew(nn.Module):
    """Manual backward of mhc_head_compute_mix: single-program chunked
    kernel (XPU-safe patterns only); no torch-op fallback anywhere."""

    def __init__(self):
        super(ModelNew, self).__init__()
        self._st = None

    def forward(
        self,
        input_mix: torch.Tensor,
        mhc_scale: torch.Tensor,
        mhc_base: torch.Tensor,
        grad_out: torch.Tensor,
    ):
        x = input_mix.contiguous()
        go = grad_out.contiguous()

        st = self._st
        if st is not None and st[0] == x.shape:
            # 稳态：裸 runner 直调（编译产物 + stream 已缓存）。
            _, runner, stream, outs = st
            runner(x, go, mhc_scale, mhc_base, outs[0], outs[1], outs[2],
                   stream=stream)
            return outs

        n0, n1, c = x.shape
        total = n0 * n1 * c
        chunk = 2048 if total % 2048 == 0 else (
            512 if total % 512 == 0 else c)     # 整除保证零 mask
        nchunk = total // chunk
        dev = x.device
        gx = torch.empty_like(x)
        gs = torch.empty(1, device=dev, dtype=torch.float32)
        gb = torch.empty(c, device=dev, dtype=torch.float32)
        # 首调：标准 JIT 路径完成编译 + 实际执行，随后捕获裸 runner。
        ck = _mix_bwd_kernel[(1,)](x, go, mhc_scale, mhc_base, gx, gs, gb,
                                   C=c, CHUNK=chunk, NCHUNK=nchunk,
                                   num_stages=1)
        stream = driver.active.get_current_stream(
            driver.active.get_current_device())
        outs = (gx, gs, gb)
        # runner 参数 = 声明序的非 constexpr 实参（3.0 launcher 不收 constexpr）
        self._st = (x.shape, ck[(1, 1, 1)], stream, outs)
        return outs


batch0 = 2
batch1 = 1024
mhc_mult = 4


def get_inputs():
    input_mix = torch.randn(batch0, batch1, mhc_mult, dtype=torch.float32)
    mhc_scale = torch.randn(1, dtype=torch.float32)
    mhc_base = torch.randn(mhc_mult, dtype=torch.float32)
    grad_out = torch.randn(batch0, batch1, mhc_mult, dtype=torch.float32)

    return [input_mix, mhc_scale, mhc_base, grad_out]


def get_init_inputs():
    return []
