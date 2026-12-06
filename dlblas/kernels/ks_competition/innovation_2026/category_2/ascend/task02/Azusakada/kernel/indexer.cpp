#include "kernel_operator.h"
#include "adv_api/matmul/matmul.h"
#include "adv_api/sort/topk.h"
using namespace AscendC;

// ================= shared helpers =================
__aicore__ inline void readP(int32_t* dst, GM_ADDR pGm, int nwords) {
    const __gm__ int32_t* ps = (const __gm__ int32_t*)pGm;
    for (int i = 0; i < nwords; ++i) dst[i] = ps[i];
}

// ================= matmul config (verified) =================
using AType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
using BType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
using CType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, float, false>;
constexpr static MatmulConfigMode cfgMode = MatmulConfigMode::CONFIG_MDL;
constexpr static MatmulShapeParams shp = {0, 0, 0, 128, 128, 128};
constexpr static MatmulQuantParams qp = {false, false};
constexpr static MatmulBatchParams bp = {false, BatchMode::NONE};
constexpr static MatmulFuncParams fp{false, true, false, false, 2, IterateOrder::UNDEF,
    ScheduleType::INNER_PRODUCT, true, true};
constexpr static auto CFG = GetMMConfig<cfgMode>(shp, qp, bp, fp);
constexpr static auto TILING = GetMatmulApiTiling<AType, BType, CType, BiasType>(CFG);
constexpr static MatmulFuncParams fp2{false, true, false, true, 0, IterateOrder::UNDEF,
    ScheduleType::INNER_PRODUCT, true, true};
constexpr static auto CFG2 = GetMMConfig<cfgMode>(shp, qp, bp, fp2);
constexpr static auto TILING2 = GetMatmulApiTiling<AType, BType, CType, BiasType>(CFG2);

__aicore__ inline void readTiling(AscendC::tiling::TCubeTiling& tc, GM_ADDR tilingGm) {
    int32_t* dst = (int32_t*)&tc;
    const __gm__ int32_t* src = (const __gm__ int32_t*)tilingGm;
    for (int i = 0; i < (int)(sizeof(AscendC::tiling::TCubeTiling) / 4); ++i) dst[i] = src[i];
}

// ================= kernel 1: q_lin mm (M=20800 N=1024 K=256) =================
struct PQ { int32_t M, N, K, ncore, mchunk, msub; };
extern "C" __global__ __aicore__ void indexer_qlin(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm,
    GM_ADDR tilingGm, GM_ADDR pGm) {
    if ASCEND_IS_AIV { return; }
    PQ p; readP((int32_t*)&p, pGm, 6);
    int blk = GetBlockIdx();
    AscendC::tiling::TCubeTiling tc; readTiling(tc, tilingGm);
    TPipe pipe;
    MatmulImpl<AType, BType, CType, BiasType, TILING,
        MatmulCallBackFunc<nullptr, nullptr, nullptr>,
        AscendC::Impl::Detail::NBuffer33MatmulPolicy> mm;
    mm.Init(&tc, &pipe);
    GlobalTensor<bfloat16_t> aG, bG, cG;
    aG.SetGlobalBuffer((__gm__ bfloat16_t*)aGm, (int64_t)p.M * p.K);
    bG.SetGlobalBuffer((__gm__ bfloat16_t*)bGm, (int64_t)p.N * p.K);
    cG.SetGlobalBuffer((__gm__ bfloat16_t*)cGm, (int64_t)p.M * p.N);
    int mc = p.mchunk / p.msub;
    mm.SetOrgShape(mc, p.N, p.K, p.K, p.N);
    int nchunk = (p.M + p.mchunk - 1) / p.mchunk;
    mm.SetTensorB(bG, true);
    for (int c = blk; c < nchunk; c += p.ncore) {
        int64_t row0 = (int64_t)c * p.mchunk;
        for (int s = 0; s < p.msub; ++s) {
            mm.SetTensorA(aG[(row0 + (int64_t)s * mc) * p.K]);
            mm.IterateAll(cG[(row0 + (int64_t)s * mc) * p.N]);
        }
    }
    mm.End();
    PipeBarrier<PIPE_ALL>();
}

// ================= kernel 2: rope v4 (3-row interleaved whole-row batched) =================
// Host precomputes expanded freqs f0E/f1E [seqlen, 1024] f32:
//   f0E[s*1024 + 64h + 2p]   = (p < 16) ? 1.0 : freqs[s][2*(p-16)]      (cos)
//   f0E[s*1024 + 64h + 2p+1] = (p < 16) ? 0.0 : freqs[s][2*(p-16)+1]    (sin)
//   f1E = f0E shifted left by 1 element (so re*cos - im*sin works on packed lanes)
// Identity (1,0) for the first 16 pairs of each head keeps dims [0..32) bit-exact.
// Three rows processed per iteration (independent chains share barrier generations).
// NOTE: on c220 CLike, And() processes count/2 int32 elements (probe-verified), so use 2x counts.
struct PR { int32_t rows, ncore, seqlen, rd; };
extern "C" __global__ __vector__ void indexer_rope_full(GM_ADDR qGm, GM_ADDR f0Gm, GM_ADDR f1Gm, GM_ADDR pGm) {
    PR p; readP((int32_t*)&p, pGm, 4);
    int blk = GetBlockIdx();
    TBuf<TPosition::VECCALC> buf;
    TPipe pipe;
    pipe.InitBuffer(buf, 151552);
    constexpr int DIM = 1024;
    constexpr int ROWB = 53248;          // bytes per row (mask shared)
    LocalTensor<bfloat16_t> aRow = buf.Get<bfloat16_t>()[0];         // 1024 bf16 @0B
    LocalTensor<int32_t> aU32 = buf.Get<int32_t>()[0];               // 512 int32 @0B
    LocalTensor<int32_t> aUe = buf.Get<int32_t>()[512];              // 512 int32 @2048B
    LocalTensor<int32_t> aUi = buf.Get<int32_t>()[1024];             // 512 int32 @4096B
    LocalTensor<float> aRe = buf.Get<float>()[1536];                 // 1024 f32 @6144B
    LocalTensor<float> aIm = buf.Get<float>()[2560];                 // 1024 f32 @10240B
    LocalTensor<float> aT1 = buf.Get<float>()[3584];                 // 1024 f32 @14336B
    LocalTensor<float> aT2 = buf.Get<float>()[4608];                 // 1024 f32 @18432B
    LocalTensor<float> aReal = buf.Get<float>()[5632];               // 1024 f32 @22528B
    LocalTensor<float> aImag = buf.Get<float>()[6656];               // 1024 f32 @26624B
    LocalTensor<float> aF0 = buf.Get<float>()[7680];                 // 1024 f32 @30720B
    LocalTensor<float> aFS = buf.Get<float>()[8704];                 // 1024 f32 @34816B
    LocalTensor<float> aT3 = buf.Get<float>()[9728];                 // 1024 f32 @38912B
    LocalTensor<float> aT4 = buf.Get<float>()[10752];                // 1024 f32 @43008B
    LocalTensor<int32_t> mask = buf.Get<int32_t>()[11776];           // 1024 int32 @47104B
    LocalTensor<bfloat16_t> aBe = buf.Get<bfloat16_t>()[25600];      // 1024 bf16 @51200B
    LocalTensor<bfloat16_t> aBo = buf.Get<bfloat16_t>()[26624];      // 1024 bf16 @53248B
    LocalTensor<bfloat16_t> bRow = buf.Get<bfloat16_t>()[27648];     // 1024 bf16 @55296B
    LocalTensor<int32_t> bU32 = buf.Get<int32_t>()[13824];           // 512 int32 @55296B
    LocalTensor<int32_t> bUe = buf.Get<int32_t>()[14336];            // 512 int32 @57344B
    LocalTensor<int32_t> bUi = buf.Get<int32_t>()[14848];            // 512 int32 @59392B
    LocalTensor<float> bRe = buf.Get<float>()[15360];                // 1024 f32 @61440B
    LocalTensor<float> bIm = buf.Get<float>()[16384];                // 1024 f32 @65536B
    LocalTensor<float> bT1 = buf.Get<float>()[17408];                // 1024 f32 @69632B
    LocalTensor<float> bT2 = buf.Get<float>()[18432];                // 1024 f32 @73728B
    LocalTensor<float> bReal = buf.Get<float>()[19456];              // 1024 f32 @77824B
    LocalTensor<float> bImag = buf.Get<float>()[20480];              // 1024 f32 @81920B
    LocalTensor<float> bF0 = buf.Get<float>()[21504];                // 1024 f32 @86016B
    LocalTensor<float> bFS = buf.Get<float>()[22528];                // 1024 f32 @90112B
    LocalTensor<float> bT3 = buf.Get<float>()[23552];                // 1024 f32 @94208B
    LocalTensor<float> bT4 = buf.Get<float>()[24576];                // 1024 f32 @98304B
    LocalTensor<bfloat16_t> bBe = buf.Get<bfloat16_t>()[51200];      // 1024 bf16 @102400B
    LocalTensor<bfloat16_t> bBo = buf.Get<bfloat16_t>()[52224];      // 1024 bf16 @104448B
    LocalTensor<bfloat16_t> cRow = buf.Get<bfloat16_t>()[53248];     // 1024 bf16 @106496B
    LocalTensor<int32_t> cU32 = buf.Get<int32_t>()[26624];           // 512 int32 @106496B
    LocalTensor<int32_t> cUe = buf.Get<int32_t>()[27136];            // 512 int32 @108544B
    LocalTensor<int32_t> cUi = buf.Get<int32_t>()[27648];            // 512 int32 @110592B
    LocalTensor<float> cRe = buf.Get<float>()[28160];                // 1024 f32 @112640B
    LocalTensor<float> cIm = buf.Get<float>()[29184];                // 1024 f32 @116736B
    LocalTensor<float> cT1 = buf.Get<float>()[30208];                // 1024 f32 @120832B
    LocalTensor<float> cT2 = buf.Get<float>()[31232];                // 1024 f32 @124928B
    LocalTensor<float> cReal = buf.Get<float>()[32256];              // 1024 f32 @129024B
    LocalTensor<float> cImag = buf.Get<float>()[33280];              // 1024 f32 @133120B
    LocalTensor<float> cF0 = buf.Get<float>()[34304];                // 1024 f32 @137216B
    LocalTensor<float> cFS = buf.Get<float>()[35328];                // 1024 f32 @141312B
    LocalTensor<float> cT3 = buf.Get<float>()[36352];                // 1024 f32 @145408B
    LocalTensor<float> cT4 = buf.Get<float>()[37376];                // 1024 f32 @149504B
    LocalTensor<bfloat16_t> cBe = buf.Get<bfloat16_t>()[76800];      // 1024 bf16 @153600B
    LocalTensor<bfloat16_t> cBo = buf.Get<bfloat16_t>()[77824];      // 1024 bf16 @155648B
    GlobalTensor<bfloat16_t> qG;
    qG.SetGlobalBuffer((__gm__ bfloat16_t*)qGm, (int64_t)p.rows * 1024);
    GlobalTensor<float> f0G, f1G;
    f0G.SetGlobalBuffer((__gm__ float*)f0Gm, (int64_t)p.seqlen * 1024);
    f1G.SetGlobalBuffer((__gm__ float*)f1Gm, (int64_t)p.seqlen * 1024);
    for (int i = 0; i < 1024; ++i) mask.SetValue(i, (int32_t)0xFFFF);
    const int step = p.ncore * 3;
    for (int ra = blk; ra < p.rows; ra += step) {
        int rb = ra + p.ncore, rc = ra + 2 * p.ncore;
        int sA = ra % p.seqlen;
        DataCopy(aRow, qG[(int64_t)ra * DIM], DIM);
        DataCopy(aF0, f0G[(int64_t)sA * DIM], DIM);
        DataCopy(aFS, f1G[(int64_t)sA * DIM], DIM);
        if (rb < p.rows) {
            int sB = rb % p.seqlen;
            DataCopy(bRow, qG[(int64_t)rb * DIM], DIM);
            DataCopy(bF0, f0G[(int64_t)sB * DIM], DIM);
            DataCopy(bFS, f1G[(int64_t)sB * DIM], DIM);
        }
        if (rc < p.rows) {
            int sC = rc % p.seqlen;
            DataCopy(cRow, qG[(int64_t)rc * DIM], DIM);
            DataCopy(cF0, f0G[(int64_t)sC * DIM], DIM);
            DataCopy(cFS, f1G[(int64_t)sC * DIM], DIM);
        }
        PipeBarrier<PIPE_ALL>();
        And(aUe, aU32, mask, 1024);
        ShiftRight(aUi, aU32, (int32_t)16, 512);
        if (rb < p.rows) {
            And(bUe, bU32, mask, 1024);
            ShiftRight(bUi, bU32, (int32_t)16, 512);
        }
        if (rc < p.rows) {
            And(cUe, cU32, mask, 1024);
            ShiftRight(cUi, cU32, (int32_t)16, 512);
        }
        PipeBarrier<PIPE_ALL>();
        And(aUi, aUi, mask, 1024);
        if (rb < p.rows) And(bUi, bUi, mask, 1024);
        if (rc < p.rows) And(cUi, cUi, mask, 1024);
        PipeBarrier<PIPE_ALL>();
        Cast(aRe, aUe.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM);
        Cast(aIm, aUi.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM);
        if (rb < p.rows) {
            Cast(bRe, bUe.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM);
            Cast(bIm, bUi.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM);
        }
        if (rc < p.rows) {
            Cast(cRe, cUe.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM);
            Cast(cIm, cUi.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM);
        }
        PipeBarrier<PIPE_ALL>();
        Mul(aT1, aRe, aF0, DIM);
        Mul(aT2, aIm, aFS, DIM);
        if (rb < p.rows) {
            Mul(bT1, bRe, bF0, DIM);
            Mul(bT2, bIm, bFS, DIM);
        }
        if (rc < p.rows) {
            Mul(cT1, cRe, cF0, DIM);
            Mul(cT2, cIm, cFS, DIM);
        }
        PipeBarrier<PIPE_ALL>();
        Sub(aReal, aT1, aT2, DIM);
        Mul(aT3, aRe, aFS, DIM);
        Mul(aT4, aIm, aF0, DIM);
        if (rb < p.rows) {
            Sub(bReal, bT1, bT2, DIM);
            Mul(bT3, bRe, bFS, DIM);
            Mul(bT4, bIm, bF0, DIM);
        }
        if (rc < p.rows) {
            Sub(cReal, cT1, cT2, DIM);
            Mul(cT3, cRe, cFS, DIM);
            Mul(cT4, cIm, cF0, DIM);
        }
        PipeBarrier<PIPE_ALL>();
        Add(aImag, aT3, aT4, DIM);
        Adds(aReal, aReal, (float)0.0f, DIM);
        Adds(aImag, aImag, (float)0.0f, DIM);
        if (rb < p.rows) {
            Add(bImag, bT3, bT4, DIM);
            Adds(bReal, bReal, (float)0.0f, DIM);
            Adds(bImag, bImag, (float)0.0f, DIM);
        }
        if (rc < p.rows) {
            Add(cImag, cT3, cT4, DIM);
            Adds(cReal, cReal, (float)0.0f, DIM);
            Adds(cImag, cImag, (float)0.0f, DIM);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(aBe, aReal, RoundMode::CAST_RINT, DIM);
        Cast(aBo, aImag, RoundMode::CAST_RINT, DIM);
        if (rb < p.rows) {
            Cast(bBe, bReal, RoundMode::CAST_RINT, DIM);
            Cast(bBo, bImag, RoundMode::CAST_RINT, DIM);
        }
        if (rc < p.rows) {
            Cast(cBe, cReal, RoundMode::CAST_RINT, DIM);
            Cast(cBo, cImag, RoundMode::CAST_RINT, DIM);
        }
        PipeBarrier<PIPE_ALL>();
        LocalTensor<int32_t> aRu = aBe.template ReinterpretCast<int32_t>();
        LocalTensor<int32_t> aIu = aBo.template ReinterpretCast<int32_t>();
        Muls(aIu, aIu, (int32_t)65536, 512);
        if (rb < p.rows) {
            LocalTensor<int32_t> bRu = bBe.template ReinterpretCast<int32_t>();
            LocalTensor<int32_t> bIu = bBo.template ReinterpretCast<int32_t>();
            Muls(bIu, bIu, (int32_t)65536, 512);
        }
        if (rc < p.rows) {
            LocalTensor<int32_t> cRu = cBe.template ReinterpretCast<int32_t>();
            LocalTensor<int32_t> cIu = cBo.template ReinterpretCast<int32_t>();
            Muls(cIu, cIu, (int32_t)65536, 512);
        }
        PipeBarrier<PIPE_ALL>();
        Add(aRu, aRu, aIu, 512);
        if (rb < p.rows) {
            LocalTensor<int32_t> bRu = bBe.template ReinterpretCast<int32_t>();
            LocalTensor<int32_t> bIu = bBo.template ReinterpretCast<int32_t>();
            Add(bRu, bRu, bIu, 512);
        }
        if (rc < p.rows) {
            LocalTensor<int32_t> cRu = cBe.template ReinterpretCast<int32_t>();
            LocalTensor<int32_t> cIu = cBo.template ReinterpretCast<int32_t>();
            Add(cRu, cRu, cIu, 512);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(qG[(int64_t)ra * DIM], aBe, DIM);
        if (rb < p.rows) DataCopy(qG[(int64_t)rb * DIM], bBe, DIM);
        if (rc < p.rows) DataCopy(qG[(int64_t)rc * DIM], cBe, DIM);
        PipeBarrier<PIPE_ALL>();
    }
}

// Tail-only RoPE. Gather the last 32 bf16 lanes from each of 16 heads into a
// contiguous 512-lane tile, rotate those lanes, then scatter them back. This
// avoids applying identity arithmetic to the first 32 lanes of every head and
// halves the expanded-frequency traffic.
extern "C" __global__ __vector__ void indexer_rope_tail3(GM_ADDR qGm, GM_ADDR f0Gm, GM_ADDR f1Gm, GM_ADDR pGm) {
    PR p; readP((int32_t*)&p, pGm, 4);
    int blk = GetBlockIdx();
    TBuf<TPosition::VECCALC> buf;
    TPipe pipe;
    pipe.InitBuffer(buf, 78848);
    constexpr int QDIM = 1024;
    constexpr int DIM = 512;
    constexpr int ROWB = 25600;

#define ROPE_ROW(name, base) \
    LocalTensor<bfloat16_t> name##Row = buf.Get<bfloat16_t>()[(base) / 2]; \
    LocalTensor<int32_t> name##U32 = buf.Get<int32_t>()[(base) / 4]; \
    LocalTensor<int32_t> name##Ue = buf.Get<int32_t>()[((base) + 1024) / 4]; \
    LocalTensor<int32_t> name##Ui = buf.Get<int32_t>()[((base) + 2048) / 4]; \
    LocalTensor<float> name##Re = buf.Get<float>()[((base) + 3072) / 4]; \
    LocalTensor<float> name##Im = buf.Get<float>()[((base) + 5120) / 4]; \
    LocalTensor<float> name##T1 = buf.Get<float>()[((base) + 7168) / 4]; \
    LocalTensor<float> name##T2 = buf.Get<float>()[((base) + 9216) / 4]; \
    LocalTensor<float> name##Real = buf.Get<float>()[((base) + 11264) / 4]; \
    LocalTensor<float> name##Imag = buf.Get<float>()[((base) + 13312) / 4]; \
    LocalTensor<float> name##F0 = buf.Get<float>()[((base) + 15360) / 4]; \
    LocalTensor<float> name##FS = buf.Get<float>()[((base) + 17408) / 4]; \
    LocalTensor<float> name##T3 = buf.Get<float>()[((base) + 19456) / 4]; \
    LocalTensor<float> name##T4 = buf.Get<float>()[((base) + 21504) / 4]; \
    LocalTensor<bfloat16_t> name##Be = buf.Get<bfloat16_t>()[((base) + 23552) / 2]; \
    LocalTensor<bfloat16_t> name##Bo = buf.Get<bfloat16_t>()[((base) + 24576) / 2]
    ROPE_ROW(a, 0);
    ROPE_ROW(b, ROWB);
    ROPE_ROW(c, 2 * ROWB);
#undef ROPE_ROW

    LocalTensor<int32_t> mask = buf.Get<int32_t>()[76800 / 4];
    GlobalTensor<bfloat16_t> qG;
    qG.SetGlobalBuffer((__gm__ bfloat16_t*)qGm, (int64_t)p.rows * QDIM);
    GlobalTensor<float> f0G, f1G;
    f0G.SetGlobalBuffer((__gm__ float*)f0Gm, (int64_t)p.seqlen * DIM);
    f1G.SetGlobalBuffer((__gm__ float*)f1Gm, (int64_t)p.seqlen * DIM);
    for (int i = 0; i < DIM; ++i) mask.SetValue(i, (int32_t)0xFFFF);
    DataCopyParams gather{16, 2, 2, 0};
    DataCopyParams scatter{16, 2, 0, 2};
    const int step = p.ncore * 3;
    for (int ra = blk; ra < p.rows; ra += step) {
        int rb = ra + p.ncore, rc = ra + 2 * p.ncore;
        int sA = ra % p.seqlen;
        DataCopy(aRow, qG[(int64_t)ra * QDIM + 32], gather);
        DataCopy(aF0, f0G[(int64_t)sA * DIM], DIM);
        DataCopy(aFS, f1G[(int64_t)sA * DIM], DIM);
        if (rb < p.rows) {
            int sB = rb % p.seqlen;
            DataCopy(bRow, qG[(int64_t)rb * QDIM + 32], gather);
            DataCopy(bF0, f0G[(int64_t)sB * DIM], DIM);
            DataCopy(bFS, f1G[(int64_t)sB * DIM], DIM);
        }
        if (rc < p.rows) {
            int sC = rc % p.seqlen;
            DataCopy(cRow, qG[(int64_t)rc * QDIM + 32], gather);
            DataCopy(cF0, f0G[(int64_t)sC * DIM], DIM);
            DataCopy(cFS, f1G[(int64_t)sC * DIM], DIM);
        }
        PipeBarrier<PIPE_ALL>();
        And(aUe, aU32, mask, DIM);
        ShiftRight(aUi, aU32, (int32_t)16, DIM / 2);
        if (rb < p.rows) { And(bUe, bU32, mask, DIM); ShiftRight(bUi, bU32, (int32_t)16, DIM / 2); }
        if (rc < p.rows) { And(cUe, cU32, mask, DIM); ShiftRight(cUi, cU32, (int32_t)16, DIM / 2); }
        PipeBarrier<PIPE_ALL>();
        And(aUi, aUi, mask, DIM);
        if (rb < p.rows) And(bUi, bUi, mask, DIM);
        if (rc < p.rows) And(cUi, cUi, mask, DIM);
        PipeBarrier<PIPE_ALL>();
        Cast(aRe, aUe.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM);
        Cast(aIm, aUi.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM);
        if (rb < p.rows) { Cast(bRe, bUe.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM); Cast(bIm, bUi.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM); }
        if (rc < p.rows) { Cast(cRe, cUe.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM); Cast(cIm, cUi.template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM); }
        PipeBarrier<PIPE_ALL>();
        Mul(aT1, aRe, aF0, DIM); Mul(aT2, aIm, aFS, DIM);
        if (rb < p.rows) { Mul(bT1, bRe, bF0, DIM); Mul(bT2, bIm, bFS, DIM); }
        if (rc < p.rows) { Mul(cT1, cRe, cF0, DIM); Mul(cT2, cIm, cFS, DIM); }
        PipeBarrier<PIPE_ALL>();
        Sub(aReal, aT1, aT2, DIM); Mul(aT3, aRe, aFS, DIM); Mul(aT4, aIm, aF0, DIM);
        if (rb < p.rows) { Sub(bReal, bT1, bT2, DIM); Mul(bT3, bRe, bFS, DIM); Mul(bT4, bIm, bF0, DIM); }
        if (rc < p.rows) { Sub(cReal, cT1, cT2, DIM); Mul(cT3, cRe, cFS, DIM); Mul(cT4, cIm, cF0, DIM); }
        PipeBarrier<PIPE_ALL>();
        Add(aImag, aT3, aT4, DIM); Adds(aReal, aReal, 0.0f, DIM); Adds(aImag, aImag, 0.0f, DIM);
        if (rb < p.rows) { Add(bImag, bT3, bT4, DIM); Adds(bReal, bReal, 0.0f, DIM); Adds(bImag, bImag, 0.0f, DIM); }
        if (rc < p.rows) { Add(cImag, cT3, cT4, DIM); Adds(cReal, cReal, 0.0f, DIM); Adds(cImag, cImag, 0.0f, DIM); }
        PipeBarrier<PIPE_ALL>();
        Cast(aBe, aReal, RoundMode::CAST_RINT, DIM); Cast(aBo, aImag, RoundMode::CAST_RINT, DIM);
        if (rb < p.rows) { Cast(bBe, bReal, RoundMode::CAST_RINT, DIM); Cast(bBo, bImag, RoundMode::CAST_RINT, DIM); }
        if (rc < p.rows) { Cast(cBe, cReal, RoundMode::CAST_RINT, DIM); Cast(cBo, cImag, RoundMode::CAST_RINT, DIM); }
        PipeBarrier<PIPE_ALL>();
        LocalTensor<int32_t> aRu = aBe.template ReinterpretCast<int32_t>();
        LocalTensor<int32_t> aIu = aBo.template ReinterpretCast<int32_t>();
        Muls(aIu, aIu, (int32_t)65536, DIM / 2);
        if (rb < p.rows) { LocalTensor<int32_t> bIu = bBo.template ReinterpretCast<int32_t>(); Muls(bIu, bIu, (int32_t)65536, DIM / 2); }
        if (rc < p.rows) { LocalTensor<int32_t> cIu = cBo.template ReinterpretCast<int32_t>(); Muls(cIu, cIu, (int32_t)65536, DIM / 2); }
        PipeBarrier<PIPE_ALL>();
        Add(aRu, aRu, aIu, DIM / 2);
        if (rb < p.rows) { LocalTensor<int32_t> bRu = bBe.template ReinterpretCast<int32_t>(); LocalTensor<int32_t> bIu = bBo.template ReinterpretCast<int32_t>(); Add(bRu, bRu, bIu, DIM / 2); }
        if (rc < p.rows) { LocalTensor<int32_t> cRu = cBe.template ReinterpretCast<int32_t>(); LocalTensor<int32_t> cIu = cBo.template ReinterpretCast<int32_t>(); Add(cRu, cRu, cIu, DIM / 2); }
        PipeBarrier<PIPE_ALL>();
        DataCopy(qG[(int64_t)ra * QDIM + 32], aBe, scatter);
        if (rb < p.rows) DataCopy(qG[(int64_t)rb * QDIM + 32], bBe, scatter);
        if (rc < p.rows) DataCopy(qG[(int64_t)rc * QDIM + 32], cBe, scatter);
        PipeBarrier<PIPE_ALL>();
    }
}

// Seven-row interleave enabled by the smaller tail-only tiles. Vector stages
// for seven independent rows share each barrier generation.
extern "C" __global__ __vector__ void indexer_rope_legacy(GM_ADDR qGm, GM_ADDR f0Gm, GM_ADDR f1Gm, GM_ADDR pGm) {
    PR p; readP((int32_t*)&p, pGm, 4);
    int blk = GetBlockIdx();
    TBuf<TPosition::VECCALC> buf;
    TPipe pipe;
    pipe.InitBuffer(buf, 181248);
    constexpr int QDIM = 1024;
    constexpr int DIM = 512;
    constexpr int ROWB = 25600;
    constexpr int NROW = 7;

    LocalTensor<bfloat16_t> row[NROW], be[NROW], bo[NROW];
    LocalTensor<int32_t> u32[NROW], ue[NROW], ui[NROW];
    LocalTensor<float> re[NROW], im[NROW], t1[NROW], t2[NROW], real[NROW], imag[NROW];
    LocalTensor<float> f0[NROW], fs[NROW], t3[NROW], t4[NROW];
    #pragma unroll
    for (int j = 0; j < NROW; ++j) {
        int base = j * ROWB;
        row[j] = buf.Get<bfloat16_t>()[base / 2];
        u32[j] = buf.Get<int32_t>()[base / 4];
        ue[j] = buf.Get<int32_t>()[(base + 1024) / 4];
        ui[j] = buf.Get<int32_t>()[(base + 2048) / 4];
        re[j] = buf.Get<float>()[(base + 3072) / 4];
        im[j] = buf.Get<float>()[(base + 5120) / 4];
        t1[j] = buf.Get<float>()[(base + 7168) / 4];
        t2[j] = buf.Get<float>()[(base + 9216) / 4];
        real[j] = buf.Get<float>()[(base + 11264) / 4];
        imag[j] = buf.Get<float>()[(base + 13312) / 4];
        f0[j] = buf.Get<float>()[(base + 15360) / 4];
        fs[j] = buf.Get<float>()[(base + 17408) / 4];
        t3[j] = buf.Get<float>()[(base + 19456) / 4];
        t4[j] = buf.Get<float>()[(base + 21504) / 4];
        be[j] = buf.Get<bfloat16_t>()[(base + 23552) / 2];
        bo[j] = buf.Get<bfloat16_t>()[(base + 24576) / 2];
    }
    LocalTensor<int32_t> mask = buf.Get<int32_t>()[179200 / 4];
    GlobalTensor<bfloat16_t> qG;
    qG.SetGlobalBuffer((__gm__ bfloat16_t*)qGm, (int64_t)p.rows * QDIM);
    GlobalTensor<float> f0G, f1G;
    f0G.SetGlobalBuffer((__gm__ float*)f0Gm, (int64_t)p.seqlen * DIM);
    f1G.SetGlobalBuffer((__gm__ float*)f1Gm, (int64_t)p.seqlen * DIM);
    for (int i = 0; i < DIM; ++i) mask.SetValue(i, (int32_t)0xFFFF);
    DataCopyParams gather{16, 2, 2, 0};
    DataCopyParams scatter{16, 2, 0, 2};
    const int step = p.ncore * NROW;
    for (int ra = blk; ra < p.rows; ra += step) {
        int rr[NROW];
        #pragma unroll
        for (int j = 0; j < NROW; ++j) {
            rr[j] = ra + j * p.ncore;
            if (rr[j] < p.rows) {
                int s = rr[j] % p.seqlen;
                DataCopy(row[j], qG[(int64_t)rr[j] * QDIM + 32], gather);
                DataCopy(f0[j], f0G[(int64_t)s * DIM], DIM);
                DataCopy(fs[j], f1G[(int64_t)s * DIM], DIM);
            }
        }
        PipeBarrier<PIPE_ALL>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            And(ue[j], u32[j], mask, DIM);
            ShiftRight(ui[j], u32[j], (int32_t)16, DIM / 2);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) And(ui[j], ui[j], mask, DIM);
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            Cast(re[j], ue[j].template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM);
            Cast(im[j], ui[j].template ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, DIM);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            Mul(t1[j], re[j], f0[j], DIM); Mul(t2[j], im[j], fs[j], DIM);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            Sub(real[j], t1[j], t2[j], DIM);
            Mul(t3[j], re[j], fs[j], DIM); Mul(t4[j], im[j], f0[j], DIM);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            Add(imag[j], t3[j], t4[j], DIM);
            Adds(real[j], real[j], 0.0f, DIM); Adds(imag[j], imag[j], 0.0f, DIM);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            Cast(be[j], real[j], RoundMode::CAST_RINT, DIM);
            Cast(bo[j], imag[j], RoundMode::CAST_RINT, DIM);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            LocalTensor<int32_t> iu = bo[j].template ReinterpretCast<int32_t>();
            Muls(iu, iu, (int32_t)65536, DIM / 2);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            LocalTensor<int32_t> ru = be[j].template ReinterpretCast<int32_t>();
            LocalTensor<int32_t> iu = bo[j].template ReinterpretCast<int32_t>();
            Add(ru, ru, iu, DIM / 2);
        }
        PipeBarrier<PIPE_ALL>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            DataCopy(qG[(int64_t)rr[j] * QDIM + 32], be[j], scatter);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// Direct interleaved complex rotation.  The host expands f0 to [cos, cos]
// and f1 to [-sin, sin] for every [real, imag] pair.  A single Gather swaps
// adjacent fp32 lanes, so the result is:
//   x * [cos, cos] + swap(x) * [-sin, sin]
// This avoids unpacking/repacking BF16 pairs through integer vector ops and
// shrinks one row's UB footprint from 25.6 KiB to 16 KiB, allowing 11 rows to
// share each vector barrier generation.
extern "C" __global__ __vector__ void indexer_rope_swap(GM_ADDR qGm, GM_ADDR f0Gm, GM_ADDR f1Gm, GM_ADDR pGm) {
    PR p; readP((int32_t*)&p, pGm, 4);
    int blk = GetBlockIdx();
    TBuf<TPosition::VECCALC> buf;
    TPipe pipe;
    constexpr int QDIM = 1024;
    constexpr int DIM = 512;
    constexpr int ROWB = 16384;
    constexpr int NROW = 11;
    constexpr int INDEX_BASE = NROW * ROWB;
    pipe.InitBuffer(buf, INDEX_BASE + DIM * (int)sizeof(uint32_t));

    LocalTensor<bfloat16_t> row[NROW], outB[NROW];
    LocalTensor<float> x[NROW], sw[NROW], t0[NROW], t1[NROW], out[NROW], f0[NROW], f1[NROW];
    #pragma unroll
    for (int j = 0; j < NROW; ++j) {
        int base = j * ROWB;
        row[j] = buf.Get<bfloat16_t>()[base / 2];
        x[j] = buf.Get<float>()[(base + 1024) / 4];
        sw[j] = buf.Get<float>()[(base + 3072) / 4];
        t0[j] = buf.Get<float>()[(base + 5120) / 4];
        t1[j] = buf.Get<float>()[(base + 7168) / 4];
        out[j] = buf.Get<float>()[(base + 9216) / 4];
        f0[j] = buf.Get<float>()[(base + 11264) / 4];
        f1[j] = buf.Get<float>()[(base + 13312) / 4];
        outB[j] = buf.Get<bfloat16_t>()[(base + 15360) / 2];
    }
    LocalTensor<uint32_t> swapIdx = buf.Get<uint32_t>()[INDEX_BASE / 4];
    for (int i = 0; i < DIM; ++i) swapIdx.SetValue(i, (uint32_t)((i ^ 1) * sizeof(float)));

    GlobalTensor<bfloat16_t> qG;
    qG.SetGlobalBuffer((__gm__ bfloat16_t*)qGm, (int64_t)p.rows * QDIM);
    GlobalTensor<float> f0G, f1G;
    f0G.SetGlobalBuffer((__gm__ float*)f0Gm, (int64_t)p.seqlen * DIM);
    f1G.SetGlobalBuffer((__gm__ float*)f1Gm, (int64_t)p.seqlen * DIM);
    DataCopyParams gather{16, 2, 2, 0};
    DataCopyParams scatter{16, 2, 0, 2};
    const int step = p.ncore * NROW;
    for (int ra = blk; ra < p.rows; ra += step) {
        int rr[NROW];
        #pragma unroll
        for (int j = 0; j < NROW; ++j) {
            rr[j] = ra + j * p.ncore;
            if (rr[j] < p.rows) {
                int s = rr[j] % p.seqlen;
                DataCopy(row[j], qG[(int64_t)rr[j] * QDIM + 32], gather);
                DataCopy(f0[j], f0G[(int64_t)s * DIM], DIM);
                DataCopy(f1[j], f1G[(int64_t)s * DIM], DIM);
            }
        }
        PipeBarrier<PIPE_ALL>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            Cast(x[j], row[j], RoundMode::CAST_NONE, DIM);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            Gather(sw[j], x[j], swapIdx, 0, DIM);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            Mul(t0[j], x[j], f0[j], DIM);
            Mul(t1[j], sw[j], f1[j], DIM);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            Add(out[j], t0[j], t1[j], DIM);
        }
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            Cast(outB[j], out[j], RoundMode::CAST_RINT, DIM);
        }
        PipeBarrier<PIPE_ALL>();
        #pragma unroll
        for (int j = 0; j < NROW; ++j) if (rr[j] < p.rows) {
            DataCopy(qG[(int64_t)rr[j] * QDIM + 32], outB[j], scatter);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// ================= kernel 3: weights mm + exact scale =================
struct PW { int32_t M, N, K, ncore, mchunk, msub; float scale; };
extern "C" __global__ __aicore__ void indexer_weights(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm,
    GM_ADDR tilingGm, GM_ADDR pGm) {
    if ASCEND_IS_AIV { return; }
    PW p; readP((int32_t*)&p, pGm, 7);
    int blk = GetBlockIdx();
    AscendC::tiling::TCubeTiling tc; readTiling(tc, tilingGm);
    TPipe pipe;
    MatmulImpl<AType, BType, CType, BiasType, TILING,
        MatmulCallBackFunc<nullptr, nullptr, nullptr>,
        AscendC::Impl::Detail::NBuffer33MatmulPolicy> mm;
    mm.Init(&tc, &pipe);
    GlobalTensor<bfloat16_t> aG, bG, cG;
    aG.SetGlobalBuffer((__gm__ bfloat16_t*)aGm, (int64_t)p.M * p.K);
    bG.SetGlobalBuffer((__gm__ bfloat16_t*)bGm, (int64_t)p.N * p.K);
    cG.SetGlobalBuffer((__gm__ bfloat16_t*)cGm, (int64_t)p.M * p.N);
    int mc = p.mchunk / p.msub;
    mm.SetOrgShape(mc, p.N, p.K, p.K, p.N);
    int nchunk = (p.M + p.mchunk - 1) / p.mchunk;
    mm.SetTensorB(bG, true);
    for (int c = blk; c < nchunk; c += p.ncore) {
        int64_t row0 = (int64_t)c * p.mchunk;
        for (int s = 0; s < p.msub; ++s) {
            mm.SetTensorA(aG[(row0 + (int64_t)s * mc) * p.K]);
            mm.IterateAll(cG[(row0 + (int64_t)s * mc) * p.N]);
        }
    }
    mm.End();
    PipeBarrier<PIPE_ALL>();
}

// ================= kernel 3b: weights scale (separate launch: mm GM writes need kernel-boundary sync)
struct PS { int32_t rows, ncore, N; float scale; };
extern "C" __global__ __vector__ void indexer_scale(GM_ADDR cGm, GM_ADDR pGm) {
    PS p; readP((int32_t*)&p, pGm, 4);
    int blk = GetBlockIdx();
    TBuf<TPosition::VECCALC> buf;
    TPipe pipe;
    pipe.InitBuffer(buf, 768);
    LocalTensor<bfloat16_t> srow = buf.Get<bfloat16_t>()[0];
    LocalTensor<float> srowF = buf.Get<float>()[128];
    GlobalTensor<bfloat16_t> cG;
    cG.SetGlobalBuffer((__gm__ bfloat16_t*)cGm, (int64_t)p.rows * p.N);
    for (int r = blk; r < p.rows; r += p.ncore) {
        DataCopyPad(srow, cG[r * p.N], DataCopyParams{1, (uint16_t)(p.N * 2), 0, 0}, DataCopyPadParams(false, 0, 0, 0));
        PipeBarrier<PIPE_ALL>();
        Cast(srowF, srow, RoundMode::CAST_NONE, p.N);
        PipeBarrier<PIPE_ALL>();
        Muls(srowF, srowF, p.scale, p.N);
        PipeBarrier<PIPE_ALL>();
        Cast(srow, srowF, RoundMode::CAST_RINT, p.N);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(cG[r * p.N], srow, DataCopyParams{1, (uint16_t)(p.N * 2), 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
}

// ================= kernel 4: einsum mm (M=332800 N=650 K=64, C stride 672) =================
// one launch per batch (B fixed per launch): multi-core + in-loop SetTensorB switch races,
// so the host launches this once per kv_cache batch with batch index.
struct PE { int32_t M, N, K, ncore, mchunk, msub, cstride, perB, batch; };
extern "C" __global__ __aicore__ void indexer_es(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm,
    GM_ADDR tilingGm, GM_ADDR pGm) {
    if ASCEND_IS_AIV { return; }
    PE p; readP((int32_t*)&p, pGm, 9);
    int blk = GetBlockIdx();
    AscendC::tiling::TCubeTiling tc; readTiling(tc, tilingGm);
    TPipe pipe;
    MatmulImpl<AType, BType, CType, BiasType, TILING,
        MatmulCallBackFunc<nullptr, nullptr, nullptr>,
        AscendC::Impl::Detail::NBuffer33MatmulPolicy> mm;
    mm.Init(&tc, &pipe);
    GlobalTensor<bfloat16_t> aG, bG, cG;
    aG.SetGlobalBuffer((__gm__ bfloat16_t*)aGm, (int64_t)p.M * p.K);
    bG.SetGlobalBuffer((__gm__ bfloat16_t*)bGm, (int64_t)p.perB * p.N * p.K);
    cG.SetGlobalBuffer((__gm__ bfloat16_t*)cGm, (int64_t)p.M * p.cstride);
    int mc = p.mchunk / p.msub;
    mm.SetOrgShape(mc, p.N, p.K, p.K, p.cstride);
    int nchunk = (p.M + p.mchunk - 1) / p.mchunk;
    int lastBatch = -1;
    for (int c = blk; c < nchunk; c += p.ncore) {
        int64_t row0 = (int64_t)c * p.mchunk;
        int batch = (int)(row0 / p.perB);
        if (batch != lastBatch) {
            PipeBarrier<PIPE_ALL>();
            mm.SetTensorB(bG[(int64_t)batch * p.N * p.K], true);
            lastBatch = batch;
        }
        int nTail = p.N;
        if (p.batch == 0) {
            int localRow = (int)(row0 % p.perB);
            int lastSeq = (localRow + p.mchunk - 1) / 16;
            int causalN = (lastSeq + 1) / 4;
            nTail = causalN;
            if (nTail > p.N) nTail = p.N;
        }
        for (int s = 0; s < p.msub; ++s) {
            mm.SetTail(mc, nTail, p.K);
            mm.SetTensorA(aG[(row0 + (int64_t)s * mc) * p.K]);
            mm.IterateAll(cG[(row0 + (int64_t)s * mc) * p.cstride]);
        }
    }
    mm.End();
    PipeBarrier<PIPE_ALL>();
}
// ================= kernel 5: reduce v6 (3-row interleaved, HS=656, in-place mask) =================
// es [M=rows*16, 672] bf16 (padding lanes 650..671 are zero) ; w [rows,16] bf16 ; score [rows,672] fp32
// Per row only two UB buffers: aAccB (bf16, raw es in / bf16 rounding out) and aEsF (f32, compute).
// GM reads use DataCopyParams(16, 41, 1, 0): 16 heads x 656 bf16 (41*32B), skipping 32B between heads.
// bf16(w * 2^-5) == bf16(w) * 2^-5 exactly (power-of-2 scale), so multiplying by wF*scale is
// bit-identical to the old separate scale kernel followed by reduce.
// Tree-sum: pairs (h,h+8),(h,h+4),(h,h+2),(h,h+1) accumulated in-place in esF; three rows processed
// per iteration (independent chains share barrier generations -> 1/3 barrier count per row).
// Same addition order as the v3 wide tree, so results are bit-exact.
// Once the tail mask no longer needs the BF16 area, the next three rows are prefetched there while
// the current FP32 score rows drain through MTE3; the loop-end barrier joins both directions.
struct PZ { int32_t rows, ncore, seqlen, H, N, cstride, ratio, start_pos, mode; };
extern "C" __global__ __vector__ void indexer_reduce(GM_ADDR esGm, GM_ADDR wGm, GM_ADDR scoreGm, GM_ADDR pGm) {
    PZ p; readP((int32_t*)&p, pGm, 9);
    int blk = GetBlockIdx();
    TBuf<TPosition::VECCALC> buf;
    TPipe pipe;
    pipe.InitBuffer(buf, 193824);
    constexpr int HS = 672;
    constexpr int RSTR = 64608;
    LocalTensor<bfloat16_t> bA = buf.Get<bfloat16_t>()[0];
    LocalTensor<float> fA = buf.Get<float>()[21504 / 4];
    LocalTensor<bfloat16_t> wBA = buf.Get<bfloat16_t>()[64512 / 2];
    LocalTensor<float> wFA = buf.Get<float>()[64544 / 4];
    LocalTensor<bfloat16_t> bB = buf.Get<bfloat16_t>()[64608 / 2];
    LocalTensor<float> fB = buf.Get<float>()[86112 / 4];
    LocalTensor<bfloat16_t> wBB = buf.Get<bfloat16_t>()[129120 / 2];
    LocalTensor<float> wFB = buf.Get<float>()[129152 / 4];
    LocalTensor<bfloat16_t> bC = buf.Get<bfloat16_t>()[129216 / 2];
    LocalTensor<float> fC = buf.Get<float>()[150720 / 4];
    LocalTensor<bfloat16_t> wBC = buf.Get<bfloat16_t>()[193728 / 2];
    LocalTensor<float> wFC = buf.Get<float>()[193760 / 4];
    GlobalTensor<bfloat16_t> esG, wG;
    esG.SetGlobalBuffer((__gm__ bfloat16_t*)esGm, (int64_t)p.rows * p.H * p.cstride);
    wG.SetGlobalBuffer((__gm__ bfloat16_t*)wGm, (int64_t)p.rows * p.H);
    GlobalTensor<float> scoreG;
    scoreG.SetGlobalBuffer((__gm__ float*)scoreGm, (int64_t)p.rows * p.cstride);
    constexpr float kScale = 0.03125f;
    const int step = p.ncore * 3;
    bool inputReady = false;
    for (int ra = blk; ra < p.rows; ra += step) {
        int rb = ra + p.ncore, rc = ra + 2 * p.ncore;
        int sA = ra % p.seqlen;
        int thrA = p.start_pos == 0 ? (sA + 1) >> 2 : p.N;
        int thrB2 = thrA, thrC = thrA;
        int spanA = thrA > 0 ? ((thrA + 15) / 16) * 16 : 0;
        int spanB = spanA, spanC = spanA;
        if (rb < p.rows) {
            int sB2 = rb % p.seqlen;
            thrB2 = p.start_pos == 0 ? (sB2 + 1) >> 2 : p.N;
            spanB = thrB2 > 0 ? ((thrB2 + 15) / 16) * 16 : 0;
        }
        if (rc < p.rows) {
            int sC = rc % p.seqlen;
            thrC = p.start_pos == 0 ? (sC + 1) >> 2 : p.N;
            spanC = thrC > 0 ? ((thrC + 15) / 16) * 16 : 0;
        }
        if (!inputReady) {
            DataCopy(wBA, wG[ra * p.H], 16);
            if (spanA > 0) {
                DataCopy(bA, esG[(int64_t)ra * p.H * p.cstride], DataCopyParams{
                    (uint16_t)p.H, (uint16_t)(spanA / 16), (uint16_t)((HS - spanA) / 16), 0});
            }
            if (rb < p.rows) {
                DataCopy(wBB, wG[rb * p.H], 16);
                if (spanB > 0) {
                    DataCopy(bB, esG[(int64_t)rb * p.H * p.cstride], DataCopyParams{
                        (uint16_t)p.H, (uint16_t)(spanB / 16), (uint16_t)((HS - spanB) / 16), 0});
                }
            }
            if (rc < p.rows) {
                DataCopy(wBC, wG[rc * p.H], 16);
                if (spanC > 0) {
                    DataCopy(bC, esG[(int64_t)rc * p.H * p.cstride], DataCopyParams{
                        (uint16_t)p.H, (uint16_t)(spanC / 16), (uint16_t)((HS - spanC) / 16), 0});
                }
            }
            PipeBarrier<PIPE_ALL>();
        }
        if (spanA > 0) Cast(fA, bA, RoundMode::CAST_NONE, p.H * spanA);
        Cast(wFA, wBA, RoundMode::CAST_NONE, 16);
        if (rb < p.rows) { if (spanB > 0) Cast(fB, bB, RoundMode::CAST_NONE, p.H * spanB); Cast(wFB, wBB, RoundMode::CAST_NONE, 16); }
        if (rc < p.rows) { if (spanC > 0) Cast(fC, bC, RoundMode::CAST_NONE, p.H * spanC); Cast(wFC, wBC, RoundMode::CAST_NONE, 16); }
        PipeBarrier<PIPE_ALL>();
        if (spanA > 0) Maxs(fA, fA, (float)0.0f, p.H * spanA);
        if (rb < p.rows && spanB > 0) Maxs(fB, fB, (float)0.0f, p.H * spanB);
        if (rc < p.rows && spanC > 0) Maxs(fC, fC, (float)0.0f, p.H * spanC);
        PipeBarrier<PIPE_V>();
        if (spanA > 0) {
            for (int h = 0; h < p.H; ++h) Muls(fA[h * spanA], fA[h * spanA], wFA.GetValue(h) * kScale, spanA);
        }
        if (rb < p.rows && spanB > 0) {
            for (int h = 0; h < p.H; ++h) Muls(fB[h * spanB], fB[h * spanB], wFB.GetValue(h) * kScale, spanB);
        }
        if (rc < p.rows && spanC > 0) {
            for (int h = 0; h < p.H; ++h) Muls(fC[h * spanC], fC[h * spanC], wFC.GetValue(h) * kScale, spanC);
        }
        PipeBarrier<PIPE_ALL>();
        if ((p.mode & 1) == 0) {
        if (spanA > 0) Cast(bA, fA, RoundMode::CAST_RINT, p.H * spanA);
        if (rb < p.rows && spanB > 0) Cast(bB, fB, RoundMode::CAST_RINT, p.H * spanB);
        if (rc < p.rows && spanC > 0) Cast(bC, fC, RoundMode::CAST_RINT, p.H * spanC);
        PipeBarrier<PIPE_ALL>();
        if (spanA > 0) Cast(fA, bA, RoundMode::CAST_NONE, p.H * spanA);
        if (rb < p.rows && spanB > 0) Cast(fB, bB, RoundMode::CAST_NONE, p.H * spanB);
        if (rc < p.rows && spanC > 0) Cast(fC, bC, RoundMode::CAST_NONE, p.H * spanC);
        PipeBarrier<PIPE_ALL>();
        }
        if (spanA > 0) Add(fA[0], fA[0], fA[8 * spanA], 8 * spanA);
        if (rb < p.rows && spanB > 0) Add(fB[0], fB[0], fB[8 * spanB], 8 * spanB);
        if (rc < p.rows && spanC > 0) Add(fC[0], fC[0], fC[8 * spanC], 8 * spanC);
        PipeBarrier<PIPE_V>();
        if (spanA > 0) Add(fA[0], fA[0], fA[4 * spanA], 4 * spanA);
        if (rb < p.rows && spanB > 0) Add(fB[0], fB[0], fB[4 * spanB], 4 * spanB);
        if (rc < p.rows && spanC > 0) Add(fC[0], fC[0], fC[4 * spanC], 4 * spanC);
        PipeBarrier<PIPE_V>();
        if (spanA > 0) Add(fA[0], fA[0], fA[2 * spanA], 2 * spanA);
        if (rb < p.rows && spanB > 0) Add(fB[0], fB[0], fB[2 * spanB], 2 * spanB);
        if (rc < p.rows && spanC > 0) Add(fC[0], fC[0], fC[2 * spanC], 2 * spanC);
        PipeBarrier<PIPE_V>();
        if (spanA > 0) Add(fA[0], fA[0], fA[spanA], spanA);
        if (rb < p.rows && spanB > 0) Add(fB[0], fB[0], fB[spanB], spanB);
        if (rc < p.rows && spanC > 0) Add(fC[0], fC[0], fC[spanC], spanC);
        PipeBarrier<PIPE_ALL>();
        if ((p.mode & 2) == 0) {
        int sumA = spanA < p.N ? spanA : p.N;
        int sumB = spanB < p.N ? spanB : p.N;
        int sumC = spanC < p.N ? spanC : p.N;
        if (sumA > 0) Cast(bA[0], fA[0], RoundMode::CAST_RINT, sumA);
        if (rb < p.rows && sumB > 0) Cast(bB[0], fB[0], RoundMode::CAST_RINT, sumB);
        if (rc < p.rows && sumC > 0) Cast(bC[0], fC[0], RoundMode::CAST_RINT, sumC);
        PipeBarrier<PIPE_ALL>();
        if (sumA > 0) Cast(fA[0], bA[0], RoundMode::CAST_NONE, sumA);
        if (rb < p.rows && sumB > 0) Cast(fB[0], bB[0], RoundMode::CAST_NONE, sumB);
        if (rc < p.rows && sumC > 0) Cast(fC[0], bC[0], RoundMode::CAST_NONE, sumC);
        PipeBarrier<PIPE_ALL>();
        }
        if (p.start_pos == 0) {
            if ((p.mode & 4) != 0) {
                // Vector destinations must remain 32B aligned on c220.  Clear
                // from the preceding 16-float boundary, then restore at most
                // 15 valid values from the rounded BF16 buffer.
                int baseA = thrA & ~15;
                int baseB = thrB2 & ~15;
                int baseC = thrC & ~15;
                if (baseA < p.N) Duplicate(fA[baseA], (float)-1e30f, p.N - baseA);
                if (rb < p.rows && baseB < p.N) Duplicate(fB[baseB], (float)-1e30f, p.N - baseB);
                if (rc < p.rows && baseC < p.N) Duplicate(fC[baseC], (float)-1e30f, p.N - baseC);
                PipeBarrier<PIPE_V>();
                if (thrA > baseA) Cast(fA[baseA], bA[baseA], RoundMode::CAST_NONE, thrA - baseA);
                if (rb < p.rows && thrB2 > baseB) Cast(fB[baseB], bB[baseB], RoundMode::CAST_NONE, thrB2 - baseB);
                if (rc < p.rows && thrC > baseC) Cast(fC[baseC], bC[baseC], RoundMode::CAST_NONE, thrC - baseC);
            } else {
                if (thrA < p.N) Duplicate(fA[0], (float)-1e30f, p.N);
                if (rb < p.rows && thrB2 < p.N) Duplicate(fB[0], (float)-1e30f, p.N);
                if (rc < p.rows && thrC < p.N) Duplicate(fC[0], (float)-1e30f, p.N);
                PipeBarrier<PIPE_ALL>();
                if (thrA > 0) Cast(fA[0], bA[0], RoundMode::CAST_NONE, thrA);
                if (rb < p.rows && thrB2 > 0) Cast(fB[0], bB[0], RoundMode::CAST_NONE, thrB2);
                if (rc < p.rows && thrC > 0) Cast(fC[0], bC[0], RoundMode::CAST_NONE, thrC);
            }
        }
        // Only vector writes to fA/fB/fC and tail restores are outstanding;
        // the earlier MTE work has already been joined.
        PipeBarrier<PIPE_V>();
        int nextA = ra + step;
        bool hasNext = nextA < p.rows;
        if (hasNext) {
            int nextB = nextA + p.ncore;
            int nextC = nextA + 2 * p.ncore;
            int nextThrA = p.start_pos == 0 ? ((nextA % p.seqlen) + 1) >> 2 : p.N;
            int nextSpanA = nextThrA > 0 ? ((nextThrA + 15) / 16) * 16 : 0;
            DataCopy(wBA, wG[nextA * p.H], 16);
            if (nextSpanA > 0) {
                DataCopy(bA, esG[(int64_t)nextA * p.H * p.cstride], DataCopyParams{
                    (uint16_t)p.H, (uint16_t)(nextSpanA / 16), (uint16_t)((HS - nextSpanA) / 16), 0});
            }
            if (nextB < p.rows) {
                int nextThrB = p.start_pos == 0 ? ((nextB % p.seqlen) + 1) >> 2 : p.N;
                int nextSpanB = nextThrB > 0 ? ((nextThrB + 15) / 16) * 16 : 0;
                DataCopy(wBB, wG[nextB * p.H], 16);
                if (nextSpanB > 0) {
                    DataCopy(bB, esG[(int64_t)nextB * p.H * p.cstride], DataCopyParams{
                        (uint16_t)p.H, (uint16_t)(nextSpanB / 16), (uint16_t)((HS - nextSpanB) / 16), 0});
                }
            }
            if (nextC < p.rows) {
                int nextThrC = p.start_pos == 0 ? ((nextC % p.seqlen) + 1) >> 2 : p.N;
                int nextSpanC = nextThrC > 0 ? ((nextThrC + 15) / 16) * 16 : 0;
                DataCopy(wBC, wG[nextC * p.H], 16);
                if (nextSpanC > 0) {
                    DataCopy(bC, esG[(int64_t)nextC * p.H * p.cstride], DataCopyParams{
                        (uint16_t)p.H, (uint16_t)(nextSpanC / 16), (uint16_t)((HS - nextSpanC) / 16), 0});
                }
            }
        }
        DataCopyPad(scoreG[(int64_t)ra * p.cstride], fA[0], DataCopyParams{1, (uint16_t)(p.N * 4), 0, 0});
        if (rb < p.rows) DataCopyPad(scoreG[(int64_t)rb * p.cstride], fB[0], DataCopyParams{1, (uint16_t)(p.N * 4), 0, 0});
        if (rc < p.rows) DataCopyPad(scoreG[(int64_t)rc * p.cstride], fC[0], DataCopyParams{1, (uint16_t)(p.N * 4), 0, 0});
        PipeBarrier<PIPE_ALL>();
        inputReady = hasNext;
    }
}

// ================= kernel 6: topk + post mask -> int64 (OUTTER=32, no m32 scratch) =================
// score rows already contain -1e30 at causally-masked positions (written by reduce), so TopK can
// only select valid positions while a row has >= K valid entries.  When every row in a chunk has
// thr=(s+1)/ratio >= K the whole post-mask chain is skipped (out = idx [+ offset]).
// Post-mask computed in place on idx with a single scratch (thrB):
//   sign = (idx_raw - thr) >> 31;  // valid=-1, invalid=0
//   out = ((idx_raw + offset + 1) & sign) - 1
// This preserves valid indices and maps every invalid index to -1 without a
// clamp/multiply chain.
// OUTTER=32 must keep buf + TopK stack (tmpLocalSize) <= UB, so out64 is the tail.
struct PT { int32_t rows, ncore, seqlen, ratio, start_pos, K, OUTTER, INNER; int32_t N, offset; };

extern "C" __global__ __vector__ void indexer_topk(GM_ADDR srcGm, GM_ADDR outGm,
    GM_ADDR tilingGm, GM_ADDR pGm) {
    PT p; readP((int32_t*)&p, pGm, 10);
    if (p.OUTTER != 32 || p.INNER != 672 || p.K != 128) return;  // config guard (buffers sized for these)
    int blk = GetBlockIdx();
    constexpr int TO = 32;
    // byte offsets: src 0..86016 | val 86016..102400 | idx 102400..118784 | finish 118784..118816
    // thrB 118816..135200 | out64 135200..167968  (total 167968; TopK stack ~13440 fits in UB)
    TBuf<TPosition::VECCALC> buf;
    TPipe pipe;
    pipe.InitBuffer(buf, 167968);
    LocalTensor<float> src = buf.Get<float>()[0];
    LocalTensor<float> val = buf.Get<float>()[86016 / 4];
    LocalTensor<int32_t> idx = buf.Get<int32_t>()[102400 / 4];
    LocalTensor<bool> finish = buf.Get<bool>()[118784];
    LocalTensor<int32_t> thrB = buf.Get<int32_t>()[118816 / 4];
    LocalTensor<int64_t> out64 = buf.Get<int64_t>()[135200 / 8];
    GlobalTensor<float> sG;
    sG.SetGlobalBuffer((__gm__ float*)srcGm, (int64_t)p.rows * p.INNER);
    GlobalTensor<int64_t> oG;
    oG.SetGlobalBuffer((__gm__ int64_t*)outGm, (int64_t)p.rows * p.K);
    AscendC::tiling::TopkTiling tilings[18];
    uint32_t tilingLoadedMask = 0;
    const __gm__ int32_t* tg = (const __gm__ int32_t*)tilingGm;
    int nchunk = (p.rows + TO - 1) / TO;
    bool srcReady = false;
    for (int c = blk; c < nchunk; c += p.ncore) {
        int64_t row0 = (int64_t)c * TO;
        int valid = (p.rows - row0 < TO) ? (int)(p.rows - row0) : TO;
        int maxThr = p.N;
        if (p.start_pos == 0) {
            int lastRow = (int)row0 + valid - 1;
            maxThr = (int)row0 / p.seqlen != lastRow / p.seqlen ? p.N :
                     ((lastRow % p.seqlen) + 1) >> 2;
        }
        int bucket = maxThr <= 128 ? 0 : maxThr <= 640 ? (((maxThr + 31) >> 5) - 4) : 17;
        constexpr int innerByBucket[18] = {
            128, 160, 192, 224, 256, 288, 320, 352, 384,
            416, 448, 480, 512, 544, 576, 608, 640, 672};
        const uint32_t bucketBit = (uint32_t)1 << bucket;
        if ((tilingLoadedMask & bucketBit) == 0) {
            int32_t* td = (int32_t*)&tilings[bucket];
            for (int i = 0; i < (int)(sizeof(AscendC::tiling::TopkTiling) / 4); ++i) {
                td[i] = tg[bucket * 64 + i];
            }
            tilingLoadedMask |= bucketBit;
        }
        int inner = innerByBucket[bucket];
        int dataN = inner == 672 ? p.N : inner;
        if (!srcReady) {
            DataCopy(src, sG[row0 * p.INNER], DataCopyParams{
                (uint16_t)valid, (uint16_t)(inner / 8), (uint16_t)((p.INNER - inner) / 8), 0});
            PipeBarrier<PIPE_ALL>();
        }
        TopK<float>(val, idx, src, idx, finish, p.K, tilings[bucket], {TO, inner, dataN}, true);
        PipeBarrier<PIPE_ALL>();
        int nextChunk = c + p.ncore;
        bool hasNext = nextChunk < nchunk;
        if (hasNext) {
            int64_t nextRow0 = (int64_t)nextChunk * TO;
            int nextValid = (p.rows - nextRow0 < TO) ? (int)(p.rows - nextRow0) : TO;
            int nextMaxThr = p.N;
            if (p.start_pos == 0) {
                int nextLastRow = (int)nextRow0 + nextValid - 1;
                nextMaxThr = (int)nextRow0 / p.seqlen != nextLastRow / p.seqlen ? p.N :
                             ((nextLastRow % p.seqlen) + 1) >> 2;
            }
            int nextBucket = nextMaxThr <= 128 ? 0 : nextMaxThr <= 640 ?
                             (((nextMaxThr + 31) >> 5) - 4) : 17;
            int nextInner = innerByBucket[nextBucket];
            DataCopy(src, sG[nextRow0 * p.INNER], DataCopyParams{
                (uint16_t)nextValid, (uint16_t)(nextInner / 8),
                (uint16_t)((p.INNER - nextInner) / 8), 0});
        }
        int wwide = p.K * valid;
        if (p.start_pos != 0) {
            if (p.offset != 0) {
                Adds(idx, idx, (int32_t)p.offset, wwide);
                PipeBarrier<PIPE_V>();
            }
            Cast(out64, idx, RoundMode::CAST_NONE, wwide);
            PipeBarrier<PIPE_ALL>();
        } else {
            int lastRow = (int)row0 + valid - 1;
            bool need = (int)row0 / p.seqlen != lastRow / p.seqlen ||
                        (((((int)row0 % p.seqlen) + 1) >> 2) < p.K);
            if (need) {
                for (int r = 0; r < valid; ++r) {
                    int row = (int)(row0 + r);
                    int thr = ((row % p.seqlen) + 1) >> 2;
                    Duplicate(thrB[r * p.K], thr, p.K);
                }
                PipeBarrier<PIPE_V>();
                Sub(thrB, idx, thrB, wwide);
                PipeBarrier<PIPE_V>();
                ShiftRight(thrB, thrB, (int32_t)31, wwide);
                PipeBarrier<PIPE_V>();
                if (p.offset != 0) {
                    Adds(idx, idx, (int32_t)p.offset, wwide);
                    PipeBarrier<PIPE_V>();
                }
                Adds(idx, idx, (int32_t)1, wwide);
                PipeBarrier<PIPE_V>();
                // c220 CLike And<int32_t> consumes a 16-bit lane count.
                And(idx, idx, thrB, wwide * 2);
                PipeBarrier<PIPE_V>();
                Adds(idx, idx, (int32_t)-1, wwide);
                PipeBarrier<PIPE_V>();
                Cast(out64, idx, RoundMode::CAST_NONE, wwide);
                PipeBarrier<PIPE_ALL>();
            } else {
                if (p.offset != 0) {
                    Adds(idx, idx, (int32_t)p.offset, wwide);
                    PipeBarrier<PIPE_V>();
                }
                Cast(out64, idx, RoundMode::CAST_NONE, wwide);
                PipeBarrier<PIPE_ALL>();
            }
        }
        if (valid == TO) {
            DataCopy(oG[row0 * p.K], out64, wwide);
        } else {
            for (int r = 0; r < valid; ++r) {
                DataCopy(oG[(row0 + r) * p.K], out64[r * p.K], p.K);
            }
        }
        PipeBarrier<PIPE_ALL>();
        srcReady = hasNext;
    }
}

#ifndef __CCE_KT_TEST__
extern "C" void indexer_qlin_do(uint32_t n, void* l, void* s, uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* t, uint8_t* p) {
    indexer_qlin<<<n, l, s>>>(a, b, c, t, p);
}
extern "C" void indexer_rope_do(uint32_t n, void* l, void* s, uint8_t* q, uint8_t* f0, uint8_t* f1, uint8_t* p) {
    indexer_rope_legacy<<<n, l, s>>>(q, f0, f1, p);
}
extern "C" void indexer_rope_swap_do(uint32_t n, void* l, void* s, uint8_t* q, uint8_t* f0, uint8_t* f1, uint8_t* p) {
    indexer_rope_swap<<<n, l, s>>>(q, f0, f1, p);
}
extern "C" void indexer_weights_do(uint32_t n, void* l, void* s, uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* t, uint8_t* p) {
    indexer_weights<<<n, l, s>>>(a, b, c, t, p);
}
extern "C" void indexer_scale_do(uint32_t n, void* l, void* s, uint8_t* c, uint8_t* p) {
    indexer_scale<<<n, l, s>>>(c, p);
}
extern "C" void indexer_es_do(uint32_t n, void* l, void* s, uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* t, uint8_t* p) {
    indexer_es<<<n, l, s>>>(a, b, c, t, p);
}
extern "C" __global__ __aicore__ void indexer_es2(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm,
    GM_ADDR tilingGm, GM_ADDR pGm) {
    if ASCEND_IS_AIV { return; }
    PE p; readP((int32_t*)&p, pGm, 9);
    int blk = GetBlockIdx();
    AscendC::tiling::TCubeTiling tc; readTiling(tc, tilingGm);
    TPipe pipe;
    MatmulImpl<AType, BType, CType, BiasType, TILING2,
        MatmulCallBackFunc<nullptr, nullptr, nullptr>,
        AscendC::Impl::Detail::NBuffer33MatmulPolicy> mm;
    mm.Init(&tc, &pipe);
    GlobalTensor<bfloat16_t> aG, bG, cG;
    aG.SetGlobalBuffer((__gm__ bfloat16_t*)aGm, (int64_t)p.M * p.K);
    bG.SetGlobalBuffer((__gm__ bfloat16_t*)bGm, (int64_t)p.perB * p.N * p.K);
    cG.SetGlobalBuffer((__gm__ bfloat16_t*)cGm, (int64_t)p.M * p.cstride);
    int mc = p.mchunk / p.msub;
    mm.SetOrgShape(mc, p.N, p.K, p.K, p.cstride);
    int nchunk = (p.M + p.mchunk - 1) / p.mchunk;
    int lastBatch = -1;
    for (int c = blk; c < nchunk; c += p.ncore) {
        int64_t row0 = (int64_t)c * p.mchunk;
        int batch = (int)(row0 / p.perB);
        if (batch != lastBatch) {
            mm.SetTensorB(bG[(int64_t)batch * p.N * p.K], true);
            lastBatch = batch;
        }
        for (int s = 0; s < p.msub; ++s) {
            mm.SetTensorA(aG[(row0 + (int64_t)s * mc) * p.K]);
            mm.IterateAll(cG[(row0 + (int64_t)s * mc) * p.cstride]);
        }
        PipeBarrier<PIPE_ALL>();
    }
    mm.End();
    PipeBarrier<PIPE_ALL>();
}
extern "C" void indexer_es2_do(uint32_t n, void* l, void* s, uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* t, uint8_t* p) {
    indexer_es2<<<n, l, s>>>(a, b, c, t, p);
}
extern "C" __global__ __aicore__ void indexer_es3(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm,
    GM_ADDR tilingGm, GM_ADDR pGm) {
    if ASCEND_IS_AIV { return; }
    PE p; readP((int32_t*)&p, pGm, 9);
    int blk = GetBlockIdx();
    AscendC::tiling::TCubeTiling tc; readTiling(tc, tilingGm);
    TPipe pipe;
    MatmulImpl<AType, BType, CType, BiasType, TILING,
        MatmulCallBackFunc<nullptr, nullptr, nullptr>,
        AscendC::Impl::Detail::SplitNMatmulPolicy> mm;
    mm.Init(&tc, &pipe);
    GlobalTensor<bfloat16_t> aG, bG, cG;
    aG.SetGlobalBuffer((__gm__ bfloat16_t*)aGm, (int64_t)p.M * p.K);
    bG.SetGlobalBuffer((__gm__ bfloat16_t*)bGm, (int64_t)p.perB * p.N * p.K);
    cG.SetGlobalBuffer((__gm__ bfloat16_t*)cGm, (int64_t)p.M * p.cstride);
    int mc = p.mchunk / p.msub;
    mm.SetOrgShape(mc, p.N, p.K, p.K, p.cstride);
    int nchunk = (p.M + p.mchunk - 1) / p.mchunk;
    int lastBatch = -1;
    for (int c = blk; c < nchunk; c += p.ncore) {
        int64_t row0 = (int64_t)c * p.mchunk;
        int batch = (int)(row0 / p.perB);
        if (batch != lastBatch) {
            mm.SetTensorB(bG[(int64_t)batch * p.N * p.K], true);
            lastBatch = batch;
        }
        for (int s = 0; s < p.msub; ++s) {
            mm.SetTensorA(aG[(row0 + (int64_t)s * mc) * p.K]);
            mm.IterateAll(cG[(row0 + (int64_t)s * mc) * p.cstride]);
        }
        PipeBarrier<PIPE_ALL>();
    }
    mm.End();
    PipeBarrier<PIPE_ALL>();
}
extern "C" void indexer_es3_do(uint32_t n, void* l, void* s, uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* t, uint8_t* p) {
    indexer_es3<<<n, l, s>>>(a, b, c, t, p);
}

// ================= es4: per-batch launch, per-core slice with big-M tiling =================
// Host launches once per kv batch; tiling M = perCoreRows (p.M / ncore). Each core takes one
// contiguous slice of p.M rows with a single fixed B -> deep internal M pipeline (depthA).
extern "C" __global__ __aicore__ void indexer_es4(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm,
    GM_ADDR tilingGm, GM_ADDR pGm) {
    if ASCEND_IS_AIV { return; }
    PE p; readP((int32_t*)&p, pGm, 9);
    int blk = GetBlockIdx();
    AscendC::tiling::TCubeTiling tc; readTiling(tc, tilingGm);
    TPipe pipe;
    MatmulImpl<AType, BType, CType, BiasType, TILING,
        MatmulCallBackFunc<nullptr, nullptr, nullptr>,
        AscendC::Impl::Detail::NBuffer33MatmulPolicy> mm;
    mm.Init(&tc, &pipe);
    GlobalTensor<bfloat16_t> aG, bG, cG;
    aG.SetGlobalBuffer((__gm__ bfloat16_t*)aGm, (int64_t)p.M * p.K);
    bG.SetGlobalBuffer((__gm__ bfloat16_t*)bGm, (int64_t)p.perB * p.N * p.K);
    cG.SetGlobalBuffer((__gm__ bfloat16_t*)cGm, (int64_t)p.M * p.cstride);
    int64_t rowsPer = (p.M + p.ncore - 1) / p.ncore;
    int64_t row0 = (int64_t)blk * rowsPer;
    if (row0 >= p.M) return;
    int64_t rows = p.M - row0 < rowsPer ? p.M - row0 : rowsPer;
    mm.SetOrgShape(rows, p.N, p.K, p.K, p.cstride);
    mm.SetTensorB(bG, true);
    mm.SetTensorA(aG[row0 * p.K]);
    mm.IterateAll(cG[row0 * p.cstride]);
    mm.End();
    PipeBarrier<PIPE_ALL>();
}
extern "C" void indexer_es4_do(uint32_t n, void* l, void* s, uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* t, uint8_t* p) {
    indexer_es4<<<n, l, s>>>(a, b, c, t, p);
}
extern "C" void indexer_reduce_do(uint32_t n, void* l, void* s, uint8_t* e, uint8_t* w, uint8_t* o, uint8_t* p) {
    indexer_reduce<<<n, l, s>>>(e, w, o, p);
}
extern "C" void indexer_topk_do(uint32_t n, void* l, void* s, uint8_t* src, uint8_t* out, uint8_t* t, uint8_t* p) {
    indexer_topk<<<n, l, s>>>(src, out, t, p);
}
#endif
