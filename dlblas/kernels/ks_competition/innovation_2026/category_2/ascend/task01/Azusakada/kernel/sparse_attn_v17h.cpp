#include "kernel_operator.h"
#include "adv_api/matmul/matmul.h"
using namespace AscendC;

using QkAType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
using QkBType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
using QkCType = MatmulType<TPosition::GM, CubeFormat::ND, float, false>;
using QkBiasType = MatmulType<TPosition::GM, CubeFormat::ND, float, false>;
constexpr static MatmulConfigMode cfgMode = MatmulConfigMode::CONFIG_MDL;
constexpr static MatmulShapeParams shp = {0, 0, 0, 128, 128, 128};
constexpr static MatmulQuantParams qp = {false, false};
constexpr static MatmulBatchParams bp = {false, BatchMode::NONE};
constexpr static MatmulFuncParams fp{false, true, false, false, 2, IterateOrder::UNDEF,
    ScheduleType::INNER_PRODUCT, true, true};
constexpr auto QKCFG = GetMMConfig<cfgMode>(shp, qp, bp, fp);
constexpr static auto QKTILING = GetMatmulApiTiling<QkAType, QkBType, QkCType, QkBiasType>(QKCFG);

using AvAType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
using AvBType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
using AvCType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
using AvBiasType = MatmulType<TPosition::GM, CubeFormat::ND, float, false>;
constexpr static auto AVCFG = GetMMConfig<cfgMode>(shp, qp, bp, fp);
constexpr static auto AVTILING = GetMatmulApiTiling<AvAType, AvBType, AvCType, AvBiasType>(AVCFG);

struct P {
    int32_t b;      // batches
    int32_t mh;     // rows per batch (m*h)
    int32_t kvN;    // kv rows (32)
    int32_t h;      // heads (64)
    int32_t d;      // head dim (128)
    int32_t ncore;  // active cores
    int32_t mchunk; // matmul M chunk (divides mh)
    int32_t msub;   // sub-iterations per chunk (tiling built for mchunk/msub)
    float scale;    // 1/sqrt(d)
    int32_t batch0; // first kv/idx batch for this launch
    int32_t dbg;    // debug flags (soft)
    int32_t f16s;   // scores stored as fp16 (1) or fp32 (0)
};

__aicore__ inline void readP(P& p, GM_ADDR pGm) {
    int32_t* pd = (int32_t*)&p;
    const __gm__ int32_t* ps = (const __gm__ int32_t*)pGm;
    for (int i = 0; i < (int)(sizeof(P) / 4); ++i) pd[i] = ps[i];
}

__aicore__ inline void readTiling(AscendC::tiling::TCubeTiling& tc, GM_ADDR tilingGm) {
    int32_t* dst = (int32_t*)&tc;
    const __gm__ int32_t* src = (const __gm__ int32_t*)tilingGm;
    for (int i = 0; i < (int)(sizeof(AscendC::tiling::TCubeTiling) / 4); ++i) dst[i] = src[i];
}

// ---------------- Phase 1: QK matmul ----------------
// scores[b, mh, 32] CT = q[b, mh, 128] bf16 @ kv[b, 32, 128]^T bf16 (CT: fp32 or fp16)
template <typename CT>
__aicore__ inline void qk_impl(GM_ADDR qGm, GM_ADDR kvGm, GM_ADDR scoresGm,
    GM_ADDR tilingGm, GM_ADDR pGm) {
    if ASCEND_IS_AIV { return; }
    P p; readP(p, pGm);
    int blk = GetBlockIdx();
    AscendC::tiling::TCubeTiling tc; readTiling(tc, tilingGm);
    TPipe pipe;
    using QkCTypeT = MatmulType<TPosition::GM, CubeFormat::ND, CT, false>;
    constexpr static auto QKTILINGT = GetMatmulApiTiling<QkAType, QkBType, QkCTypeT, QkBiasType>(QKCFG);
    MatmulImpl<QkAType, QkBType, QkCTypeT, QkBiasType, QKTILINGT,
        MatmulCallBackFunc<nullptr, nullptr, nullptr>,
        AscendC::Impl::Detail::NBuffer33MatmulPolicy> mm;
    mm.Init(&tc, &pipe);
    int64_t M = (int64_t)p.b * p.mh;
    GlobalTensor<bfloat16_t> qG, kvG;
    GlobalTensor<CT> sG;
    qG.SetGlobalBuffer((__gm__ bfloat16_t*)qGm, M * p.d);
    kvG.SetGlobalBuffer((__gm__ bfloat16_t*)kvGm, (int64_t)(p.batch0 + p.b) * p.kvN * p.d);
    sG.SetGlobalBuffer((__gm__ CT*)scoresGm, M * p.kvN);
    int mc = p.mchunk / p.msub;
    mm.SetOrgShape(mc, p.kvN, p.d, p.d, p.kvN);
    int nchunk = (int)((M + p.mchunk - 1) / p.mchunk);
    int curBatch = -1;
    for (int c = blk; c < nchunk; c += p.ncore) {
        int64_t row0 = (int64_t)c * p.mchunk;
        int batch = (int)(row0 / p.mh);
        if (batch != curBatch) {
            mm.SetTensorB(kvG[(int64_t)(p.batch0 + batch) * p.kvN * p.d], true);
            curBatch = batch;
        }
        for (int s = 0; s < p.msub; ++s) {
            mm.SetTensorA(qG[(row0 + (int64_t)s * mc) * p.d]);
            mm.IterateAll(sG[(row0 + (int64_t)s * mc) * p.kvN]);
        }
        PipeBarrier<PIPE_ALL>();
    }
    mm.End();
}

extern "C" __global__ __aicore__ void spa_v17h_qk_f32(GM_ADDR qGm, GM_ADDR kvGm, GM_ADDR scoresGm,
    GM_ADDR tilingGm, GM_ADDR pGm) { qk_impl<float>(qGm, kvGm, scoresGm, tilingGm, pGm); }
extern "C" __global__ __aicore__ void spa_v17h_qk_f16(GM_ADDR qGm, GM_ADDR kvGm, GM_ADDR scoresGm,
    GM_ADDR tilingGm, GM_ADDR pGm) { qk_impl<half>(qGm, kvGm, scoresGm, tilingGm, pGm); }

// Build duplicate-count masks once per topk tensor version.  The timed softmax
// launches consume the cached [B,Q,32] fp32 result instead of rebuilding the
// same histogram independently for every forward.
extern "C" __global__ __vector__ void spa_v17h_mask(GM_ADDR idxGm, GM_ADDR maskGm,
    GM_ADDR pGm) {
    P p; readP(p, pGm);
    int core = GetBlockIdx();
    int64_t queries = (int64_t)p.b * (p.mh / p.h);
    GlobalTensor<int32_t> idxG;
    GlobalTensor<float> maskG;
    idxG.SetGlobalBuffer((__gm__ int32_t*)idxGm, queries * 16);
    maskG.SetGlobalBuffer((__gm__ float*)maskGm, queries * p.kvN);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 256);
    LocalTensor<int32_t> idx = buf.Get<int32_t>();
    LocalTensor<float> count = buf.Get<float>()[32];
    for (int64_t q = core; q < queries; q += p.ncore) {
        DataCopy(idx, idxG[q * 16], 16);
        Duplicate(count, 0.0f, p.kvN);
        PipeBarrier<PIPE_ALL>();
        for (int t = 0; t < 16; ++t) {
            int col = idx.GetValue(t);
            if (col >= 0 && col < p.kvN) {
                count.SetValue(col, count.GetValue(col) + 1.0f);
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(maskG[q * p.kvN], count, p.kvN);
        PipeBarrier<PIPE_ALL>();
    }
}

// ---------------- Phase 2: softmax (count-weighted, fused histogram) ----------------
// w[b, mh, 32] bf16 = mask * exp(scale*scores) / (rowsum + exp(sink[h]))
// mask[m, 32] fp32 holds duplicate counts of idx[m, :] (shared across 64 heads).
// This exactly reproduces the reference position-wise softmax with duplicates.
extern "C" __global__ __vector__ void spa_v17h_soft(GM_ADDR scoresGm, GM_ADDR idxGm, GM_ADDR sinkGm,
    GM_ADDR wGm, GM_ADDR colsGm, GM_ADDR pGm) {
    P p; readP(p, pGm);
    int softDbg = p.dbg;
    const int R = 512;                 // rows per chunk; 64 rows per m => 8 m per chunk
    const int MG = R / 64;
    const int S16B = R*32*2;           // fp16 scores copy (32KB)
    int64_t M = (int64_t)p.b * p.mh;
    int64_t MN = (int64_t)p.b * (p.mh / p.h);
    int nchunk = (int)((M + R - 1) / R);
    int core = GetBlockIdx();
    TPipe pipe;
    // original layout; s16 = 16KB half-chunk staging appended at end
    const int offF32  = 0;
    const int offExp   = R*32*4;
    const int offMaskRows = offExp + R*32*4;
    const int offIdxT  = offMaskRows + MG*32*4;
    const int offMisc  = offIdxT + 16*8*4;
    const int offRt    = offMisc + (R + R + 64 + 64)*4;
    const int offIdxTF = offRt + 4096;
    const int offCols  = offIdxTF + 16*8*4;             // 32 rows x 32 floats (4KB)
    const int offMask  = offCols + 32*32*4;
    const int offS16   = offMask + 16*MG*32*4;          // 32KB bf16 output staging
    const int offInvDexp = offMask;   // overlaps mask (dead after accumulate)
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, offS16 + R*32*2);
    LocalTensor<float> scores = buf.Get<float>()[offF32 / 4];
    LocalTensor<float> expS = buf.Get<float>()[offExp / 4];
    LocalTensor<half> scorePing16 = buf.Get<half>()[offF32 / 2];
    LocalTensor<half> scorePong16 = buf.Get<half>()[offExp / 2];
    LocalTensor<float> maskRows = buf.Get<float>()[offMaskRows / 4];
    LocalTensor<int32_t> idxT = buf.Get<int32_t>()[offIdxT / 4];
    LocalTensor<float> idxTF = buf.Get<float>()[offIdxTF / 4];
    LocalTensor<float> cols = buf.Get<float>()[offCols / 4];
    LocalTensor<float> mask = buf.Get<float>()[offMask / 4];
    LocalTensor<float> misc = buf.Get<float>()[offMisc / 4];
    LocalTensor<float> denom = misc;
    LocalTensor<float> invD = misc[R];
    LocalTensor<float> sinkExp = misc[R*2 + 64];
    LocalTensor<float> invDexp = buf.Get<float>()[offInvDexp / 4];
    LocalTensor<uint8_t> rt = buf.Get<uint8_t>()[offRt];
    LocalTensor<bfloat16_t> wB = buf.Get<bfloat16_t>()[offS16 / 2];
    event_t scoreReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    event_t scoreReusable = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    event_t weightReusable = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    GlobalTensor<float> sinkG, colsG;
    GlobalTensor<int32_t> iG;
    GlobalTensor<float> cachedMaskG;
    GlobalTensor<bfloat16_t> wG;
    GlobalTensor<half> sG16;
    GlobalTensor<float> sG32;
    if (p.f16s) sG16.SetGlobalBuffer((__gm__ half*)scoresGm, M * p.kvN);
    else sG32.SetGlobalBuffer((__gm__ float*)scoresGm, M * p.kvN);
    if (softDbg & 2048) {
        cachedMaskG.SetGlobalBuffer((__gm__ float*)idxGm,
            (int64_t)(p.batch0 + p.b) * (MN / p.b) * p.kvN);
    } else {
        iG.SetGlobalBuffer((__gm__ int32_t*)idxGm,
            (int64_t)(p.batch0 + p.b) * 16 * (MN / p.b));
    }
    wG.SetGlobalBuffer((__gm__ bfloat16_t*)wGm, M * p.kvN);
    sinkG.SetGlobalBuffer((__gm__ float*)sinkGm, p.h);
    colsG.SetGlobalBuffer((__gm__ float*)colsGm, 16 * MG * 32);


    DataCopy(sinkExp, sinkG, p.h);
    if (!(softDbg & 2048)) DataCopy(cols, colsG, 32 * 32);
    // Prime ping.  The two 64KB float workspaces alternate as score input and
    // exp output; after Exp consumes one side, its first 32KB can immediately
    // stage the next half-precision score chunk.
    if (!(softDbg & 1) && p.f16s && core < nchunk) {
        DataCopy(scorePing16, sG16[(int64_t)core * R * p.kvN], R * p.kvN);
        SetFlag<HardEvent::MTE2_V>(scoreReady);
    }
    PipeBarrier<PIPE_ALL>();
    const uint32_t redShape[2] = {(uint32_t)R, (uint32_t)p.kvN};
    for (int c = core; c < nchunk; c += p.ncore) {
        int64_t row0 = (int64_t)c * R;
        int ping = ((c - core) / p.ncore) & 1;
        LocalTensor<float> scoreF = scores;
        LocalTensor<float> probF = expS;
        LocalTensor<half> scoreIn16 = scorePing16;
        LocalTensor<half> nextScore16 = scorePong16;
        if (p.f16s) {
            scoreF = ping ? scores : expS;
            probF = ping ? expS : scores;
            scoreIn16 = ping ? scorePong16 : scorePing16;
            nextScore16 = ping ? scorePing16 : scorePong16;
        }
        int64_t batch = row0 / (int64_t)p.mh;
        int64_t Mper = p.mh / p.h;
        int64_t mbase = (row0 / p.h) % Mper;
        int64_t idxBase = (int64_t)(p.batch0 + batch) * 16 * Mper + mbase;
        if (!(softDbg & 1)) {
            if (p.f16s) {
                WaitFlag<HardEvent::MTE2_V>(scoreReady);
                Cast(scoreF, scoreIn16, RoundMode::CAST_NONE, R * p.kvN);
            } else {
                DataCopy(scoreF, sG32[row0 * p.kvN], R * p.kvN);
            }
        }
        if (softDbg & 2048) {
            int64_t maskRow = ((int64_t)p.batch0 + batch) * Mper + mbase;
            DataCopy(maskRows, cachedMaskG[maskRow * p.kvN], MG * p.kvN);
            PipeBarrier<PIPE_ALL>();
        } else {
        for (int t = 0; t < 16; ++t) DataCopy(idxT[t * 8], iG[idxBase + t * Mper], 8);
        PipeBarrier<PIPE_ALL>();
        if (softDbg & 2) { Duplicate(maskRows, 1.0f, MG * p.kvN); }
        else {
        if (softDbg & 256) { Duplicate(maskRows, 1.0f, MG * p.kvN); }
        else {
        Duplicate(maskRows, 0.0f, MG * p.kvN);
        Cast(idxTF, idxT, RoundMode::CAST_ROUND, 16 * 8);
        PipeBarrier<PIPE_ALL>();
        // batched mask chain: 4 Brcb fill mask[16 slots x MG rows x 32 cols]
        for (int j = 0; j < 4; ++j) {
            Brcb(mask[j * 8], idxTF, 16, {4, 32});
        }
        PipeBarrier<PIPE_ALL>();
        for (int jj = 0; jj < 16 * MG / 32; ++jj) {
            Sub(mask[jj * 32 * 32], mask[jj * 32 * 32], cols, (uint64_t)p.kvN, 32, {1, 1, 1, 4, 4, 4});
        }
        Abs(mask, mask, 16 * MG * p.kvN);
        Mins(mask, mask, 1.0f, 16 * MG * p.kvN);
        PipeBarrier<PIPE_ALL>();
        for (int t = 0; t < 16; ++t) {
            Sub(maskRows, maskRows, mask[t * MG * p.kvN], (uint64_t)p.kvN, MG,
                {1, 1, 1, 4, 4, 4});
        }
        PipeBarrier<PIPE_V>();
        Adds(maskRows, maskRows, 16.0f, MG * p.kvN);
        }
        }
        }
        PipeBarrier<PIPE_ALL>();
        Muls(scoreF, scoreF, p.scale, R * p.kvN);
        PipeBarrier<PIPE_V>();
        if (softDbg & 8) { Adds(probF, scoreF, 0.0f, R * p.kvN); }
        else { Exp(probF, scoreF, R * p.kvN); }
        PipeBarrier<PIPE_V>();
        int nextC = c + p.ncore;
        if (!(softDbg & 1) && p.f16s && nextC < nchunk) {
            SetFlag<HardEvent::V_MTE2>(scoreReusable);
            WaitFlag<HardEvent::V_MTE2>(scoreReusable);
            DataCopy(nextScore16, sG16[(int64_t)nextC * R * p.kvN], R * p.kvN);
            SetFlag<HardEvent::MTE2_V>(scoreReady);
        }
        for (int g = 0; g < MG; ++g) {
            Mul(probF[g * 64 * p.kvN], probF[g * 64 * p.kvN], maskRows[g * p.kvN],
                (uint64_t)p.kvN, 64, {1, 1, 1, 4, 4, 0});
        }
        PipeBarrier<PIPE_V>();
        if (softDbg & 128) { Duplicate(denom, 1.0f, R); }
        else if (softDbg & 1024) {
        ReduceSum<float, Pattern::Reduce::AR, false>(denom, probF, rt, redShape, false);
        PipeBarrier<PIPE_ALL>();
        }
        else {
        // vcadd per-repeat row-sum: each repeat covers kvN lanes (one row),
        // srcRepStride=kvN/8 blocks per row; repeatTime must be <=255 and
        // a multiple of 64 (probe-verified) -> split R into 4 x R/4 calls
        const int NR = R / 4;
        WholeReduceSum<float>(denom, probF, p.kvN, NR, 1, 1, p.kvN / 8);
        WholeReduceSum<float>(denom[NR], probF[NR * p.kvN], p.kvN, NR, 1, 1, p.kvN / 8);
        WholeReduceSum<float>(denom[2 * NR], probF[2 * NR * p.kvN], p.kvN, NR, 1, 1, p.kvN / 8);
        WholeReduceSum<float>(denom[3 * NR], probF[3 * NR * p.kvN], p.kvN, NR, 1, 1, p.kvN / 8);
        PipeBarrier<PIPE_V>();
        }
        for (int bb = 0; bb < R / 64; ++bb) {
            Add(denom[bb * 64], denom[bb * 64], sinkExp, 64);
        }
        PipeBarrier<PIPE_V>();
        if (softDbg & 16) { Duplicate(invD, 1.0f, R); }
        else { Reciprocal(invD, denom, R); }
        PipeBarrier<PIPE_V>();
        if (!(softDbg & 256)) {
        // batched normalize: 2 batches x 4 m-groups; Brcb broadcasts invD rows to 32 cols
        if (!(softDbg & 64) && !(softDbg & 4) && c != core) {
            WaitFlag<HardEvent::MTE3_V>(weightReusable);
        }
        for (int g = 0; g < MG; g += 4) {
            for (int j = 0; j < 4; ++j) {
                Brcb(invDexp[j * 8], invD[g * 64], 32, {4, 32});
            }
            PipeBarrier<PIPE_ALL>();
            if (!(softDbg & 32)) {
            Mul(probF[g * 64 * p.kvN], probF[g * 64 * p.kvN], invDexp,
                (uint64_t)p.kvN, 128, {1, 1, 1, 4, 4, 4});
            Mul(probF[(g * 64 + 128) * p.kvN], probF[(g * 64 + 128) * p.kvN], invDexp[128 * 32],
                (uint64_t)p.kvN, 128, {1, 1, 1, 4, 4, 4});
            }
            PipeBarrier<PIPE_V>();
        }
        }
        if (!(softDbg & 64)) {
        Cast(wB, probF, RoundMode::CAST_RINT, R * p.kvN);
        PipeBarrier<PIPE_ALL>();
        if (!(softDbg & 4)) {
            DataCopy(wG[row0 * p.kvN], wB, R * p.kvN);
            SetFlag<HardEvent::MTE3_V>(weightReusable);
        }
        }
    }
    if (!(softDbg & 64) && !(softDbg & 4) && core < nchunk) {
        WaitFlag<HardEvent::MTE3_V>(weightReusable);
    }
    PipeBarrier<PIPE_ALL>();
}

// ---------------- Phase 3: AV matmul ----------------
// out[b, mh, 128] bf16 = w[b, mh, 32] bf16 @ kv[b, 32, 128] bf16
extern "C" __global__ __aicore__ void spa_v15_av(GM_ADDR wGm, GM_ADDR kvGm, GM_ADDR outGm,
    GM_ADDR tilingGm, GM_ADDR pGm) {
    if ASCEND_IS_AIV { return; }
    P p; readP(p, pGm);
    int blk = GetBlockIdx();
    AscendC::tiling::TCubeTiling tc; readTiling(tc, tilingGm);
    TPipe pipe;
    MatmulImpl<AvAType, AvBType, AvCType, AvBiasType, AVTILING,
        MatmulCallBackFunc<nullptr, nullptr, nullptr>,
        AscendC::Impl::Detail::NBuffer33MatmulPolicy> mm;
    mm.Init(&tc, &pipe);
    int64_t M = (int64_t)p.b * p.mh;
    GlobalTensor<bfloat16_t> wG, kvG, oG;
    wG.SetGlobalBuffer((__gm__ bfloat16_t*)wGm, M * p.kvN);
    kvG.SetGlobalBuffer((__gm__ bfloat16_t*)kvGm, (int64_t)(p.batch0 + p.b) * p.kvN * p.d);
    oG.SetGlobalBuffer((__gm__ bfloat16_t*)outGm, M * p.d);
    mm.SetTensorB(kvG[(int64_t)p.batch0 * p.kvN * p.d]);
    int mc = p.mchunk / p.msub;
    int avMsub = p.mchunk == 16640 && p.msub == 65 ? 130 : p.msub;
    int avMchunk = mc * avMsub;
    mm.SetOrgShape(mc, p.d, p.kvN, p.kvN, p.d);
    int nchunk = (int)((M + avMchunk - 1) / avMchunk);
    int curBatch = 0;
    for (int c = blk; c < nchunk; c += p.ncore) {
        int64_t row0 = (int64_t)c * avMchunk;
        int batch = (int)(row0 / p.mh);
        if (batch != curBatch) {
            mm.SetTensorB(kvG[(int64_t)(p.batch0 + batch) * p.kvN * p.d]);
            curBatch = batch;
        }
        for (int s = 0; s < avMsub; ++s) {
            mm.SetTensorA(wG[(row0 + (int64_t)s * mc) * p.kvN]);
            mm.IterateAll(oG[(row0 + (int64_t)s * mc) * p.d]);
        }
        PipeBarrier<PIPE_ALL>();
    }
    mm.End();
}

#ifndef __CCE_KT_TEST__
extern "C" void spa_v17h_qk_f32_do(uint32_t n, void* l, void* s, uint8_t* q, uint8_t* kv,
    uint8_t* scores, uint8_t* t, uint8_t* p) {
    spa_v17h_qk_f32<<<n, l, s>>>(q, kv, scores, t, p);
}
extern "C" void spa_v17h_qk_f16_do(uint32_t n, void* l, void* s, uint8_t* q, uint8_t* kv,
    uint8_t* scores, uint8_t* t, uint8_t* p) {
    spa_v17h_qk_f16<<<n, l, s>>>(q, kv, scores, t, p);
}
extern "C" void spa_v17h_mask_do(uint32_t n, void* l, void* s, uint8_t* idx,
    uint8_t* mask, uint8_t* p) {
    spa_v17h_mask<<<n, l, s>>>(idx, mask, p);
}
extern "C" void spa_v17h_soft_do(uint32_t n, void* l, void* s, uint8_t* scores, uint8_t* idx,
    uint8_t* sink, uint8_t* w, uint8_t* cols, uint8_t* p) {
    spa_v17h_soft<<<n, l, s>>>(scores, idx, sink, w, cols, p);
}
extern "C" void spa_v17h_av_do(uint32_t n, void* l, void* s, uint8_t* w, uint8_t* kv,
    uint8_t* out, uint8_t* t, uint8_t* p) {
    spa_v15_av<<<n, l, s>>>(w, kv, out, t, p);
}
#endif
