import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torch.nn as nn


def _extension_sources():
    ascend_source = r'''
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "kernel_operator.h"
#define ASCENDC_CUBE_ONLY
#include "lib/matmul_intf.h"

namespace AscendC {
namespace Impl {
namespace Detail {

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE,
          const auto& MM_CFG>
struct MatmulParamsNorm<
    A_TYPE,
    B_TYPE,
    C_TYPE,
    BIAS_TYPE,
    MM_CFG,
    enable_if_t<
        A_TYPE::layout == LayoutMode::NORMAL &&
        IsSameType<typename A_TYPE::T, bfloat16_t>::value &&
        IsSameType<typename B_TYPE::T, bfloat16_t>::value>>
    : public MatmulParamsBase<
          A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, MM_CFG> {
    using L0cT = typename GetMmDstType<typename A_TYPE::T>::Type;
    __aicore__ inline MatmulParamsNorm() {}
    using SrcT = typename A_TYPE::T;
    using SrcBT = typename B_TYPE::T;
    using DstT = typename C_TYPE::T;
    using BiasT = typename BIAS_TYPE::T;
    TQue<TPosition::C1, QUEUE_DEPTH> qidBias_;
#if __CCE_AICORE__ < 200
    TQue<TPosition::A2, QUEUE_DEPTH> qidA2_;
    TQue<TPosition::B2, QUEUE_DEPTH> qidB2_;
#endif
    LocalTensor<BiasT> cacheHeadBias_;
    DEBUG_CODE(int calCount_ = 0);
    LocalTensor<TensorTrait<SrcT>> leftMatrix_;
    LocalTensor<TensorTrait<SrcBT>> rightMatrix_;
    LocalTensor<TensorTrait<BiasT>> inputBias_;
    __gm__ SrcT* aGlobal_;
    __gm__ SrcBT* bGlobal_;
    __gm__ BiasT* biasGlobal_;
    TPipe* tpipe_;
    int baseUseM_;
    int baseUseK_;
    int baseUseN_;
    int blockUseM_;
    int blockUseK_;
    int blockUseN_;
    bool isFirstIter_;
    bool enableBias_;
    int tailM_;
    int tailK_;
    int tailN_;
    int curM_;
    int curN_;
    int curStepM_;
    int curStepN_;
    int stepMIdx_;
    int stepNIdx_;
    bool enHF32Mode_;
    int32_t hf32TransMode_;
    int baseMN_;
};

}  // namespace Detail
}  // namespace Impl
}  // namespace AscendC

namespace {

constexpr uint32_t BATCH = 8;
constexpr uint32_t SEQ = 2600;
constexpr uint32_t KV_COUNT = 32;
constexpr uint32_t HEADS = 64;
constexpr uint32_t DIM = 128;
constexpr uint32_t TOPK = 16;
constexpr uint32_t SCORE_STRIDE = 32;
constexpr uint32_t ROWS = BATCH * SEQ;
constexpr uint32_t SCORE_PIPELINE_ROWS = 80;
constexpr uint32_t SCORE_PIPELINE_AIV_ROWS = SCORE_PIPELINE_ROWS / 2;
constexpr uint32_t PIPELINE_ROWS = 80;
constexpr uint32_t PIPELINE_AIV_ROWS = PIPELINE_ROWS / 2;
constexpr uint32_t ROWS_PER_AIV = ROWS / 40;
constexpr uint32_t WEIGHTS_BATCH_ROWS = 10;
constexpr uint16_t SCORE_PIPELINE_EVENT_ID = 4;
constexpr uint16_t SCORE_DONE_EVENT_ID = 8;
constexpr uint16_t VALUE_PIPELINE_EVENT_ID = 9;
constexpr float SOFTMAX_SCALE = 0.08838834764831845f;

class GatherSelectedKernel {
public:
    __aicore__ inline GatherSelectedKernel() {}

    __aicore__ inline void Init(
        GM_ADDR kv,
        GM_ADDR topkIdx,
        GM_ADDR selected,
        GM_ADDR selectedHalf)
    {
        kvGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t *>(kv),
            static_cast<uint64_t>(BATCH) * KV_COUNT * DIM);
        idxGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(topkIdx),
            static_cast<uint64_t>(ROWS) * TOPK);
        selectedPackedGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(selected),
            static_cast<uint64_t>(ROWS) * TOPK * DIM / 2);
        selectedHalfGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(selectedHalf),
            static_cast<uint64_t>(ROWS) * TOPK * DIM);
        pipe.InitBuffer(idxBuf, TOPK * sizeof(int32_t));
        pipe.InitBuffer(
            kvCacheBuf,
            KV_COUNT * DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(kvQueue, 1, TOPK * DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(
            selectedFloatBuf,
            TOPK * DIM * sizeof(float));
        pipe.InitBuffer(
            selectedHalfQueue,
            1,
            TOPK * DIM * sizeof(half));
    }

    __aicore__ inline void Process(uint16_t *invalidMasks)
    {
        auto idxLocal = idxBuf.Get<int32_t>();
        auto kvCache = kvCacheBuf.Get<bfloat16_t>();
        auto selectedFloat = selectedFloatBuf.Get<float>();
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t configuredBlocks = AscendC::GetBlockNum();
        const uint32_t taskRatio = AscendC::GetTaskRatio();
        const uint32_t effectiveBlocks = configuredBlocks * taskRatio;
        const uint32_t rowsPerWorker = ROWS / effectiveBlocks;
        const uint32_t groupRows = ROWS / configuredBlocks;
        const uint32_t groupIdx = blockIdx / taskRatio;
        const uint32_t laneIdx = blockIdx % taskRatio;
        const AscendC::TEventID eventIdVToMte3 =
            GetTPipePtr()->FetchEventID(
                AscendC::HardEvent::V_MTE3);
        const AscendC::TEventID eventIdMte3ToV =
            GetTPipePtr()->FetchEventID(
                AscendC::HardEvent::MTE3_V);
        uint32_t cachedBatch = BATCH;
        for (uint32_t localRow = 0;
             localRow < rowsPerWorker;
             ++localRow) {
            const uint32_t row = taskRatio == 1
                ? blockIdx + localRow * configuredBlocks
                : groupIdx * groupRows + laneIdx + localRow * taskRatio;
            const uint32_t batch = row / SEQ;
            if (batch != cachedBatch) {
                const uint64_t kvBatchOffset =
                    static_cast<uint64_t>(batch) * KV_COUNT * DIM;
                AscendC::DataCopy(
                    kvCache,
                    kvGm[kvBatchOffset],
                    KV_COUNT * DIM);
                cachedBatch = batch;
            }
            AscendC::DataCopy(
                idxLocal,
                idxGm[static_cast<uint64_t>(row) * TOPK],
                TOPK);
            AscendC::PipeBarrier<PIPE_ALL>();

            auto selectedLocal = kvQueue.AllocTensor<bfloat16_t>();
            uint16_t invalidMask = 0;
            for (uint32_t t = 0; t < TOPK; ++t) {
                const int32_t rawIdx = idxLocal.GetValue(t);
                const bool isValid =
                    rawIdx >= 0 && rawIdx < static_cast<int32_t>(KV_COUNT);
                const uint32_t safeIdx =
                    isValid
                        ? static_cast<uint32_t>(rawIdx)
                        : 0U;
                if (!isValid) {
                    invalidMask |= static_cast<uint16_t>(1U << t);
                }
                AscendC::DataCopy(
                    selectedLocal[t * DIM],
                    kvCache[safeIdx * DIM],
                    DIM);
            }
            if (invalidMasks != nullptr) {
                invalidMasks[localRow] = invalidMask;
            }
            kvQueue.EnQue(selectedLocal);
            auto selectedCopy = kvQueue.DeQue<bfloat16_t>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(
                eventIdVToMte3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(
                eventIdVToMte3);
            auto selectedCopyFloat = selectedCopy.ReinterpretCast<float>();
            AscendC::DataCopy(
                selectedPackedGm[
                    static_cast<uint64_t>(row) * TOPK * DIM / 2],
                selectedCopyFloat,
                TOPK * DIM / 2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(
                eventIdMte3ToV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(
                eventIdMte3ToV);

            AscendC::Cast(
                selectedFloat,
                selectedCopy,
                AscendC::RoundMode::CAST_NONE,
                TOPK * DIM);
            AscendC::PipeBarrier<PIPE_V>();
            auto selectedHalfLocal =
                selectedHalfQueue.AllocTensor<half>();
            AscendC::Cast(
                selectedHalfLocal,
                selectedFloat,
                AscendC::RoundMode::CAST_RINT,
                TOPK * DIM);
            selectedHalfQueue.EnQue(selectedHalfLocal);
            auto selectedHalfCopy =
                selectedHalfQueue.DeQue<half>();
            AscendC::DataCopy(
                selectedHalfGm[
                    static_cast<uint64_t>(row) * TOPK * DIM],
                selectedHalfCopy,
                TOPK * DIM);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(
                eventIdMte3ToV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(
                eventIdMte3ToV);
            selectedHalfQueue.FreeTensor(selectedHalfCopy);
            kvQueue.FreeTensor(selectedCopy);
            if (taskRatio > 1 &&
                (((localRow + 1) % SCORE_PIPELINE_AIV_ROWS) == 0 ||
                 localRow + 1 == rowsPerWorker)) {
                AscendC::NotifyEvent<PIPE_MTE3>(
                    SCORE_PIPELINE_EVENT_ID);
            }
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kvCacheBuf;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> kvQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selectedFloatBuf;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> selectedHalfQueue;
    AscendC::GlobalTensor<bfloat16_t> kvGm;
    AscendC::GlobalTensor<int32_t> idxGm;
    AscendC::GlobalTensor<float> selectedPackedGm;
    AscendC::GlobalTensor<half> selectedHalfGm;
};

__aicore__ constexpr static auto GetScoreMatmulConfig()
{
    auto cfg = CFG_NORM;
    cfg.batchMode = BatchMode::BATCH_LARGE_THAN_L1;
    cfg.singleCoreM = HEADS;
    cfg.singleCoreN = TOPK;
    cfg.singleCoreK = DIM;
    cfg.basicM = HEADS;
    cfg.basicN = TOPK;
    cfg.basicK = 64;
    cfg.enableSetBias = false;
    cfg.enableSetTail = false;
    cfg.enUnitFlag = true;
    return cfg;
}

using ScoreAType = AscendC::MatmulType<
    AscendC::TPosition::GM,
    CubeFormat::ND,
    bfloat16_t,
    false,
    LayoutMode::NORMAL>;
using ScoreBType = AscendC::MatmulType<
    AscendC::TPosition::GM,
    CubeFormat::ND,
    bfloat16_t,
    true,
    LayoutMode::NORMAL>;
using ScoreCType = AscendC::MatmulType<
    AscendC::TPosition::GM,
    CubeFormat::ND,
    half,
    false,
    LayoutMode::NORMAL>;
using ScoreBiasType = AscendC::MatmulType<
    AscendC::TPosition::GM, CubeFormat::ND, float>;
__aicore__ constexpr static auto GetScoreMatmulTiling()
{
    auto tiling = AscendC::GetMatmulApiTiling<
        ScoreAType, ScoreBType, ScoreCType, ScoreBiasType>(
            GetScoreMatmulConfig());
    constexpr int32_t BATCH_PER_CORE = ROWS / 20;
    tiling.ALayoutInfoB = BATCH_PER_CORE;
    tiling.ALayoutInfoS = HEADS;
    tiling.ALayoutInfoN = 1;
    tiling.ALayoutInfoG = 1;
    tiling.ALayoutInfoD = DIM;
    tiling.BLayoutInfoB = BATCH_PER_CORE;
    tiling.BLayoutInfoS = TOPK;
    tiling.BLayoutInfoN = 1;
    tiling.BLayoutInfoG = 1;
    tiling.BLayoutInfoD = DIM;
    tiling.CLayoutInfoB = BATCH_PER_CORE;
    tiling.CLayoutInfoS1 = HEADS;
    tiling.CLayoutInfoN = 1;
    tiling.CLayoutInfoG = 1;
    tiling.CLayoutInfoS2 = TOPK;
    tiling.BatchNum = BATCH_PER_CORE;
    return tiling;
}
constexpr static auto SCORE_MATMUL_TILING =
    GetScoreMatmulTiling();

class ScoreMatmulKernel {
public:
    __aicore__ inline ScoreMatmulKernel() {}

    __aicore__ inline void Init(
        GM_ADDR q,
        GM_ADDR selected,
        GM_ADDR scores)
    {
        qGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t *>(q),
            static_cast<uint64_t>(ROWS) * HEADS * DIM);
        selectedGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t *>(selected),
            static_cast<uint64_t>(ROWS) * TOPK * DIM);
        scoresGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(scores),
            static_cast<uint64_t>(ROWS) * HEADS * TOPK);
    }

    __aicore__ inline void Process(AscendC::TPipe *pipe)
    {
        REGIST_MATMUL_OBJ(
            pipe,
            nullptr,
            matmulObj,
            static_cast<TCubeTiling *>(nullptr));
        matmulObj.SetOrgShape(HEADS, TOPK, DIM);
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        constexpr uint32_t AIC_CORES = 20;
        constexpr uint32_t BATCH_PER_CORE = ROWS / AIC_CORES;
        const uint64_t baseRow =
            static_cast<uint64_t>(blockIdx) * BATCH_PER_CORE;
        const uint64_t qOffset = baseRow * HEADS * DIM;
        const uint64_t selectedOffset = baseRow * TOPK * DIM;
        const uint64_t scoreOffset = baseRow * HEADS * TOPK;
        matmulObj.SetTensorA(qGm[qOffset], false);
        matmulObj.SetTensorB(selectedGm[selectedOffset], true);
#if defined(SPLIT_CORE_CUBE)
        matmulObj.SetBatchNum(BATCH_PER_CORE, BATCH_PER_CORE);
        matmulObj.IterateBatch(
            scoresGm[scoreOffset],
            false,
            0,
            false,
            HEADS * DIM,
            TOPK * DIM,
            HEADS * TOPK);
#else
        matmulObj.IterateBatch(
            scoresGm[scoreOffset],
            BATCH_PER_CORE,
            BATCH_PER_CORE,
            false,
            HEADS * DIM,
            TOPK * DIM,
            HEADS * TOPK);
#endif
        matmulObj.End();
    }

    __aicore__ inline void ProcessPipelined(AscendC::TPipe *pipe)
    {
        REGIST_MATMUL_OBJ(
            pipe,
            nullptr,
            matmulObj,
            static_cast<TCubeTiling *>(nullptr));
        matmulObj.SetOrgShape(HEADS, TOPK, DIM);
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        constexpr uint32_t AIC_CORES = 20;
        constexpr uint32_t BATCH_PER_CORE = ROWS / AIC_CORES;
        const uint32_t baseRow = blockIdx * BATCH_PER_CORE;
        for (uint32_t chunkStart = 0;
             chunkStart < BATCH_PER_CORE;
             chunkStart += SCORE_PIPELINE_ROWS) {
            AscendC::WaitEvent(SCORE_PIPELINE_EVENT_ID);
            uint32_t chunkRows = BATCH_PER_CORE - chunkStart;
            if (chunkRows > SCORE_PIPELINE_ROWS) {
                chunkRows = SCORE_PIPELINE_ROWS;
            }
            const uint64_t chunkBaseRow = baseRow + chunkStart;
            const uint64_t qOffset = chunkBaseRow * HEADS * DIM;
            const uint64_t selectedOffset = chunkBaseRow * TOPK * DIM;
            const uint64_t scoreOffset = chunkBaseRow * HEADS * TOPK;
            matmulObj.SetTensorA(qGm[qOffset], false);
            matmulObj.SetTensorB(selectedGm[selectedOffset], true);
#if defined(SPLIT_CORE_CUBE)
            matmulObj.SetBatchNum(chunkRows, chunkRows);
            matmulObj.IterateBatch(
                scoresGm[scoreOffset],
                false,
                0,
                false,
                HEADS * DIM,
                TOPK * DIM,
                HEADS * TOPK);
#else
            matmulObj.IterateBatch(
                scoresGm[scoreOffset],
                chunkRows,
                chunkRows,
                false,
                HEADS * DIM,
                TOPK * DIM,
                HEADS * TOPK);
#endif
            if (chunkStart == 0) {
                AscendC::NotifyEvent<PIPE_FIX>(SCORE_DONE_EVENT_ID);
            }
        }
        matmulObj.End();
    }

    AscendC::Matmul<
        ScoreAType,
        ScoreBType,
        ScoreCType,
        ScoreBiasType,
        SCORE_MATMUL_TILING> matmulObj;

private:
    AscendC::GlobalTensor<bfloat16_t> qGm;
    AscendC::GlobalTensor<bfloat16_t> selectedGm;
    AscendC::GlobalTensor<half> scoresGm;
};

class SoftmaxWeightsKernel {
public:
    __aicore__ inline SoftmaxWeightsKernel() {}

    __aicore__ inline void Init(
        GM_ADDR attnSink,
        GM_ADDR topkIdx,
        GM_ADDR scoreMatrix,
        GM_ADDR weights)
    {
        sinkGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(attnSink), HEADS);
        idxGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(topkIdx),
            static_cast<uint64_t>(ROWS) * TOPK);
        scoreGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(scoreMatrix),
            static_cast<uint64_t>(ROWS) * HEADS * TOPK);
        weightsHalfGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(weights),
            static_cast<uint64_t>(ROWS) * HEADS * TOPK);

        pipe.InitBuffer(
            idxBuf,
            WEIGHTS_BATCH_ROWS * TOPK * sizeof(int32_t));
        pipe.InitBuffer(sinkBuf, HEADS * sizeof(float));
        pipe.InitBuffer(sinkHalfBuf, HEADS * sizeof(half));
        pipe.InitBuffer(
            rowScoresBuf,
            WEIGHTS_BATCH_ROWS * HEADS * TOPK * sizeof(half));
        pipe.InitBuffer(
            scaledScoresBuf,
            WEIGHTS_BATCH_ROWS * HEADS * SCORE_STRIDE * sizeof(half));
        pipe.InitBuffer(
            rowExpScoresBuf,
            WEIGHTS_BATCH_ROWS * HEADS * SCORE_STRIDE * sizeof(half));
        pipe.InitBuffer(softmaxTmpBuf, 64 * 1024);
        pipe.InitBuffer(
            weightsHalfQueue,
            1,
            WEIGHTS_BATCH_ROWS * HEADS * TOPK * sizeof(half));
    }

    template <bool USE_CACHED_INVALID_MASKS, bool PREPARE_SINK>
    __aicore__ inline void Process(
        const uint16_t *cachedInvalidMasks,
        uint32_t localRowStart,
        uint32_t localRowEnd)
    {
        auto idxLocal = idxBuf.Get<int32_t>();
        auto sinkLocal = sinkBuf.Get<float>();
        auto sinkHalfLocal = sinkHalfBuf.Get<half>();
        auto rowScores = rowScoresBuf.Get<half>();
        auto scaledScores = scaledScoresBuf.Get<half>();
        auto rowExpScores = rowExpScoresBuf.Get<half>();
        auto softmaxTmp = softmaxTmpBuf.Get<uint8_t>();
        SoftMaxTiling softmaxTiling = {};
        const AscendC::SoftMaxShapeInfo softmaxShape = {
            WEIGHTS_BATCH_ROWS * HEADS,
            SCORE_STRIDE,
            WEIGHTS_BATCH_ROWS * HEADS,
            TOPK + 1};
        half softmaxScale = SOFTMAX_SCALE;
        half invalidScore = -65504.0;

        if (PREPARE_SINK) {
            AscendC::DataCopy(sinkLocal, sinkGm, HEADS);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(
                sinkHalfLocal,
                sinkLocal,
                AscendC::RoundMode::CAST_RINT,
                HEADS);
            AscendC::PipeBarrier<PIPE_V>();
        }

        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t configuredBlocks = AscendC::GetBlockNum();
        const uint32_t taskRatio = AscendC::GetTaskRatio();
        const uint32_t effectiveBlocks = configuredBlocks * taskRatio;
        const uint32_t rowsPerWorker = ROWS / effectiveBlocks;
        const uint32_t groupRows = ROWS / configuredBlocks;
        const uint32_t groupIdx = blockIdx / taskRatio;
        const uint32_t laneIdx = blockIdx % taskRatio;
        for (uint32_t localRow = localRowStart;
             localRow < localRowEnd;
             localRow += WEIGHTS_BATCH_ROWS) {
            uint32_t batchRows[WEIGHTS_BATCH_ROWS];
            uint16_t invalidMasks[WEIGHTS_BATCH_ROWS];
            for (uint32_t batchRow = 0;
                 batchRow < WEIGHTS_BATCH_ROWS;
                 ++batchRow) {
                const uint32_t workerRow = localRow + batchRow;
                batchRows[batchRow] = taskRatio == 1
                    ? blockIdx + workerRow * configuredBlocks
                    : groupIdx * groupRows + laneIdx + workerRow * taskRatio;
                if (USE_CACHED_INVALID_MASKS) {
                    invalidMasks[batchRow] =
                        cachedInvalidMasks[workerRow];
                } else {
                    AscendC::DataCopy(
                        idxLocal[batchRow * TOPK],
                        idxGm[
                            static_cast<uint64_t>(batchRows[batchRow]) * TOPK],
                        TOPK);
                }
            }
            if (!USE_CACHED_INVALID_MASKS) {
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t batchRow = 0;
                     batchRow < WEIGHTS_BATCH_ROWS;
                     ++batchRow) {
                    uint16_t invalidMask = 0;
                    for (uint32_t t = 0; t < TOPK; ++t) {
                        const int32_t rawIdx =
                            idxLocal.GetValue(batchRow * TOPK + t);
                        if (rawIdx < 0 ||
                            rawIdx >= static_cast<int32_t>(KV_COUNT)) {
                            invalidMask |= static_cast<uint16_t>(1U << t);
                        }
                    }
                    invalidMasks[batchRow] = invalidMask;
                }
            }

            for (uint32_t batchRow = 0;
                 batchRow < WEIGHTS_BATCH_ROWS;
                 ++batchRow) {
                AscendC::DataCopy(
                    rowScores[batchRow * HEADS * TOPK],
                    scoreGm[
                        static_cast<uint64_t>(batchRows[batchRow]) *
                        HEADS * TOPK],
                    HEADS * TOPK);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::Muls(
                scaledScores,
                rowScores,
                softmaxScale,
                TOPK,
                2 * HEADS,
                {1, 1, 2, 1});
            AscendC::Muls(
                scaledScores[2 * HEADS * SCORE_STRIDE],
                rowScores[2 * HEADS * TOPK],
                softmaxScale,
                TOPK,
                2 * HEADS,
                {1, 1, 2, 1});
            AscendC::Muls(
                scaledScores[4 * HEADS * SCORE_STRIDE],
                rowScores[4 * HEADS * TOPK],
                softmaxScale,
                TOPK,
                2 * HEADS,
                {1, 1, 2, 1});
            AscendC::Muls(
                scaledScores[6 * HEADS * SCORE_STRIDE],
                rowScores[6 * HEADS * TOPK],
                softmaxScale,
                TOPK,
                2 * HEADS,
                {1, 1, 2, 1});
            AscendC::Muls(
                scaledScores[8 * HEADS * SCORE_STRIDE],
                rowScores[8 * HEADS * TOPK],
                softmaxScale,
                TOPK,
                2 * HEADS,
                {1, 1, 2, 1});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(
                scaledScores[16], sinkHalfLocal, 8, {2, 16});
            AscendC::Brcb(
                scaledScores[HEADS * SCORE_STRIDE + 16],
                sinkHalfLocal,
                8,
                {2, 16});
            AscendC::Brcb(
                scaledScores[2 * HEADS * SCORE_STRIDE + 16],
                sinkHalfLocal,
                8,
                {2, 16});
            AscendC::Brcb(
                scaledScores[3 * HEADS * SCORE_STRIDE + 16],
                sinkHalfLocal,
                8,
                {2, 16});
            AscendC::Brcb(
                scaledScores[4 * HEADS * SCORE_STRIDE + 16],
                sinkHalfLocal,
                8,
                {2, 16});
            AscendC::Brcb(
                scaledScores[5 * HEADS * SCORE_STRIDE + 16],
                sinkHalfLocal,
                8,
                {2, 16});
            AscendC::Brcb(
                scaledScores[6 * HEADS * SCORE_STRIDE + 16],
                sinkHalfLocal,
                8,
                {2, 16});
            AscendC::Brcb(
                scaledScores[7 * HEADS * SCORE_STRIDE + 16],
                sinkHalfLocal,
                8,
                {2, 16});
            AscendC::Brcb(
                scaledScores[8 * HEADS * SCORE_STRIDE + 16],
                sinkHalfLocal,
                8,
                {2, 16});
            AscendC::Brcb(
                scaledScores[9 * HEADS * SCORE_STRIDE + 16],
                sinkHalfLocal,
                8,
                {2, 16});

            for (uint32_t batchRow = 0;
                 batchRow < WEIGHTS_BATCH_ROWS;
                 ++batchRow) {
                const uint16_t invalidMask = invalidMasks[batchRow];
                if (invalidMask != 0) {
                    for (uint32_t head = 0; head < HEADS; ++head) {
                        auto scores = scaledScores[
                            (batchRow * HEADS + head) * SCORE_STRIDE];
                        for (uint32_t t = 0; t < TOPK; ++t) {
                            if ((invalidMask &
                                 static_cast<uint16_t>(1U << t)) != 0) {
                                scores.SetValue(t, invalidScore);
                            }
                        }
                    }
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::SoftMax<half>(
                rowExpScores,
                scaledScores,
                softmaxTmp,
                softmaxTiling,
                softmaxShape);
            AscendC::PipeBarrier<PIPE_V>();
            auto weightsHalf =
                weightsHalfQueue.AllocTensor<half>();
            AscendC::DataCopy(
                weightsHalf,
                rowExpScores,
                {WEIGHTS_BATCH_ROWS * HEADS,
                 TOPK * sizeof(half) / 32,
                 (SCORE_STRIDE - TOPK) * sizeof(half) / 32,
                 0});
            weightsHalfQueue.EnQue(weightsHalf);
            auto weightsCopy =
                weightsHalfQueue.DeQue<half>();
            for (uint32_t batchRow = 0;
                 batchRow < WEIGHTS_BATCH_ROWS;
                 ++batchRow) {
                AscendC::DataCopy(
                    weightsHalfGm[
                        static_cast<uint64_t>(batchRows[batchRow]) *
                        HEADS * TOPK],
                    weightsCopy[batchRow * HEADS * TOPK],
                    HEADS * TOPK);
            }
            weightsHalfQueue.FreeTensor(weightsCopy);
            if (taskRatio > 1 &&
                (((localRow + WEIGHTS_BATCH_ROWS) % PIPELINE_AIV_ROWS) == 0 ||
                 localRow + WEIGHTS_BATCH_ROWS == rowsPerWorker)) {
                AscendC::NotifyEvent<PIPE_MTE3>(
                    VALUE_PIPELINE_EVENT_ID);
            }
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sinkBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sinkHalfBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowScoresBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scaledScoresBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowExpScoresBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> softmaxTmpBuf;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> weightsHalfQueue;

    AscendC::GlobalTensor<float> sinkGm;
    AscendC::GlobalTensor<int32_t> idxGm;
    AscendC::GlobalTensor<half> scoreGm;
    AscendC::GlobalTensor<half> weightsHalfGm;
};

__aicore__ constexpr static auto GetValueMatmulConfig()
{
    auto cfg = CFG_NORM;
    cfg.batchMode = BatchMode::BATCH_LESS_THAN_L1;
    cfg.singleCoreM = HEADS;
    cfg.singleCoreN = DIM;
    cfg.singleCoreK = TOPK;
    cfg.basicM = HEADS;
    cfg.basicN = DIM;
    cfg.basicK = TOPK;
    cfg.enableSetBias = false;
    cfg.enUnitFlag = true;
    return cfg;
}

using ValueAType = AscendC::MatmulType<
    AscendC::TPosition::GM,
    CubeFormat::NZ,
    half,
    false,
    LayoutMode::NORMAL>;
using ValueBType = AscendC::MatmulType<
    AscendC::TPosition::GM,
    CubeFormat::ND,
    half,
    false,
    LayoutMode::NORMAL>;
using ValueCType = AscendC::MatmulType<
    AscendC::TPosition::GM,
    CubeFormat::ND,
    bfloat16_t,
    false,
    LayoutMode::NORMAL>;
using ValueBiasType = AscendC::MatmulType<
    AscendC::TPosition::GM, CubeFormat::ND, float>;
__aicore__ constexpr static auto GetValueMatmulTiling()
{
    auto tiling = AscendC::GetMatmulApiTiling<
        ValueAType, ValueBType, ValueCType, ValueBiasType>(
            GetValueMatmulConfig());
    constexpr int32_t BATCH_PER_CORE = PIPELINE_ROWS;
    tiling.ALayoutInfoB = BATCH_PER_CORE;
    tiling.ALayoutInfoS = HEADS;
    tiling.ALayoutInfoN = 1;
    tiling.ALayoutInfoG = 1;
    tiling.ALayoutInfoD = TOPK;
    tiling.BLayoutInfoB = BATCH_PER_CORE;
    tiling.BLayoutInfoS = DIM;
    tiling.BLayoutInfoN = 1;
    tiling.BLayoutInfoG = 1;
    tiling.BLayoutInfoD = TOPK;
    tiling.CLayoutInfoB = BATCH_PER_CORE;
    tiling.CLayoutInfoS1 = HEADS;
    tiling.CLayoutInfoN = 1;
    tiling.CLayoutInfoG = 1;
    tiling.CLayoutInfoS2 = DIM;
    tiling.BatchNum = BATCH_PER_CORE;
    return tiling;
}
constexpr static auto VALUE_MATMUL_TILING =
    GetValueMatmulTiling();

class ValueMatmulKernel {
public:
    __aicore__ inline ValueMatmulKernel() {}

    __aicore__ inline void Init(
        GM_ADDR weights,
        GM_ADDR selected,
        GM_ADDR output)
    {
        weightsGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(weights),
            static_cast<uint64_t>(ROWS) * HEADS * TOPK);
        selectedGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(selected),
            static_cast<uint64_t>(ROWS) * TOPK * DIM);
        outBf16Gm.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t *>(output),
            static_cast<uint64_t>(ROWS) * HEADS * DIM);
    }

    __aicore__ inline void Process(AscendC::TPipe *pipe)
    {
        REGIST_MATMUL_OBJ(
            pipe,
            nullptr,
            matmulObj,
            static_cast<TCubeTiling *>(nullptr));
        matmulObj.SetOrgShape(HEADS, DIM, TOPK);
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        constexpr uint32_t AIC_CORES = 20;
        constexpr uint32_t BATCH_PER_CORE = ROWS / AIC_CORES;
        const uint64_t baseRow =
            static_cast<uint64_t>(blockIdx) * BATCH_PER_CORE;
        const uint64_t weightsOffset = baseRow * HEADS * TOPK;
        const uint64_t selectedOffset = baseRow * TOPK * DIM;
        const uint64_t outputOffset = baseRow * HEADS * DIM;
        matmulObj.SetTail(HEADS, DIM, TOPK);
        matmulObj.SetTensorA(weightsGm[weightsOffset], false);
        matmulObj.SetTensorB(selectedGm[selectedOffset], false);
#if defined(SPLIT_CORE_CUBE)
        matmulObj.SetBatchNum(BATCH_PER_CORE, BATCH_PER_CORE);
        matmulObj.IterateBatch(
            outBf16Gm[outputOffset],
            false,
            0,
            false,
            HEADS * TOPK,
            TOPK * DIM,
            HEADS * DIM);
#else
        matmulObj.IterateBatch(
            outBf16Gm[outputOffset],
            BATCH_PER_CORE,
            BATCH_PER_CORE,
            false,
            HEADS * TOPK,
            TOPK * DIM,
            HEADS * DIM);
#endif
        matmulObj.End();
    }

    __aicore__ inline void ProcessPipelined(AscendC::TPipe *pipe)
    {
        REGIST_MATMUL_OBJ(
            pipe,
            nullptr,
            matmulObj,
            static_cast<TCubeTiling *>(nullptr));
        matmulObj.SetOrgShape(HEADS, DIM, TOPK);
        matmulObj.SetTail(HEADS, DIM, TOPK);
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        constexpr uint32_t AIC_CORES = 20;
        constexpr uint32_t BATCH_PER_CORE = ROWS / AIC_CORES;
        const uint32_t baseRow = blockIdx * BATCH_PER_CORE;
        for (uint32_t chunkStart = 0;
             chunkStart < BATCH_PER_CORE;
             chunkStart += PIPELINE_ROWS) {
            AscendC::WaitEvent(VALUE_PIPELINE_EVENT_ID);
            uint32_t chunkRows = BATCH_PER_CORE - chunkStart;
            if (chunkRows > PIPELINE_ROWS) {
                chunkRows = PIPELINE_ROWS;
            }
            const uint64_t chunkBaseRow = baseRow + chunkStart;
            const uint64_t weightsOffset =
                chunkBaseRow * HEADS * TOPK;
            const uint64_t selectedOffset =
                chunkBaseRow * TOPK * DIM;
            const uint64_t outputOffset =
                chunkBaseRow * HEADS * DIM;
            matmulObj.SetTensorA(weightsGm[weightsOffset], false);
            matmulObj.SetTensorB(selectedGm[selectedOffset], false);
#if defined(SPLIT_CORE_CUBE)
            matmulObj.SetBatchNum(chunkRows, chunkRows);
            matmulObj.IterateBatch(
                outBf16Gm[outputOffset],
                false,
                0,
                false,
                HEADS * TOPK,
                TOPK * DIM,
                HEADS * DIM);
#else
            matmulObj.IterateBatch(
                outBf16Gm[outputOffset],
                chunkRows,
                chunkRows,
                false,
                HEADS * TOPK,
                TOPK * DIM,
                HEADS * DIM);
#endif
        }
        matmulObj.End();
    }

    AscendC::Matmul<
        ValueAType,
        ValueBType,
        ValueCType,
        ValueBiasType,
        VALUE_MATMUL_TILING> matmulObj;

private:
    AscendC::GlobalTensor<half> weightsGm;
    AscendC::GlobalTensor<half> selectedGm;
    AscendC::GlobalTensor<bfloat16_t> outBf16Gm;
};

class PackOutputKernel {
public:
    __aicore__ inline PackOutputKernel() {}

    __aicore__ inline void Init(
        GM_ADDR valueOutput,
        GM_ADDR output)
    {
        valueOutputGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(valueOutput),
            static_cast<uint64_t>(ROWS) * HEADS * DIM);
        outBf16Gm.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t *>(output),
            static_cast<uint64_t>(ROWS) * HEADS * DIM);
        pipe.InitBuffer(
            valueQueue,
            1,
            HEADS * DIM * sizeof(float));
        pipe.InitBuffer(
            outBf16Queue,
            1,
            HEADS * DIM * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process()
    {
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t blockNum = AscendC::GetBlockNum();
        for (uint32_t row = blockIdx; row < ROWS; row += blockNum) {
            const uint64_t rowOffset =
                static_cast<uint64_t>(row) * HEADS * DIM;
            auto valueLocal = valueQueue.AllocTensor<float>();
            AscendC::DataCopy(
                valueLocal,
                valueOutputGm[rowOffset],
                HEADS * DIM);
            valueQueue.EnQue(valueLocal);
            auto valueCopy = valueQueue.DeQue<float>();
            auto rowOutput =
                outBf16Queue.AllocTensor<bfloat16_t>();
            AscendC::Cast(
                rowOutput,
                valueCopy,
                AscendC::RoundMode::CAST_RINT,
                64,
                HEADS * DIM / 64,
                {1, 1, 4, 8});
            AscendC::PipeBarrier<PIPE_V>();
            valueQueue.FreeTensor(valueCopy);
            outBf16Queue.EnQue(rowOutput);
            auto rowCopy =
                outBf16Queue.DeQue<bfloat16_t>();
            AscendC::DataCopy(
                outBf16Gm[rowOffset],
                rowCopy,
                HEADS * DIM);
            outBf16Queue.FreeTensor(rowCopy);
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> valueQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outBf16Queue;
    AscendC::GlobalTensor<float> valueOutputGm;
    AscendC::GlobalTensor<bfloat16_t> outBf16Gm;
};

__global__ __aicore__ void gather_selected(
    GM_ADDR kv,
    GM_ADDR topkIdx,
    GM_ADDR selected,
    GM_ADDR selectedHalf)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GatherSelectedKernel op;
    op.Init(kv, topkIdx, selected, selectedHalf);
    op.Process(nullptr);
}

__global__ __aicore__ void sparse_attention_scores(
    GM_ADDR q,
    GM_ADDR selected,
    GM_ADDR scores)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    AscendC::TPipe pipe;
    ScoreMatmulKernel op;
    op.Init(q, selected, scores);
    op.Process(&pipe);
}

__global__ __aicore__ void sparse_attention_gather_scores(
    GM_ADDR kv,
    GM_ADDR topkIdx,
    GM_ADDR selected,
    GM_ADDR selectedHalf,
    GM_ADDR q,
    GM_ADDR scores,
    GM_ADDR attnSink,
    GM_ADDR weights,
    GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        uint16_t invalidMasks[ROWS_PER_AIV];
        {
            GatherSelectedKernel gatherOp;
            gatherOp.Init(kv, topkIdx, selected, selectedHalf);
            gatherOp.Process(invalidMasks);
        }
        AscendC::WaitEvent(SCORE_DONE_EVENT_ID);
        {
            SoftmaxWeightsKernel weightsOp;
            weightsOp.Init(attnSink, topkIdx, scores, weights);
            weightsOp.Process<true, true>(
                invalidMasks, 0, PIPELINE_AIV_ROWS);
            AscendC::WaitEvent(SCORE_DONE_EVENT_ID);
            weightsOp.Process<true, false>(
                invalidMasks, PIPELINE_AIV_ROWS, ROWS_PER_AIV);
        }
        return;
    }
    if ASCEND_IS_AIC {
        {
            AscendC::TPipe pipe;
            ScoreMatmulKernel scoreOp;
            scoreOp.Init(q, selected, scores);
            scoreOp.ProcessPipelined(&pipe);
        }
        AscendC::NotifyEvent<PIPE_FIX>(SCORE_DONE_EVENT_ID);
        {
            AscendC::TPipe pipe;
            ValueMatmulKernel valueOp;
            valueOp.Init(weights, selectedHalf, output);
            valueOp.ProcessPipelined(&pipe);
        }
    }
}

__global__ __aicore__ void sparse_attention_weights(
    GM_ADDR attnSink,
    GM_ADDR topkIdx,
    GM_ADDR scores,
    GM_ADDR weights)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SoftmaxWeightsKernel op;
    op.Init(attnSink, topkIdx, scores, weights);
    op.Process<false, true>(nullptr, 0, ROWS_PER_AIV);
}

__global__ __aicore__ void sparse_attention_values(
    GM_ADDR weights,
    GM_ADDR selected,
    GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    AscendC::TPipe pipe;
    ValueMatmulKernel op;
    op.Init(weights, selected, output);
    op.Process(&pipe);
}

__global__ __aicore__ void sparse_attention_weights_values(
    GM_ADDR attnSink,
    GM_ADDR topkIdx,
    GM_ADDR scores,
    GM_ADDR weights,
    GM_ADDR selected,
    GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        SoftmaxWeightsKernel weightsOp;
        weightsOp.Init(attnSink, topkIdx, scores, weights);
        weightsOp.Process<false, true>(nullptr, 0, ROWS_PER_AIV);
        return;
    }
    if ASCEND_IS_AIC {
        AscendC::TPipe pipe;
        ValueMatmulKernel valueOp;
        valueOp.Init(weights, selected, output);
        valueOp.ProcessPipelined(&pipe);
    }
}

__global__ __aicore__ void sparse_attention_pack_output(
    GM_ADDR valueOutput,
    GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    PackOutputKernel op;
    op.Init(valueOutput, output);
    op.Process();
}

at::Tensor run_sparse_attention(
    const at::Tensor &q,
    const at::Tensor &kv,
    const at::Tensor &attnSink,
    const at::Tensor &topkIdx)
{
    TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q must be bfloat16");
    TORCH_CHECK(kv.scalar_type() == at::kBFloat16, "kv must be bfloat16");
    TORCH_CHECK(attnSink.scalar_type() == at::kFloat, "attn_sink must be float32");
    TORCH_CHECK(topkIdx.scalar_type() == at::kInt, "topk_idxs must be int32");
    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    TORCH_CHECK(kv.is_contiguous(), "kv must be contiguous");
    TORCH_CHECK(attnSink.is_contiguous(), "attn_sink must be contiguous");
    TORCH_CHECK(topkIdx.is_contiguous(), "topk_idxs must be contiguous");
    TORCH_CHECK(q.sizes() == at::IntArrayRef({8, 2600, 64, 128}), "unexpected q shape");
    TORCH_CHECK(kv.sizes() == at::IntArrayRef({8, 32, 128}), "unexpected kv shape");
    TORCH_CHECK(attnSink.sizes() == at::IntArrayRef({64}), "unexpected attn_sink shape");
    TORCH_CHECK(topkIdx.sizes() == at::IntArrayRef({8, 2600, 16}), "unexpected topk shape");

    at::Tensor selected = at::empty(
        {8, 2600, 16, 64}, q.options().dtype(at::kFloat));
    at::Tensor selectedHalf = at::empty(
        {8, 2600, 16, 128}, q.options().dtype(at::kHalf));
    at::Tensor scores = at::empty(
        {8, 2600, 64, 16}, q.options().dtype(at::kHalf));
    at::Tensor weights = at::empty(
        {8, 2600, 64, 16}, q.options().dtype(at::kHalf));
    at::Tensor output = at::empty(
        {8, 2600, 64, 64}, q.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto qPtr = static_cast<uint8_t *>(const_cast<void *>(q.storage().data()));
    auto kvPtr = static_cast<uint8_t *>(const_cast<void *>(kv.storage().data()));
    auto sinkPtr = static_cast<uint8_t *>(const_cast<void *>(attnSink.storage().data()));
    auto idxPtr = static_cast<uint8_t *>(const_cast<void *>(topkIdx.storage().data()));
    auto selectedPtr = static_cast<uint8_t *>(selected.mutable_data_ptr());
    auto selectedHalfPtr =
        static_cast<uint8_t *>(selectedHalf.mutable_data_ptr());
    auto scoresPtr = static_cast<uint8_t *>(scores.mutable_data_ptr());
    auto weightsPtr = static_cast<uint8_t *>(weights.mutable_data_ptr());
    auto outPtr = static_cast<uint8_t *>(output.mutable_data_ptr());
    auto launch = [=]() -> int {
        sparse_attention_gather_scores<<<20, nullptr, stream>>>(
            kvPtr,
            idxPtr,
            selectedPtr,
            selectedHalfPtr,
            qPtr,
            scoresPtr,
            sinkPtr,
            weightsPtr,
            outPtr);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2(
        "huawei_sparse_attention_cube_score_value", launch);
    return output;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("run", &run_sparse_attention, "Fused Task 11 Ascend C sparse attention");
}
'''

    cmake_source = r'''
cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

execute_process(
    COMMAND python3 -c "import os, torch; print(os.path.dirname(torch.__file__))"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_PATH)
execute_process(
    COMMAND python3 -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_NPU_PATH)
execute_process(
    COMMAND python3 -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_CXX11_ABI)
execute_process(
    COMMAND python3 -m pybind11 --includes
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE PYBIND11_INC)
string(REPLACE " " ";" PYBIND11_INC ${PYBIND11_INC})
execute_process(
    COMMAND python3-config --extension-suffix
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE PYBIND11_SUFFIX)

project(task11_sparse_attention LANGUAGES ASC CXX)

add_library(task11_sparse_attention SHARED sparse_attention.asc)
target_link_libraries(task11_sparse_attention PRIVATE torch_npu)
target_link_directories(task11_sparse_attention PRIVATE
    ${TORCH_PATH}/lib
    ${TORCH_NPU_PATH}/lib)
target_include_directories(task11_sparse_attention PRIVATE
    ${TORCH_NPU_PATH}/include
    ${TORCH_PATH}/include
    ${TORCH_PATH}/include/torch/csrc/api/include)
target_compile_definitions(task11_sparse_attention PRIVATE
    _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI}
    TORCH_EXTENSION_NAME=@MODULE@)
target_compile_options(task11_sparse_attention PRIVATE
    ${PYBIND11_INC}
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
    -O3
    -fPIC)
set_target_properties(task11_sparse_attention PROPERTIES
    OUTPUT_NAME @MODULE@${PYBIND11_SUFFIX}
    PREFIX ""
    SUFFIX "")
'''
    return ascend_source, cmake_source


def _load_sparse_attention_extension():
    ascend_source, cmake_template = _extension_sources()
    source_key = hashlib.sha256(
        (ascend_source + cmake_template).encode("utf-8")
    ).hexdigest()[:16]
    module_name = "task11_sparse_attention_" + source_key
    cmake_source = cmake_template.replace("@MODULE@", module_name)

    source_root = Path(tempfile.gettempdir()) / (
        "task11_sparse_attention_" + source_key
    )
    build_root = source_root / "build"
    source_root.mkdir(parents=True, exist_ok=True)
    source_path = source_root / "sparse_attention.asc"
    cmake_path = source_root / "CMakeLists.txt"
    if not source_path.exists() or source_path.read_text() != ascend_source:
        source_path.write_text(ascend_source, encoding="utf-8")
    if not cmake_path.exists() or cmake_path.read_text() != cmake_source:
        cmake_path.write_text(cmake_source, encoding="utf-8")

    shared_objects = list(build_root.glob(module_name + "*.so"))
    if not shared_objects:
        env = os.environ.copy()
        ascend_home = env.get("ASCEND_HOME_PATH") or env.get("ASCEND_INSTALL_PATH")
        if ascend_home:
            ascend_cmake = str(
                Path(ascend_home)
                / "compiler"
                / "tikcpp"
                / "ascendc_kernel_cmake"
            )
            old_prefix = env.get("CMAKE_PREFIX_PATH", "")
            env["CMAKE_PREFIX_PATH"] = (
                ascend_cmake + (":" + old_prefix if old_prefix else "")
            )
        configure = subprocess.run(
            ["cmake", "-S", str(source_root), "-B", str(build_root)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=600,
        )
        if configure.returncode != 0:
            raise RuntimeError("Ascend C configure failed:\n" + configure.stdout)
        build = subprocess.run(
            ["cmake", "--build", str(build_root), "--parallel", "8"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=600,
        )
        if build.returncode != 0:
            raise RuntimeError("Ascend C build failed:\n" + build.stdout)
        shared_objects = list(build_root.glob(module_name + "*.so"))
    if len(shared_objects) != 1:
        raise RuntimeError(
            "expected exactly one compiled Ascend C extension, found "
            + str([str(path) for path in shared_objects])
        )

    spec = importlib.util.spec_from_file_location(module_name, shared_objects[0])
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to create Ascend C extension module spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


class ModelNew(nn.Module):
    def __init__(self, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.softmax_scale = head_dim ** -0.5
        self.attn_sink = nn.Parameter(
            torch.zeros(n_heads, dtype=torch.float32, device="npu")
        )
        self.__dict__["_ascend_extension"] = _load_sparse_attention_extension()

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk_idxs: torch.Tensor,
    ) -> torch.Tensor:
        packed_output = self._ascend_extension.run(
            q, kv, self.attn_sink, topk_idxs
        )
        return packed_output.view(torch.bfloat16).view(
            8, 2600, 64, 128
        )


def get_inputs():
    q = torch.randn(8, 2600, 64, 128, dtype=torch.bfloat16)
    kv = torch.randn(8, 32, 128, dtype=torch.bfloat16)
    topk_idxs = torch.randint(0, 32, (8, 2600, 16), dtype=torch.int32)
    return [q, kv, topk_idxs]


def get_init_inputs():
    return [64, 128]
