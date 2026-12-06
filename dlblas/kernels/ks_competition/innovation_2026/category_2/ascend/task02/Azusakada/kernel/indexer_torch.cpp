#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <cstdio>
#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"
#include "adv_api/matmul/matmul_tiling.h"
#include "adv_api/sort/topk_tiling.h"
#include <torch/extension.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" void indexer_qlin_do(uint32_t n, void* l, void* s, uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* t, uint8_t* p);
extern "C" void indexer_rope_do(uint32_t n, void* l, void* s, uint8_t* q, uint8_t* f0, uint8_t* f1, uint8_t* p);
extern "C" void indexer_rope_swap_do(uint32_t n, void* l, void* s, uint8_t* q, uint8_t* f0, uint8_t* f1, uint8_t* p);
extern "C" void indexer_weights_do(uint32_t n, void* l, void* s, uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* t, uint8_t* p);
extern "C" void indexer_scale_do(uint32_t n, void* l, void* s, uint8_t* c, uint8_t* p);
extern "C" void indexer_es_do(uint32_t n, void* l, void* s, uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* t, uint8_t* p);
extern "C" void indexer_reduce_do(uint32_t n, void* l, void* s, uint8_t* e, uint8_t* w, uint8_t* o, uint8_t* p);
extern "C" void indexer_topk_do(uint32_t n, void* l, void* s, uint8_t* src, uint8_t* out, uint8_t* t, uint8_t* p);

namespace ascend_kernel {

namespace {

constexpr uint32_t kBlockDim = 20;  // cube (AIC) cores
constexpr uint32_t kVecDim = 40;   // vector (AIV) cores
constexpr int32_t kRatio = 4;
constexpr int32_t kHeads = 16;
constexpr int32_t kHeadDim = 64;
constexpr int32_t kDim = 1024;
constexpr int32_t kQLora = 256;
constexpr int32_t kRD = 32;
constexpr int32_t kRopeElems = kHeads * kRD;
constexpr int32_t kKvPos = 650;
constexpr int32_t kTopK = 128;
constexpr int32_t kCStride = 672;
constexpr float kScale = 0.03125f;  // 64^-0.5 * 16^-0.5

struct PQ { int32_t M, N, K, ncore, mchunk, msub; };
struct PR { int32_t rows, ncore, seqlen, rd; };
struct PW { int32_t M, N, K, ncore, mchunk, msub; float scale; };
struct PS { int32_t rows, ncore, N; float scale; };
struct PE { int32_t M, N, K, ncore, mchunk, msub, cstride, perB, batch; };
struct PZ { int32_t rows, ncore, seqlen, H, N, cstride, ratio, start_pos, mode; };
struct PT { int32_t rows, ncore, seqlen, ratio, start_pos, K, OUTTER, INNER; int32_t N, offset; };

#define TORCH_CHECK_ACL(expr)                                                       \
    do {                                                                            \
        aclError err_ = (expr);                                                     \
        TORCH_CHECK(err_ == ACL_SUCCESS, "acl error ", (int)err_, " at line ", __LINE__); \
    } while (0)

struct Ctx {
    bool ready = false;
    int32_t rows = 0;
    int32_t lastStartPos = -1;
    int32_t lastOffset = -1;
    int64_t chunkParamKey = -1;
    uint8_t* tdq = nullptr; uint8_t* tdw = nullptr; uint8_t* tde = nullptr; uint8_t* tdt = nullptr;
    uint8_t* pq = nullptr; uint8_t* pr = nullptr; uint8_t* pw = nullptr; uint8_t* ps = nullptr;
    uint8_t* pe = nullptr; uint8_t* pz = nullptr; uint8_t* pt = nullptr;
    uint8_t* qbuf = nullptr; uint8_t* wbuf = nullptr; uint8_t* esbuf = nullptr; uint8_t* scorebuf = nullptr;
    uint8_t* f0buf = nullptr; uint8_t* f1buf = nullptr;
    size_t qbytes = 0, wbytes = 0, esbytes = 0, scorebytes = 0, fbytes = 0;
    bool scoreFilled = false;
    bool f0Ready = false;
    bool f0Swap = false;
    uintptr_t f0KeyPtr = 0;
    int64_t f0KeySL = 0;
    uint64_t f0KeyVer = 0;
    aclrtStream stream2 = nullptr;
    aclrtStream stream3 = nullptr;
    aclrtEvent ev[8] = {nullptr};
    aclrtEvent evR[8] = {nullptr};
    aclrtEvent evQ = nullptr;
    aclrtEvent evDone = nullptr;
    aclrtEvent evW = nullptr;
    aclrtEvent evT[16] = {nullptr};
};

Ctx& gCtx() { static Ctx c; return c; }

void ensureReady(int32_t rows) {
    Ctx& c = gCtx();
    if (c.ready && c.rows == rows) return;

    auto* plat = platform_ascendc::PlatformAscendCManager::GetInstance();

    auto mk = [](uint8_t** d, size_t n) { TORCH_CHECK_ACL(aclrtMalloc((void**)d, n, ACL_MEM_MALLOC_HUGE_FIRST)); };
    mk(&c.tdq, 2048); mk(&c.tdw, 2048); mk(&c.tde, 2048); mk(&c.tdt, 8192);
    mk(&c.pq, 128); mk(&c.pr, 128); mk(&c.pw, 128); mk(&c.ps, 128);
    mk(&c.pe, 128); mk(&c.pz, 128); mk(&c.pt, 128);

    AscendC::tiling::TCubeTiling tc;
    auto cfgMM = [&](int M, int N, int K) {
        matmul_tiling::MatmulApiTiling tt;
        tt.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16, false);
        tt.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16, true);
        tt.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BF16);
        tt.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
        tt.SetShape(M, N, K);
        tt.SetOrgShape(M, N, K);
        return tt.GetTiling(tc);
    };
    std::memset(&tc, 0, sizeof(tc));
    cfgMM(96, 1024, 256);
    TORCH_CHECK_ACL(aclrtMemcpy(c.tdq, 2048, &tc, sizeof(tc), ACL_MEMCPY_HOST_TO_DEVICE));
    std::memset(&tc, 0, sizeof(tc));
    cfgMM(128, 16, 1024);
    TORCH_CHECK_ACL(aclrtMemcpy(c.tdw, 2048, &tc, sizeof(tc), ACL_MEMCPY_HOST_TO_DEVICE));
    std::memset(&tc, 0, sizeof(tc));
    cfgMM(128, 650, 64);
    TORCH_CHECK_ACL(aclrtMemcpy(c.tde, 2048, &tc, sizeof(tc), ACL_MEMCPY_HOST_TO_DEVICE));
    uint8_t hostTiling[8192];
    std::memset(hostTiling, 0, sizeof(hostTiling));
    constexpr int topkInners[18] = {
        128, 160, 192, 224, 256, 288, 320, 352, 384,
        416, 448, 480, 512, 544, 576, 608, 640, kCStride};
    for (int i = 0; i < 18; ++i) {
        AscendC::tiling::TopkTiling tt;
        bool ok = AscendC::TopKTilingFunc(*plat, topkInners[i], 32, kTopK, 4, false,
            AscendC::TopKMode::TOPK_NORMAL, true, tt);
        TORCH_CHECK(ok, "indexer_v1: topk tiling failed for inner=", topkInners[i]);
        std::memcpy(hostTiling + i * 256, &tt, sizeof(tt));
    }
    TORCH_CHECK_ACL(aclrtMemcpy(c.tdt, 8192, hostTiling, 8192, ACL_MEMCPY_HOST_TO_DEVICE));

    size_t qbytes = (size_t)rows * kDim * 2;
    size_t wbytes = (size_t)rows * kHeads * 2;
    size_t esbytes = (size_t)rows * kHeads * kCStride * 2;
    size_t scorebytes = (size_t)rows * kCStride * 4;
    size_t fbytes = 2600 * kRopeElems * 4;
    mk(&c.qbuf, qbytes); mk(&c.wbuf, wbytes); mk(&c.esbuf, esbytes); mk(&c.scorebuf, scorebytes);
    mk(&c.f0buf, fbytes); mk(&c.f1buf, fbytes);
    if (c.stream2 == nullptr) {
        TORCH_CHECK_ACL(aclrtCreateStreamWithConfig(&c.stream2, 0, ACL_STREAM_FAST_LAUNCH));
        TORCH_CHECK_ACL(aclrtCreateStreamWithConfig(&c.stream3, 0, ACL_STREAM_FAST_LAUNCH));
        for (auto& e : c.ev) TORCH_CHECK_ACL(aclrtCreateEvent(&e));
        for (auto& e : c.evR) TORCH_CHECK_ACL(aclrtCreateEvent(&e));
        for (auto& e : c.evT) TORCH_CHECK_ACL(aclrtCreateEvent(&e));
        TORCH_CHECK_ACL(aclrtCreateEvent(&c.evQ));
        TORCH_CHECK_ACL(aclrtCreateEvent(&c.evDone));
        TORCH_CHECK_ACL(aclrtCreateEvent(&c.evW));
    }
    c.qbytes = qbytes; c.wbytes = wbytes; c.esbytes = esbytes; c.scorebytes = scorebytes;
    c.fbytes = fbytes; c.f0Ready = false;

    c.rows = rows;
    c.ready = true;
    c.scoreFilled = false;
    c.lastStartPos = -1;  // force P re-upload on next forward
    c.lastOffset = -1;
    c.chunkParamKey = -1;
    c.f0Ready = false;    // force f0E/f1E rebuild
}

void fillParams(int32_t rows, int32_t start_pos, int32_t offset) {
    Ctx& c = gCtx();
    if (c.ready && c.lastStartPos == start_pos && c.lastOffset == offset) return;
    PQ q{rows, kDim, kQLora, (int32_t)kBlockDim, 96, 1};
    PR r{rows, (int32_t)kVecDim, 2600, kRD};
    PW w{rows, kHeads, kDim, (int32_t)kBlockDim, 128, 1, kScale};
    PS s{rows, (int32_t)kVecDim, kHeads, kScale};
    PE e{rows * kHeads, kKvPos, kHeadDim, (int32_t)kBlockDim, 128, 1, kCStride,
         rows * kHeads / 8, start_pos};
    const char* rmEnv = getenv("INDEXER_RMODE");
    int rmode = rmEnv ? atoi(rmEnv) : 4;
    PZ z{rows, (int32_t)kVecDim, 2600, kHeads, kKvPos, kCStride, kRatio, start_pos, rmode};
    PT t{rows, (int32_t)kVecDim, 2600, kRatio, start_pos, kTopK, 32, kCStride, kKvPos, offset};
    TORCH_CHECK_ACL(aclrtMemcpy(c.pq, 128, &q, sizeof(q), ACL_MEMCPY_HOST_TO_DEVICE));
    TORCH_CHECK_ACL(aclrtMemcpy(c.pr, 128, &r, sizeof(r), ACL_MEMCPY_HOST_TO_DEVICE));
    TORCH_CHECK_ACL(aclrtMemcpy(c.pw, 128, &w, sizeof(w), ACL_MEMCPY_HOST_TO_DEVICE));
    TORCH_CHECK_ACL(aclrtMemcpy(c.ps, 128, &s, sizeof(s), ACL_MEMCPY_HOST_TO_DEVICE));
    TORCH_CHECK_ACL(aclrtMemcpy(c.pe, 128, &e, sizeof(e), ACL_MEMCPY_HOST_TO_DEVICE));
    TORCH_CHECK_ACL(aclrtMemcpy(c.pz, 128, &z, sizeof(z), ACL_MEMCPY_HOST_TO_DEVICE));
    TORCH_CHECK_ACL(aclrtMemcpy(c.pt, 128, &t, sizeof(t), ACL_MEMCPY_HOST_TO_DEVICE));
    c.lastStartPos = start_pos;
    c.lastOffset = offset;
}

void fillChunkParams(int32_t rows, int32_t batches, int32_t nch, int32_t start_pos,
                     int32_t offset, bool topkOnce) {
    Ctx& c = gCtx();
    const char* rmEnv = getenv("INDEXER_RMODE");
    int rmode = rmEnv ? atoi(rmEnv) : 4;
    int64_t key = rows;
    key = key * 17 + batches;
    key = key * 17 + nch;
    key = key * 2609 + start_pos;
    key = key * 2609 + offset;
    key = key * 17 + rmode;
    key = key * 2 + (topkOnce ? 1 : 0);
    if (c.chunkParamKey == key) return;
    int32_t rB = rows / nch;
    int32_t perBatchRows = (rows / batches) * kHeads;
    PE eB{rB * kHeads, kKvPos, kHeadDim, (int32_t)kBlockDim, 128, 1, kCStride,
          perBatchRows, start_pos};
    PZ zB{rB, (int32_t)kVecDim, 2600, kHeads, kKvPos, kCStride, kRatio,
          start_pos, rmode};
    PT tB{topkOnce ? rows : rB, (int32_t)kVecDim, 2600, kRatio, start_pos,
          kTopK, 32, kCStride, kKvPos, offset};
    TORCH_CHECK_ACL(aclrtMemcpy(c.pe, 128, &eB, sizeof(eB), ACL_MEMCPY_HOST_TO_DEVICE));
    TORCH_CHECK_ACL(aclrtMemcpy(c.pz, 128, &zB, sizeof(zB), ACL_MEMCPY_HOST_TO_DEVICE));
    TORCH_CHECK_ACL(aclrtMemcpy(c.pt, 128, &tB, sizeof(tB), ACL_MEMCPY_HOST_TO_DEVICE));
    c.chunkParamKey = key;
}

at::Tensor indexer_v1_core(const at::Tensor& x, const at::Tensor& qr, const at::Tensor& freqs,
                           const at::Tensor& kv, const at::Tensor& wq, const at::Tensor& wp,
                           at::Tensor out, int64_t start_pos, int64_t offset) {
    TORCH_CHECK(x.is_privateuseone(), "indexer_v1: x must be on NPU");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "indexer_v1: x must be bf16");
    TORCH_CHECK(x.dim() == 3 && x.size(2) == kDim, "indexer_v1: x must be [B,SL,1024]");
    TORCH_CHECK(qr.is_privateuseone() && qr.scalar_type() == at::kBFloat16 && qr.dim() == 3 &&
                qr.size(0) == x.size(0) && qr.size(1) == x.size(1) && qr.size(2) == kQLora,
                "indexer_v1: qr must be [B,SL,256] bf16 on NPU");
    TORCH_CHECK(freqs.is_privateuseone() && freqs.scalar_type() == at::kFloat && freqs.dim() == 2 &&
                freqs.size(0) >= x.size(1) && freqs.size(1) == kRD,
                "indexer_v1: freqs must be [SL,64] f32 on NPU");
    TORCH_CHECK(kv.is_privateuseone() && kv.scalar_type() == at::kBFloat16 && kv.dim() == 3 &&
                kv.size(0) == x.size(0) && kv.size(1) == kKvPos && kv.size(2) == kHeadDim,
                "indexer_v1: kv_cache must be [B,650,64] bf16 on NPU");
    TORCH_CHECK(wq.is_privateuseone() && wq.scalar_type() == at::kBFloat16 && wq.dim() == 2 &&
                wq.size(0) == kHeads * kHeadDim && wq.size(1) == kQLora,
                "indexer_v1: wq must be [1024,256] bf16 on NPU");
    TORCH_CHECK(wp.is_privateuseone() && wp.scalar_type() == at::kBFloat16 && wp.dim() == 2 &&
                wp.size(0) == kHeads && wp.size(1) == kDim,
                "indexer_v1: weights_proj must be [16,1024] bf16 on NPU");
    TORCH_CHECK(out.is_privateuseone() && out.scalar_type() == at::kLong && out.dim() == 3 &&
                out.size(0) == x.size(0) && out.size(1) == x.size(1) && out.size(2) == kTopK,
                "indexer_v1: out must be [B,SL,128] int64 on NPU");
    TORCH_CHECK(out.device() == x.device(), "indexer_v1: input/output device mismatch");
    TORCH_CHECK(out.is_contiguous(), "indexer_v1: output must be contiguous");

    auto xc = x.is_contiguous() ? x : x.contiguous();
    auto qrc = qr.is_contiguous() ? qr : qr.contiguous();
    auto fc = freqs.is_contiguous() ? freqs : freqs.contiguous();
    auto kvc = kv.is_contiguous() ? kv : kv.contiguous();
    auto wqc = wq.is_contiguous() ? wq : wq.contiguous();
    auto wpc = wp.is_contiguous() ? wp : wp.contiguous();

    const int32_t rows = (int32_t)(xc.size(0) * xc.size(1));
    ensureReady(rows);
    fillParams(rows, (int32_t)start_pos, (int32_t)offset);

    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);

    Ctx& c = gCtx();
    if (!c.scoreFilled) {
        std::vector<float> init((size_t)rows * kCStride, -1e38f);
        TORCH_CHECK_ACL(aclrtMemcpy(c.scorebuf, c.scorebytes, init.data(), init.size() * 4,
                                    ACL_MEMCPY_HOST_TO_DEVICE));
        c.scoreFilled = true;
    }

    uint8_t* xp = reinterpret_cast<uint8_t*>(xc.mutable_data_ptr());
    uint8_t* qrp = reinterpret_cast<uint8_t*>(qrc.mutable_data_ptr());
    uint8_t* fp = reinterpret_cast<uint8_t*>(fc.mutable_data_ptr());
    uint8_t* kvp = reinterpret_cast<uint8_t*>(kvc.mutable_data_ptr());
    uint8_t* wqp = reinterpret_cast<uint8_t*>(wqc.mutable_data_ptr());
    uint8_t* wpp = reinterpret_cast<uint8_t*>(wpc.mutable_data_ptr());

    uint64_t freqsVer = fc.unsafeGetTensorImpl()->version_counter().current_version();

    int64_t sl = fc.size(0);
    uintptr_t freqKey = (uintptr_t)fp;
    const char* ropeSwapEnv = getenv("INDEXER_ROPE_SWAP");
    bool ropeSwap = !ropeSwapEnv || atoi(ropeSwapEnv) > 0;
    if (!c.f0Ready || c.f0KeyPtr != freqKey || c.f0KeySL != sl ||
        c.f0KeyVer != freqsVer || c.f0Swap != ropeSwap) {
        auto fhost = fc.to(at::kCPU);
        const float* fr = fhost.data_ptr<float>();
        std::vector<float> f0((size_t)2600 * kRopeElems, 0.0f),
                           f1((size_t)2600 * kRopeElems, 0.0f);
        for (int s = 0; s < (int)sl; ++s) {
            for (int h = 0; h < 16; ++h) {
                for (int p = 0; p < 16; ++p) {
                    size_t idx = (size_t)s * kRopeElems + (size_t)h * kRD + 2 * p;
                    float cs = fr[(size_t)s * kRD + 2 * p];
                    float sn = fr[(size_t)s * kRD + 2 * p + 1];
                    f0[idx] = cs;
                    f0[idx + 1] = ropeSwap ? cs : sn;
                    if (ropeSwap) { f1[idx] = -sn; f1[idx + 1] = sn; }
                }
            }
        }
        if (!ropeSwap) {
            for (size_t i = 0; i + 1 < f0.size(); ++i) f1[i] = f0[i + 1];
        }
        TORCH_CHECK_ACL(aclrtMemcpy(c.f0buf, c.fbytes, f0.data(), f0.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
        TORCH_CHECK_ACL(aclrtMemcpy(c.f1buf, c.fbytes, f1.data(), f1.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
        c.f0Ready = true; c.f0Swap = ropeSwap; c.f0KeyPtr = freqKey;
        c.f0KeySL = sl; c.f0KeyVer = freqsVer;
    }

    int nch = 4;
    const char* nchEnv = getenv("INDEXER_NCH");
    if (nchEnv && atoi(nchEnv) > 0 && rows % atoi(nchEnv) == 0) nch = atoi(nchEnv);
    if (nch > (int)xc.size(0)) nch = (int)xc.size(0);
    const char* topkOnceEnv = getenv("INDEXER_TOPK_ONCE");
    bool topkOnce = !topkOnceEnv || atoi(topkOnceEnv) > 0;
    bool chunked = nch >= 2 && nch <= 8 && rows % nch == 0;
    if (chunked) fillChunkParams(rows, (int32_t)kv.size(0), nch, (int32_t)start_pos,
                                 (int32_t)offset, topkOnce);

    const char* profEnv = getenv("INDEXER_PROF");
    bool prof = profEnv && atoi(profEnv) == 1;
    if (prof) TORCH_CHECK_ACL(aclrtRecordEvent(c.evT[0], aclStream));
    indexer_qlin_do(kBlockDim, nullptr, aclStream, qrp, wqp, c.qbuf, c.tdq, c.pq);
    if (prof) TORCH_CHECK_ACL(aclrtRecordEvent(c.evT[1], aclStream));
    if (ropeSwap) {
        indexer_rope_swap_do(kVecDim, nullptr, aclStream, c.qbuf, c.f0buf, c.f1buf, c.pr);
    } else {
        indexer_rope_do(kVecDim, nullptr, aclStream, c.qbuf, c.f0buf, c.f1buf, c.pr);
    }
    if (prof) TORCH_CHECK_ACL(aclrtRecordEvent(c.evT[2], aclStream));
    // The reduce stream is idle while qlin/RoPE/ES run on the origin stream.
    // Queue weights there first: it remains overlapped, while reduce naturally
    // inherits the dependency without an extra event and origin-stream wait.
    indexer_weights_do(kBlockDim, nullptr, c.stream2, xp, wpp, c.wbuf, c.tdw, c.pw);
    if (prof) TORCH_CHECK_ACL(aclrtRecordEvent(c.evT[3], c.stream2));
    if (chunked) {
        int32_t rB = rows / nch;
        size_t qStride = (size_t)rB * kHeads * kHeadDim * 2;
        size_t esStride = (size_t)rB * kHeads * kCStride * 2;
        size_t kvBatches = (size_t)(rB / (rows / (int32_t)kv.size(0)));
        size_t kvStride = kvBatches * (size_t)kKvPos * kHeadDim * 2;
        size_t wStride = (size_t)rB * kHeads * 2;
        size_t scStride = (size_t)rB * kCStride * 4;
        size_t outStride = (size_t)rB * kTopK * 8;
        const char* threeEnv = getenv("INDEXER_3STREAM");
        bool threeStream = threeEnv && atoi(threeEnv) > 0;
        const char* evEnv = getenv("INDEXER_EVWAIT");
        bool evWait = !evEnv || atoi(evEnv) > 0;
        if (prof) TORCH_CHECK_ACL(aclrtRecordEvent(c.evT[4], aclStream));
        for (int b = 0; b < nch; ++b) {
            indexer_es_do(kBlockDim, nullptr, aclStream, c.qbuf + (size_t)b * qStride, kvp + (size_t)b * kvStride,
                          c.esbuf + (size_t)b * esStride, c.tde, c.pe);
            TORCH_CHECK_ACL(aclrtRecordEvent(c.ev[b], aclStream));
        }
        if (prof) TORCH_CHECK_ACL(aclrtRecordEvent(c.evT[5], aclStream));
        if (prof) TORCH_CHECK_ACL(aclrtRecordEvent(c.evT[6], c.stream2));
        for (int b = 0; b < nch; ++b) {
            if (evWait) {
                TORCH_CHECK_ACL(aclrtStreamWaitEvent(c.stream2, c.ev[b]));
            } else {
                TORCH_CHECK_ACL(aclrtSynchronizeEvent(c.ev[b]));
            }
            indexer_reduce_do(kVecDim, nullptr, c.stream2, c.esbuf + (size_t)b * esStride,
                              c.wbuf + (size_t)b * wStride, c.scorebuf + (size_t)b * scStride, c.pz);
            if (!topkOnce || prof) TORCH_CHECK_ACL(aclrtRecordEvent(c.evR[b], c.stream2));
            if (prof) TORCH_CHECK_ACL(aclrtRecordEvent(c.evT[8], c.stream2));
            if (topkOnce) {
                continue;
            } else if (threeStream) {
                TORCH_CHECK_ACL(aclrtStreamWaitEvent(c.stream3, c.evR[b]));
                indexer_topk_do(kVecDim, nullptr, c.stream3, c.scorebuf + (size_t)b * scStride,
                                reinterpret_cast<uint8_t*>(out.mutable_data_ptr()) + b * outStride, c.tdt, c.pt);
            } else {
                indexer_topk_do(kVecDim, nullptr, c.stream2, c.scorebuf + (size_t)b * scStride,
                                reinterpret_cast<uint8_t*>(out.mutable_data_ptr()) + b * outStride, c.tdt, c.pt);
            }
        }
        if (topkOnce) {
            indexer_topk_do(kVecDim, nullptr, c.stream2, c.scorebuf,
                            reinterpret_cast<uint8_t*>(out.mutable_data_ptr()), c.tdt, c.pt);
        }
        if (prof) TORCH_CHECK_ACL(aclrtRecordEvent(c.evT[7], c.stream2));
        if (prof) TORCH_CHECK_ACL(aclrtRecordEvent(c.evT[9], c.stream3));
        aclrtStream outputStream = threeStream ? c.stream3 : c.stream2;
        TORCH_CHECK_ACL(aclrtRecordEvent(c.evDone, outputStream));
        TORCH_CHECK_ACL(aclrtStreamWaitEvent(aclStream, c.evDone));
        if (prof) {
            TORCH_CHECK_ACL(aclrtSynchronizeStream(outputStream));
            float tt[10];
            int pairs[10][2] = {{0,1},{1,2},{2,3},{4,5},{6,7},{8,9},{0,9}};
            const char* names[10] = {"qlin","rope","weights","es_all","reduce_all","topk_all","total"};
            for (int i = 0; i < 7; ++i) {
                aclrtEventElapsedTime(&tt[i], c.evT[pairs[i][0]], c.evT[pairs[i][1]]);
                printf("IDXPROF %s=%.1fus\n", names[i], tt[i] * 1000);
            }
            float es0 = 0, es7 = 0, r0 = 0, r7 = 0;
            aclrtEventElapsedTime(&es0, c.ev[0], c.ev[nch-1]);
            aclrtEventElapsedTime(&r0, c.evR[0], c.evR[nch-1]);
            aclrtEventElapsedTime(&r7, c.evT[6], c.evR[0]);
            printf("IDXPROF es_chain=%.1fus reduce_chain=%.1fus reduce_first_wait=%.1fus\n",
                   es0 * 1000, r0 * 1000, r7 * 1000);
        }
        return out;
    } else {
        indexer_es_do(kBlockDim, nullptr, aclStream, c.qbuf, kvp, c.esbuf, c.tde, c.pe);
        indexer_reduce_do(kVecDim, nullptr, aclStream, c.esbuf, c.wbuf, c.scorebuf, c.pz);
    }
    indexer_topk_do(kVecDim, nullptr, aclStream, c.scorebuf,
                    reinterpret_cast<uint8_t*>(out.mutable_data_ptr()), c.tdt, c.pt);
    return out;
}

at::Tensor indexer_v1_impl(const at::Tensor& x, const at::Tensor& qr, const at::Tensor& freqs,
                           const at::Tensor& kv, const at::Tensor& wq, const at::Tensor& wp,
                           int64_t start_pos, int64_t offset) {
    at::Tensor out = at::empty({x.size(0), x.size(1), kTopK},
                               at::TensorOptions().dtype(at::kLong).device(x.device()));
    return indexer_v1_core(x, qr, freqs, kv, wq, wp, out, start_pos, offset);
}

at::Tensor indexer_v1_out_impl(const at::Tensor& x, const at::Tensor& qr, const at::Tensor& freqs,
                               const at::Tensor& kv, const at::Tensor& wq, const at::Tensor& wp,
                               at::Tensor out, int64_t start_pos, int64_t offset) {
    return indexer_v1_core(x, qr, freqs, kv, wq, wp, out, start_pos, offset);
}

at::Tensor indexer_v1_meta(const at::Tensor& x, const at::Tensor& qr, const at::Tensor& freqs,
                           const at::Tensor& kv, const at::Tensor& wq, const at::Tensor& wp,
                           int64_t start_pos, int64_t offset) {
    return at::empty({x.size(0), x.size(1), kTopK},
                     at::TensorOptions().dtype(at::kLong).device(at::kMeta));
}

at::Tensor indexer_v1_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                               const at::Tensor&, const at::Tensor&, const at::Tensor&,
                               at::Tensor out, int64_t, int64_t) {
    return out;
}

TORCH_LIBRARY_FRAGMENT(npu, m) {
    m.def("indexer_v1(Tensor x, Tensor qr, Tensor freqs, Tensor kv, Tensor wq, Tensor wp, int start_pos, int offset) -> Tensor");
    m.def("indexer_v1_out(Tensor x, Tensor qr, Tensor freqs, Tensor kv, Tensor wq, Tensor wp, Tensor(a!) out, int start_pos, int offset) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m) {
    m.impl("indexer_v1", TORCH_FN(ascend_kernel::indexer_v1_impl));
    m.impl("indexer_v1_out", TORCH_FN(ascend_kernel::indexer_v1_out_impl));
}

TORCH_LIBRARY_IMPL(npu, Meta, m) {
    m.impl("indexer_v1", &ascend_kernel::indexer_v1_meta);
    m.impl("indexer_v1_out", &ascend_kernel::indexer_v1_out_meta);
}

}  // namespace
}  // namespace ascend_kernel
