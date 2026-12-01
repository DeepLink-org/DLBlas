#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cub/block/block_exchange.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <mcblas/mcblas.h>
#include <mcblas/mcblasLt.h>
#include <stdint.h>

namespace {

constexpr int kBatch = 8;
constexpr int kSequence = 2600;
constexpr int kQrDim = 256;
constexpr int kModelDim = 1024;
constexpr int kHeads = 16;
constexpr int kHeadDim = 64;
constexpr int kRopeDim = 32;
constexpr int kCandidates = 650;
constexpr int kTopK = 128;
constexpr float kWeightScale = 0.03125f;
#ifdef KS_FUSED_WMMA_QK
#define KS_PREAGGREGATE_SCORES
#endif
#ifndef KS_QK_CHUNKS
#define KS_QK_CHUNKS 1
#endif
constexpr int kQkChunks = KS_QK_CHUNKS;
static_assert(kSequence % kQkChunks == 0);
#ifndef KS_SORT_THREADS
#define KS_SORT_THREADS 128
#endif
#ifndef KS_SORT_ITEMS
#define KS_SORT_ITEMS 6
#endif
#ifndef KS_RADIX_BITS
#define KS_RADIX_BITS 4
#endif
#ifndef KS_RADIX_SELECT_FROM_ITEMS
#define KS_RADIX_SELECT_FROM_ITEMS 99
#endif
#ifndef KS_STRIPED_SCORE_LOAD_FROM_ITEMS
#define KS_STRIPED_SCORE_LOAD_FROM_ITEMS 99
#endif
#ifndef KS_ADAPTIVE_SIGN_SORT_FROM_ITEMS
#define KS_ADAPTIVE_SIGN_SORT_FROM_ITEMS 99
#endif
#ifndef KS_MEMOIZE_OUTER_SCAN
#define KS_MEMOIZE_OUTER_SCAN 1
#endif
#ifndef KS_INNER_SCAN_ALGORITHM
#define KS_INNER_SCAN_ALGORITHM cub::BLOCK_SCAN_WARP_SCANS
#endif
#ifndef KS_PREPARE_BLOCK
#define KS_PREPARE_BLOCK 256
#endif
#ifndef KS_HEAD_OUTER_ACCUM_FROM_ITEMS
#define KS_HEAD_OUTER_ACCUM_FROM_ITEMS 99
#endif
#ifndef KS_REGISTER_TOPK_WEIGHTS_FROM_ITEMS
#define KS_REGISTER_TOPK_WEIGHTS_FROM_ITEMS 99
#endif
constexpr int kSortThreads = KS_SORT_THREADS;
static_assert(
    kSortThreads == 64 || kSortThreads == 128 || kSortThreads == 256);
int g_qk_algo = MCBLAS_GEMM_DEFAULT_TENSOR_OP;
int g_q_projection_algo = MCBLAS_GEMM_DEFAULT_TENSOR_OP;

void set_qk_algo(int64_t algo) {
    g_qk_algo = static_cast<int>(algo);
}

void set_q_projection_algo(int64_t algo) {
    g_q_projection_algo = static_cast<int>(algo);
}

mcblasHandle_t blas_handle() {
    static mcblasHandle_t handle = [] {
        mcblasHandle_t result = nullptr;
        TORCH_CHECK(
            mcblasCreate(&result) == MCBLAS_STATUS_SUCCESS,
            "mcblasCreate failed");
        mcblasSetMathMode(result, MCBLAS_TENSOR_OP_MATH);
        return result;
    }();
    return handle;
}

#ifndef KS_QK_STREAMS
#define KS_QK_STREAMS 1
#endif
#if KS_QK_STREAMS > 1
// The QK stage issues kBatch * kQkChunks small batched GEMMs back to back on
// one stream. Each individual call is small enough that the GPU drains it
// before the next arrives, so the stage is partly launch bound. Spreading the
// batches over several streams lets independent calls overlap.
//
// Every GEMM keeps exactly the same m/n/k, batch count, leading dimensions and
// algo as the single-stream path, so MCBLAS selects the same kernel and the
// fp32 accumulation order is unchanged. Only the stream differs. This matters:
// changing the GEMM shape (for example KS_QK_CHUNKS=4) makes MCBLAS pick a
// different kernel, which reorders the K accumulation and changes the bf16
// scores enough to move top-k indices.
// One handle per stream: a single MCBLAS handle owns internal workspace, so
// driving concurrent streams through one handle would race on it.
struct QkStreamPool {
    cudaStream_t streams[KS_QK_STREAMS];
    mcblasHandle_t handles[KS_QK_STREAMS];
    cudaEvent_t ready;
    cudaEvent_t done[KS_QK_STREAMS];
    QkStreamPool() {
        cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);
        for (int i = 0; i < KS_QK_STREAMS; ++i) {
            cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming);
            TORCH_CHECK(
                mcblasCreate(&handles[i]) == MCBLAS_STATUS_SUCCESS,
                "mcblasCreate failed for qk stream ", i);
            mcblasSetMathMode(handles[i], MCBLAS_TENSOR_OP_MATH);
            mcblasSetStream(handles[i], streams[i]);
        }
    }
};

QkStreamPool& qk_stream_pool() {
    static QkStreamPool pool;
    return pool;
}
#endif

#ifdef KS_USE_LT_QK
struct LtQkConfig {
    mcblasLtHandle_t handle = nullptr;
    mcblasLtMatmulDesc_t operation = nullptr;
    mcblasLtMatrixLayout_t a = nullptr;
    mcblasLtMatrixLayout_t b = nullptr;
    mcblasLtMatrixLayout_t c = nullptr;

    LtQkConfig() {
#ifdef KS_TRANSPOSE_QK_LAYOUT
        constexpr int qk_ldb = kHeadDim;
        constexpr int qk_ldc = kCandidates;
#ifdef KS_DIRECT_HEAD_MAJOR_Q
        constexpr int64_t qk_b_stride =
            kBatch * kSequence * kHeadDim;
        constexpr int64_t qk_c_stride =
            kBatch * kSequence * kCandidates;
#else
        constexpr int64_t qk_b_stride = kSequence * kHeadDim;
        constexpr int64_t qk_c_stride = kSequence * kCandidates;
#endif
#else
        constexpr int qk_ldb = kHeads * kHeadDim;
        constexpr int qk_ldc = kHeads * kCandidates;
        constexpr int64_t qk_b_stride = kHeadDim;
        constexpr int64_t qk_c_stride = kCandidates;
#endif
        TORCH_CHECK(mcblasLtCreate(&handle) == MCBLAS_STATUS_SUCCESS,
                    "mcblasLtCreate failed");
        TORCH_CHECK(
            mcblasLtMatmulDescCreate(
                &operation, MCBLAS_COMPUTE_32F, MACA_R_32F) ==
                MCBLAS_STATUS_SUCCESS,
            "mcblasLtMatmulDescCreate failed");
        mcblasOperation_t op_a = MCBLAS_OP_T;
        mcblasOperation_t op_b = MCBLAS_OP_N;
        TORCH_CHECK(
            mcblasLtMatmulDescSetAttribute(
                operation, MCBLASLT_MATMUL_DESC_TRANSA,
                &op_a, sizeof(op_a)) == MCBLAS_STATUS_SUCCESS,
            "set Lt QK transa failed");
        TORCH_CHECK(
            mcblasLtMatmulDescSetAttribute(
                operation, MCBLASLT_MATMUL_DESC_TRANSB,
                &op_b, sizeof(op_b)) == MCBLAS_STATUS_SUCCESS,
            "set Lt QK transb failed");
#ifdef KS_LT_QK_RELU
        mcblasLtEpilogue_t epilogue = MCBLASLT_EPILOGUE_RELU;
        TORCH_CHECK(
            mcblasLtMatmulDescSetAttribute(
                operation, MCBLASLT_MATMUL_DESC_EPILOGUE,
                &epilogue, sizeof(epilogue)) == MCBLAS_STATUS_SUCCESS,
            "set Lt QK epilogue failed");
#endif
        TORCH_CHECK(
            mcblasLtMatrixLayoutCreate(
                &a, MACA_R_16BF, kHeadDim, kCandidates, kHeadDim) ==
                MCBLAS_STATUS_SUCCESS,
            "create Lt QK A layout failed");
        TORCH_CHECK(
            mcblasLtMatrixLayoutCreate(
                &b, MACA_R_16BF, kHeadDim, kSequence, qk_ldb) ==
                MCBLAS_STATUS_SUCCESS,
            "create Lt QK B layout failed");
        TORCH_CHECK(
            mcblasLtMatrixLayoutCreate(
                &c, MACA_R_16BF, kCandidates, kSequence, qk_ldc) ==
                MCBLAS_STATUS_SUCCESS,
            "create Lt QK C layout failed");
        int batch_count = kHeads;
        int64_t a_stride = 0;
        int64_t b_stride = qk_b_stride;
        int64_t c_stride = qk_c_stride;
        for (auto layout : {a, b, c}) {
            TORCH_CHECK(
                mcblasLtMatrixLayoutSetAttribute(
                    layout, MCBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                    &batch_count, sizeof(batch_count)) ==
                    MCBLAS_STATUS_SUCCESS,
                "set Lt QK batch count failed");
        }
        TORCH_CHECK(
            mcblasLtMatrixLayoutSetAttribute(
                a, MCBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &a_stride, sizeof(a_stride)) == MCBLAS_STATUS_SUCCESS,
            "set Lt QK A stride failed");
        TORCH_CHECK(
            mcblasLtMatrixLayoutSetAttribute(
                b, MCBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &b_stride, sizeof(b_stride)) == MCBLAS_STATUS_SUCCESS,
            "set Lt QK B stride failed");
        TORCH_CHECK(
            mcblasLtMatrixLayoutSetAttribute(
                c, MCBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &c_stride, sizeof(c_stride)) == MCBLAS_STATUS_SUCCESS,
            "set Lt QK C stride failed");
    }
};

LtQkConfig& lt_qk_config() {
    static LtQkConfig config;
    return config;
}
#endif

struct QkPointerCache {
    void** a = nullptr;
    void** b = nullptr;
    void** c = nullptr;
    const void* kv_base = nullptr;
    const void* q_base = nullptr;
    void* scores_base = nullptr;
};

QkPointerCache& qk_pointer_cache() {
    static QkPointerCache cache = [] {
        QkPointerCache result;
        constexpr size_t bytes = kBatch * kHeads * sizeof(void*);
        TORCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&result.a), bytes) == cudaSuccess,
                    "cudaMalloc qk A pointers failed");
        TORCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&result.b), bytes) == cudaSuccess,
                    "cudaMalloc qk B pointers failed");
        TORCH_CHECK(cudaMalloc(reinterpret_cast<void**>(&result.c), bytes) == cudaSuccess,
                    "cudaMalloc qk C pointers failed");
        return result;
    }();
    return cache;
}

void update_qk_pointer_cache(
    const at::BFloat16* kv,
    const at::BFloat16* q,
    at::BFloat16* scores,
    cudaStream_t stream) {
    auto& cache = qk_pointer_cache();
    if (cache.kv_base == kv && cache.q_base == q &&
        cache.scores_base == scores) {
        return;
    }
    const void* host_a[kBatch * kHeads];
    const void* host_b[kBatch * kHeads];
    void* host_c[kBatch * kHeads];
    for (int batch = 0; batch < kBatch; ++batch) {
        for (int head = 0; head < kHeads; ++head) {
            int index = batch * kHeads + head;
            host_a[index] = kv + batch * kCandidates * kHeadDim;
#ifdef KS_TRANSPOSE_QK_LAYOUT
#ifdef KS_DIRECT_HEAD_MAJOR_Q
            host_b[index] = q +
                (head * kBatch + batch) * kSequence * kHeadDim;
            host_c[index] = scores +
                (head * kBatch + batch) * kSequence * kCandidates;
#else
            host_b[index] = q +
                (batch * kHeads + head) * kSequence * kHeadDim;
            host_c[index] = scores +
                (batch * kHeads + head) * kSequence * kCandidates;
#endif
#else
            host_b[index] = q +
                batch * kSequence * kHeads * kHeadDim + head * kHeadDim;
            host_c[index] = scores +
                batch * kSequence * kHeads * kCandidates +
                head * kCandidates;
#endif
        }
    }
    constexpr size_t bytes = kBatch * kHeads * sizeof(void*);
    TORCH_CHECK(cudaMemcpyAsync(
                    cache.a, host_a, bytes,
                    cudaMemcpyHostToDevice, stream) == cudaSuccess,
                "copy qk A pointers failed");
    TORCH_CHECK(cudaMemcpyAsync(
                    cache.b, host_b, bytes,
                    cudaMemcpyHostToDevice, stream) == cudaSuccess,
                "copy qk B pointers failed");
    TORCH_CHECK(cudaMemcpyAsync(
                    cache.c, host_c, bytes, cudaMemcpyHostToDevice, stream) ==
                    cudaSuccess,
                "copy qk C pointers failed");
    cache.kv_base = kv;
    cache.q_base = q;
    cache.scores_base = scores;
}

__global__ void prepare_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ weights,
    const float* __restrict__ freqs) {
    constexpr int kPairs = kRopeDim / 2;
    constexpr int kRotaryValues = kBatch * kSequence * kHeads * kPairs;
    constexpr int kWeightValues = kBatch * kSequence * kHeads;
    int index = blockIdx.x * blockDim.x + threadIdx.x;
#ifndef KS_FUSE_WEIGHT_SCALE
    if (index < kWeightValues) {
        float value = __bfloat162float(weights[index]);
        weights[index] = __float2bfloat16_rn(value * kWeightScale);
    }
#endif
    if (index >= kRotaryValues) return;
    int pair = index & (kPairs - 1);
    int head_position = index >> 4;
    int head = head_position % kHeads;
    int bs = head_position / kHeads;
    int position = bs % kSequence;
    int q_base = ((bs * kHeads + head) * kHeadDim) +
                 (kHeadDim - kRopeDim) + pair * 2;
    float real = __bfloat162float(q[q_base]);
    float imag = __bfloat162float(q[q_base + 1]);
    float cosine = freqs[(position * kPairs + pair) * 2];
    float sine = freqs[(position * kPairs + pair) * 2 + 1];
    float real_out = fmaf(real, cosine, -__fmul_rn(imag, sine));
    float imag_out = fmaf(imag, cosine, __fmul_rn(real, sine));
    q[q_base] = __float2bfloat16_rn(real_out);
    q[q_base + 1] = __float2bfloat16_rn(imag_out);
}

__global__ void prepare_transposed_kernel(
    const __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ q_transposed,
    const float* __restrict__ freqs) {
    constexpr int kPairs = kHeadDim / 2;
    constexpr int kValues = kBatch * kSequence * kHeads * kPairs;
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kValues) return;
    int pair = index & (kPairs - 1);
    int head_position = index >> 5;
    int head = head_position % kHeads;
    int bs = head_position / kHeads;
    int position = bs % kSequence;
    int batch = bs / kSequence;
    int source = (bs * kHeads + head) * kHeadDim + pair * 2;
    int destination =
        ((batch * kHeads + head) * kSequence + position) * kHeadDim +
        pair * 2;
    __nv_bfloat162 pair_value =
        *reinterpret_cast<const __nv_bfloat162*>(q + source);
    if (pair >= (kHeadDim - kRopeDim) / 2) {
        int rope_pair = pair - (kHeadDim - kRopeDim) / 2;
        float real = __low2float(pair_value);
        float imag = __high2float(pair_value);
        float cosine = freqs[(position * (kRopeDim / 2) + rope_pair) * 2];
        float sine = freqs[
            (position * (kRopeDim / 2) + rope_pair) * 2 + 1];
        pair_value = __floats2bfloat162_rn(
            fmaf(real, cosine, -__fmul_rn(imag, sine)),
            fmaf(imag, cosine, __fmul_rn(real, sine)));
    }
    *reinterpret_cast<__nv_bfloat162*>(q_transposed + destination) = pair_value;
}

__global__ void prepare_direct_head_major_kernel(
    __nv_bfloat16* __restrict__ q,
    const float* __restrict__ freqs) {
    constexpr int kPairs = kRopeDim / 2;
    constexpr int kValues = kBatch * kSequence * kHeads * kPairs;
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kValues) return;
    int rope_pair = index & (kPairs - 1);
    int head_position = index >> 4;
    int head = head_position % kHeads;
    int bs = head_position / kHeads;
    int position = bs % kSequence;
    int batch = bs / kSequence;
    int pair = (kHeadDim - kRopeDim) / 2 + rope_pair;
    int q_index =
        ((head * kBatch + batch) * kSequence + position) * kHeadDim +
        pair * 2;
    __nv_bfloat162 pair_value =
        *reinterpret_cast<const __nv_bfloat162*>(q + q_index);
    float real = __low2float(pair_value);
    float imag = __high2float(pair_value);
    float cosine = freqs[(position * kPairs + rope_pair) * 2];
    float sine = freqs[(position * kPairs + rope_pair) * 2 + 1];
    pair_value = __floats2bfloat162_rn(
        fmaf(real, cosine, -__fmul_rn(imag, sine)),
        fmaf(imag, cosine, __fmul_rn(real, sine)));
    *reinterpret_cast<__nv_bfloat162*>(q + q_index) = pair_value;
}

__device__ __forceinline__ uint32_t score_key(
    __nv_bfloat16 score,
    int index) {
    uint32_t bits = __bfloat16_as_ushort(score);
    uint32_t ordered = bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u);
    return (ordered << 16) | (0xffffu - static_cast<uint32_t>(index));
}

__global__ void aggregate_scores_kernel(
    const __nv_bfloat16* __restrict__ scores,
    const __nv_bfloat16* __restrict__ weights,
    __nv_bfloat16* __restrict__ aggregated) {
    constexpr int kValues = kBatch * kSequence * kCandidates;
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= kValues) return;
    int candidate = index % kCandidates;
    int bs = index / kCandidates;
    int position = bs % kSequence;
    int visible = (position + 1) >> 2;
    if (candidate >= visible) return;
    int batch = bs / kSequence;
    float sum = 0.0f;
#pragma unroll
    for (int head = 0; head < kHeads; ++head) {
        // Must match the score layout the QK stage actually wrote. Under the
        // default flags that is head-outer/batch-inner; this kernel had been
        // left addressing batch-outer, which is why enabling it mismatched
        // almost every element rather than a handful.
        int offset;
#ifdef KS_TRANSPOSE_QK_LAYOUT
#ifdef KS_DIRECT_HEAD_MAJOR_Q
        offset = ((head * kBatch + batch) * kSequence + position) *
            kCandidates + candidate;
#else
        offset = ((batch * kHeads + head) * kSequence + position) *
            kCandidates + candidate;
#endif
#else
        offset = (bs * kHeads + head) * kCandidates + candidate;
#endif
        float score = __bfloat162float(scores[offset]);
        score = score > 0.0f ? score : 0.0f;
        float weight = __bfloat162float(weights[bs * kHeads + head]);
        __nv_bfloat16 product = __float2bfloat16_rn(score * weight);
        sum += __bfloat162float(product);
    }
    aggregated[index] = __float2bfloat16_rn(sum);
}

#ifdef KS_FUSED_WMMA_QK
__global__ void fused_wmma_qk_aggregate_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv,
    const __nv_bfloat16* __restrict__ weights,
    __nv_bfloat16* __restrict__ aggregated) {
    namespace wmma = mxmaca::wmma;
    int candidate_base = blockIdx.x * 16;
    int position_base = blockIdx.y * 16;
    int batch = blockIdx.z;
    int max_visible = (min(position_base + 16, kSequence) + 3) >> 2;
    if (candidate_base >= max_visible || candidate_base >= kCandidates) {
        return;
    }

    __shared__ float score_tile[16 * 16];
    __shared__ __nv_bfloat16 edge_a_tile[16 * 16];
    __shared__ __nv_bfloat16 edge_b_tile[16 * 16];
    float sums[4] = {};
    int lane = threadIdx.x;

#pragma unroll
    for (int head = 0; head < kHeads; ++head) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
        wmma::fill_fragment(accumulator, 0.0f);
#pragma unroll
        for (int k = 0; k < kHeadDim; k += 16) {
            wmma::fragment<
                wmma::matrix_a, 16, 16, 16, maca_bfloat16,
                wmma::row_major> a_fragment;
            wmma::fragment<
                wmma::matrix_b, 16, 16, 16, maca_bfloat16,
                wmma::col_major> b_fragment;

            const __nv_bfloat16* a_ptr;
            if (position_base + 16 <= kSequence) {
                a_ptr = q +
                    ((head * kBatch + batch) * kSequence + position_base) *
                    kHeadDim + k;
            } else {
                for (int index = lane; index < 16 * 16; index += 64) {
                    int row = index >> 4;
                    int column = index & 15;
                    int position = position_base + row;
                    edge_a_tile[row * 16 + column] = position < kSequence
                        ? q[((head * kBatch + batch) * kSequence + position) *
                                kHeadDim + k + column]
                        : __float2bfloat16_rn(0.0f);
                }
                __syncthreads();
                a_ptr = edge_a_tile;
            }

            const __nv_bfloat16* b_ptr;
            if (candidate_base + 16 <= kCandidates) {
                b_ptr = kv +
                    (batch * kCandidates + candidate_base) * kHeadDim + k;
            } else {
                for (int index = lane; index < 16 * 16; index += 64) {
                    int column = index >> 4;
                    int row = index & 15;
                    int candidate = candidate_base + column;
                    edge_b_tile[column * 16 + row] = candidate < kCandidates
                        ? kv[(batch * kCandidates + candidate) * kHeadDim +
                             k + row]
                        : __float2bfloat16_rn(0.0f);
                }
                __syncthreads();
                b_ptr = edge_b_tile;
            }
            wmma::load_matrix_sync(a_fragment, a_ptr,
                                   position_base + 16 <= kSequence
                                       ? kHeadDim
                                       : 16);
            wmma::load_matrix_sync(b_fragment, b_ptr,
                                   candidate_base + 16 <= kCandidates
                                       ? kHeadDim
                                       : 16);
            wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
            __syncthreads();
        }
        wmma::store_matrix_sync(
            score_tile, accumulator, 16, wmma::mem_row_major);
        __syncthreads();
#pragma unroll
        for (int item = 0; item < 4; ++item) {
            int index = lane + item * 64;
            int row = index >> 4;
            int column = index & 15;
            int position = position_base + row;
            int candidate = candidate_base + column;
            if (position < kSequence && candidate < kCandidates &&
                candidate < ((position + 1) >> 2)) {
                float score = __bfloat162float(
                    __float2bfloat16_rn(score_tile[index]));
                score = score > 0.0f ? score : 0.0f;
                float weight = __bfloat162float(
                    weights[(batch * kSequence + position) * kHeads + head]);
                sums[item] += __bfloat162float(
                    __float2bfloat16_rn(score * weight));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int item = 0; item < 4; ++item) {
        int index = lane + item * 64;
        int row = index >> 4;
        int column = index & 15;
        int position = position_base + row;
        int candidate = candidate_base + column;
        if (position < kSequence && candidate < kCandidates &&
            candidate < ((position + 1) >> 2)) {
            aggregated[(batch * kSequence + position) * kCandidates +
                       candidate] = __float2bfloat16_rn(sums[item]);
        }
    }
}
#endif

template <int ItemsPerThread, int Threads = kSortThreads>
__global__ void reduce_topk_fullsort_kernel(
    const __nv_bfloat16* __restrict__ scores,
    const __nv_bfloat16* __restrict__ weights,
    const __nv_bfloat16* __restrict__ aggregated,
    int64_t* __restrict__ output,
    int position_start,
    int position_count) {
    constexpr int kThreads = Threads;
    using BlockSort =
        cub::BlockRadixSort<
            uint32_t,
            kThreads,
            ItemsPerThread,
            cub::NullType,
            KS_RADIX_BITS,
            KS_MEMOIZE_OUTER_SCAN,
            KS_INNER_SCAN_ALGORITHM>;
    using PositiveBlockSort =
        cub::BlockRadixSort<
            uint32_t,
            kThreads,
            ItemsPerThread,
            cub::NullType,
            5,
            KS_MEMOIZE_OUTER_SCAN,
            KS_INNER_SCAN_ALGORITHM>;
    using BlockExchange =
        cub::BlockExchange<uint32_t, kThreads, ItemsPerThread>;
    using BlockReduce = cub::BlockReduce<int, kThreads>;
    // The sort turned out to cost ~nothing (deleting it moved the stage by
    // 0.001 ms), so the stage is bound by the score gather. What the sort still
    // costs is shared memory: its TempStorage is allocated whether or not it
    // runs, which caps resident blocks and therefore memory-level parallelism.
    // KS_TOPK_NO_SORT_SMEM drops the two sort members to test that.
    union TempStorage {
#ifndef KS_TOPK_NO_SORT_SMEM
        typename BlockSort::TempStorage sort;
        typename PositiveBlockSort::TempStorage positive_sort;
#endif
        typename BlockExchange::TempStorage exchange;
        typename BlockReduce::TempStorage reduce;
    };
    __shared__ TempStorage storage;
    __shared__ int nonnegative_count;
    uint32_t keys[ItemsPerThread];
#if defined(KS_VECTOR_GATHER)
    constexpr bool kVectorGather = (ItemsPerThread % 2 == 0);
#else
    constexpr bool kVectorGather = false;
#endif
    int batch = blockIdx.x / position_count;
    int position = position_start + blockIdx.x % position_count;
    int bs = batch * kSequence + position;
    int visible = (position + 1) >> 2;
    if (visible > kCandidates) visible = kCandidates;
#ifdef KS_SHARED_TOPK_WEIGHTS
    __shared__ __nv_bfloat16 shared_weights[kHeads];
    if (threadIdx.x < kHeads) {
        shared_weights[threadIdx.x] = weights[bs * kHeads + threadIdx.x];
    }
    __syncthreads();
#endif
#ifndef KS_PREAGGREGATE_SCORES
    if constexpr (ItemsPerThread >= KS_HEAD_OUTER_ACCUM_FROM_ITEMS) {
        float sums[ItemsPerThread] = {};
#pragma unroll
        for (int head = 0; head < kHeads; ++head) {
            float weight = __bfloat162float(weights[bs * kHeads + head]);
#pragma unroll
            for (int item = 0; item < ItemsPerThread; ++item) {
                int candidate = threadIdx.x + item * kThreads;
                if (candidate < visible) {
#ifdef KS_TRANSPOSE_QK_LAYOUT
#ifdef KS_DIRECT_HEAD_MAJOR_Q
                    int offset =
                        ((head * kBatch + batch) * kSequence + position) *
                        kCandidates + candidate;
#else
                    int offset =
                        ((batch * kHeads + head) * kSequence + position) *
                        kCandidates + candidate;
#endif
#else
                    int offset =
                        (bs * kHeads + head) * kCandidates + candidate;
#endif
                    float score = __bfloat162float(scores[offset]);
                    score = score > 0.0f ? score : 0.0f;
                    __nv_bfloat16 product =
                        __float2bfloat16_rn(score * weight);
                    sums[item] += __bfloat162float(product);
                }
            }
        }
#pragma unroll
        for (int item = 0; item < ItemsPerThread; ++item) {
            int candidate = threadIdx.x + item * kThreads;
            keys[item] = candidate < visible
                ? score_key(__float2bfloat16_rn(sums[item]), candidate)
                : 0;
        }
    } else
#endif
    {
    float cached_weights[kHeads];
    if constexpr (ItemsPerThread >= KS_REGISTER_TOPK_WEIGHTS_FROM_ITEMS) {
#pragma unroll
        for (int head = 0; head < kHeads; ++head) {
            cached_weights[head] = __bfloat162float(
#ifdef KS_SHARED_TOPK_WEIGHTS
                shared_weights[head]
#else
                weights[bs * kHeads + head]
#endif
            );
        }
    }
    // Vectorised gather. The scalar path issues one 2-byte load per thread per
    // head, so a wave moves 128 bytes per instruction. Here each thread takes
    // two adjacent candidates as a single 4-byte load, so a wave moves 256
    // bytes per instruction and the transaction count halves.
    //
    // Addresses stay 4-byte aligned: a score row is kCandidates * 2 = 1300
    // bytes (divisible by 4) and the first candidate of each pair is even.
    // The pair never crosses a row: the largest c0 is ItemsPerThread*kThreads-2,
    // which is below kCandidates for every stage in use.
    //
    // Numerics are untouched -- same values, same per-head accumulation order,
    // only the load width differs. The arrangement is neither cub's striped nor
    // its blocked one, so the exchange back to blocked order (which the sort
    // needs for tie-breaking by ascending candidate) uses ScatterToBlocked with
    // explicit ranks.
    if constexpr (kVectorGather) {
        constexpr int kSlots = ItemsPerThread / 2;
        int ranks[ItemsPerThread];
        #pragma unroll
        for (int slot = 0; slot < kSlots; ++slot) {
            const int c0 = 2 * (static_cast<int>(threadIdx.x) + slot * kThreads);
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            #pragma unroll
            for (int head = 0; head < kHeads; ++head) {
                int row;
#ifdef KS_TRANSPOSE_QK_LAYOUT
#ifdef KS_DIRECT_HEAD_MAJOR_Q
                row = ((head * kBatch + batch) * kSequence + position) * kCandidates;
#else
                row = ((batch * kHeads + head) * kSequence + position) * kCandidates;
#endif
#else
                row = (bs * kHeads + head) * kCandidates;
#endif
                const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                    scores + row + c0);
                float s0 = __uint_as_float((packed & 0xffffu) << 16);
                float s1 = __uint_as_float((packed >> 16) << 16);
                s0 = s0 > 0.0f ? s0 : 0.0f;
                s1 = s1 > 0.0f ? s1 : 0.0f;
                float weight;
                if constexpr (
                    ItemsPerThread >= KS_REGISTER_TOPK_WEIGHTS_FROM_ITEMS) {
                    weight = cached_weights[head];
                } else {
                    weight = __bfloat162float(weights[bs * kHeads + head]);
                }
                sum0 += __bfloat162float(__float2bfloat16_rn(s0 * weight));
                sum1 += __bfloat162float(__float2bfloat16_rn(s1 * weight));
            }
            keys[2 * slot] = c0 < visible
                ? score_key(__float2bfloat16_rn(sum0), c0) : 0u;
            keys[2 * slot + 1] = (c0 + 1) < visible
                ? score_key(__float2bfloat16_rn(sum1), c0 + 1) : 0u;
            ranks[2 * slot] = c0;
            ranks[2 * slot + 1] = c0 + 1;
        }
        BlockExchange(storage.exchange).ScatterToBlocked(keys, ranks);
        __syncthreads();
    } else {
    #pragma unroll
    for (int item = 0; item < ItemsPerThread; ++item) {
        int candidate;
        if constexpr (
            ItemsPerThread >= KS_STRIPED_SCORE_LOAD_FROM_ITEMS) {
            candidate = threadIdx.x + item * kThreads;
        } else {
            candidate = threadIdx.x * ItemsPerThread + item;
        }
        uint32_t key = 0;
        if (candidate < visible) {
#ifdef KS_PREAGGREGATE_SCORES
            key = score_key(aggregated[bs * kCandidates + candidate], candidate);
#else
            float sum = 0.0f;
#pragma unroll
            for (int head = 0; head < kHeads; ++head) {
                int offset;
#ifdef KS_TRANSPOSE_QK_LAYOUT
#ifdef KS_DIRECT_HEAD_MAJOR_Q
                offset = ((head * kBatch + batch) * kSequence + position) *
                    kCandidates + candidate;
#else
                int batch = bs / kSequence;
                int position = bs % kSequence;
                offset = ((batch * kHeads + head) * kSequence + position) *
                    kCandidates + candidate;
#endif
#else
                offset = (bs * kHeads + head) * kCandidates + candidate;
#endif
                float score = __bfloat162float(scores[offset]);
#ifndef KS_LT_QK_RELU
                score = score > 0.0f ? score : 0.0f;
#endif
                float weight;
                if constexpr (
                    ItemsPerThread >= KS_REGISTER_TOPK_WEIGHTS_FROM_ITEMS) {
                    weight = cached_weights[head];
                } else {
                    weight = __bfloat162float(
#ifdef KS_SHARED_TOPK_WEIGHTS
                        shared_weights[head]
#else
                        weights[bs * kHeads + head]
#endif
                    );
                }
                __nv_bfloat16 product =
                    __float2bfloat16_rn(score * weight);
                sum += __bfloat162float(product);
            }
            key = score_key(__float2bfloat16_rn(sum), candidate);
#endif
        }
        keys[item] = key;
    }
    }
    }
    if constexpr (!kVectorGather &&
                  ItemsPerThread >= KS_STRIPED_SCORE_LOAD_FROM_ITEMS) {
        BlockExchange(storage.exchange).StripedToBlocked(keys);
        __syncthreads();
    }
    if constexpr (ItemsPerThread >= KS_ADAPTIVE_SIGN_SORT_FROM_ITEMS) {
        int local_nonnegative = 0;
#pragma unroll
        for (int item = 0; item < ItemsPerThread; ++item) {
            local_nonnegative += (keys[item] & 0x80000000u) != 0;
        }
        int block_nonnegative =
            BlockReduce(storage.reduce).Sum(local_nonnegative);
        if (threadIdx.x == 0) nonnegative_count = block_nonnegative;
        __syncthreads();
        if (nonnegative_count >= kTopK) {
#pragma unroll
            for (int item = 0; item < ItemsPerThread; ++item) {
                if ((keys[item] & 0x80000000u) == 0) keys[item] = 0;
            }
#if !defined(KS_TOPK_NO_SORT) && !defined(KS_TOPK_NO_SORT_SMEM)
            PositiveBlockSort(storage.positive_sort)
                .SortDescending(keys, 16, 31);
#endif
        } else {
#if !defined(KS_TOPK_NO_SORT) && !defined(KS_TOPK_NO_SORT_SMEM)
            BlockSort(storage.sort).SortDescending(keys, 16, 32);
#endif
        }
    } else {
#if !defined(KS_TOPK_NO_SORT) && !defined(KS_TOPK_NO_SORT_SMEM)
        BlockSort(storage.sort).SortDescending(keys, 16, 32);
#endif
    }
    int valid_topk = visible < kTopK ? visible : kTopK;
    // Attribution probe: KS_TOPK_NO_SORT keeps the score gather and the
    // weighted head reduction but drops the selection sort, so the two halves
    // of this stage can be timed apart. Output is wrong by construction --
    // timing only, never a shipped configuration.
    if (threadIdx.x <
        (kTopK + ItemsPerThread - 1) / ItemsPerThread) {
        #pragma unroll
        for (int item = 0; item < ItemsPerThread; ++item) {
            int rank = threadIdx.x * ItemsPerThread + item;
            if (rank < kTopK) {
                output[bs * kTopK + rank] = rank < valid_topk
                    ? static_cast<int64_t>(
                        0xffffu - (keys[item] & 0xffffu))
                    : -1;
            }
        }
    }
}

__global__ void reduce_topk_kernel(
    const __nv_bfloat16* __restrict__ scores,
    const __nv_bfloat16* __restrict__ weights,
    int64_t* __restrict__ output) {
    constexpr int kThreads = 128;
    constexpr int kItems = 6;
    using BlockScan = cub::BlockScan<int, kThreads>;
    using TopSort = cub::BlockRadixSort<uint32_t, kThreads, 1>;
    __shared__ uint32_t histogram[256];
    __shared__ uint32_t selected_keys[kTopK];
    __shared__ typename BlockScan::TempStorage scan_storage;
    __shared__ typename TopSort::TempStorage sort_storage;
    __shared__ int threshold_score;
    __shared__ int strict_above;

    int bs = blockIdx.x;
    int position = bs % kSequence;
    int batch_index = bs / kSequence;
    int visible = (position + 1) >> 2;
    if (visible > kCandidates) visible = kCandidates;
    int valid_topk = visible < kTopK ? visible : kTopK;
    if (valid_topk == 0) {
        output[bs * kTopK + threadIdx.x] = -1;
        return;
    }

    uint32_t keys[kItems];
    #pragma unroll
    for (int item = 0; item < kItems; ++item) {
        int candidate = threadIdx.x * kItems + item;
        uint32_t key = 0;
        if (candidate < visible) {
            float sum = 0.0f;
            #pragma unroll
            for (int head = 0; head < kHeads; ++head) {
                // Same stale-layout fix as aggregate_scores_kernel: this
                // path predates KS_TRANSPOSE_QK_LAYOUT/KS_DIRECT_HEAD_MAJOR_Q
                // becoming the default and still addressed the old layout.
                int offset;
#ifdef KS_TRANSPOSE_QK_LAYOUT
#ifdef KS_DIRECT_HEAD_MAJOR_Q
                offset = ((head * kBatch + batch_index) * kSequence +
                          position) * kCandidates + candidate;
#else
                offset = ((batch_index * kHeads + head) * kSequence +
                          position) * kCandidates + candidate;
#endif
#else
                offset = (bs * kHeads + head) * kCandidates + candidate;
#endif
                float score = __bfloat162float(scores[offset]);
                score = score > 0.0f ? score : 0.0f;
                float weight = __bfloat162float(weights[bs * kHeads + head]);
                __nv_bfloat16 product =
                    __float2bfloat16_rn(score * weight);
                sum += __bfloat162float(product);
            }
            key = score_key(__float2bfloat16_rn(sum), candidate);
        }
        keys[item] = key;
    }

    histogram[threadIdx.x] = 0;
    histogram[threadIdx.x + kThreads] = 0;
    __syncthreads();
    #pragma unroll
    for (int item = 0; item < kItems; ++item) {
        int candidate = threadIdx.x * kItems + item;
        if (candidate < visible) {
            atomicAdd(&histogram[(keys[item] >> 24) & 0xffu], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int count = 0;
        for (int bin = 255; bin >= 0; --bin) {
            if (count + static_cast<int>(histogram[bin]) >= valid_topk) {
                threshold_score = bin << 8;
                strict_above = count;
                break;
            }
            count += histogram[bin];
        }
    }
    __syncthreads();

    histogram[threadIdx.x] = 0;
    histogram[threadIdx.x + kThreads] = 0;
    __syncthreads();
    int threshold_high = threshold_score >> 8;
    #pragma unroll
    for (int item = 0; item < kItems; ++item) {
        int candidate = threadIdx.x * kItems + item;
        int ordered = keys[item] >> 16;
        if (candidate < visible && (ordered >> 8) == threshold_high) {
            atomicAdd(&histogram[ordered & 0xff], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int count = strict_above;
        for (int bin = 255; bin >= 0; --bin) {
            if (count + static_cast<int>(histogram[bin]) >= valid_topk) {
                threshold_score |= bin;
                strict_above = count;
                break;
            }
            count += histogram[bin];
        }
    }
    __syncthreads();

    int equal_count = 0;
    #pragma unroll
    for (int item = 0; item < kItems; ++item) {
        int candidate = threadIdx.x * kItems + item;
        equal_count += candidate < visible &&
            static_cast<int>(keys[item] >> 16) == threshold_score;
    }
    int equal_prefix;
    BlockScan(scan_storage).ExclusiveSum(equal_count, equal_prefix);
    __syncthreads();

    int equal_seen = 0;
    int selected_count = 0;
    bool selected[kItems];
    int ties_needed = valid_topk - strict_above;
    #pragma unroll
    for (int item = 0; item < kItems; ++item) {
        int candidate = threadIdx.x * kItems + item;
        int ordered = keys[item] >> 16;
        bool take = candidate < visible && ordered > threshold_score;
        if (candidate < visible && ordered == threshold_score) {
            take = equal_prefix + equal_seen < ties_needed;
            ++equal_seen;
        }
        selected[item] = take;
        selected_count += take;
    }
    int selected_prefix;
    BlockScan(scan_storage).ExclusiveSum(selected_count, selected_prefix);
    __syncthreads();
    int local_rank = 0;
    #pragma unroll
    for (int item = 0; item < kItems; ++item) {
        if (selected[item]) {
            selected_keys[selected_prefix + local_rank] = keys[item];
            ++local_rank;
        }
    }
    __syncthreads();

    uint32_t rank_key[1] = {
        threadIdx.x < valid_topk ? selected_keys[threadIdx.x] : 0u};
    TopSort(sort_storage).SortDescending(rank_key, 16, 32);
    output[bs * kTopK + threadIdx.x] = threadIdx.x < valid_topk
        ? static_cast<int64_t>(0xffffu - (rank_key[0] & 0xffffu))
        : -1;
}

template <int ItemsPerThread>
__global__ void reduce_topk_radix_select_kernel(
    const __nv_bfloat16* __restrict__ scores,
    const __nv_bfloat16* __restrict__ weights,
    int64_t* __restrict__ output,
    int position_start,
    int position_count) {
    constexpr int kThreads = 128;
    using BlockScan = cub::BlockScan<int, kThreads>;
    using TopSort = cub::BlockRadixSort<uint32_t, kThreads, 1>;
    using BlockExchange =
        cub::BlockExchange<uint32_t, kThreads, ItemsPerThread>;
    union TempStorage {
        typename BlockScan::TempStorage scan;
        typename TopSort::TempStorage sort;
        typename BlockExchange::TempStorage exchange;
    };
    __shared__ uint32_t histogram[16];
    __shared__ uint32_t selected_keys[kTopK];
    __shared__ TempStorage storage;
    __shared__ int threshold_score;
    __shared__ int strict_above;

    int batch = blockIdx.x / position_count;
    int position = position_start + blockIdx.x % position_count;
    int bs = batch * kSequence + position;
    int visible = (position + 1) >> 2;
    if (visible > kCandidates) visible = kCandidates;
    int valid_topk = visible < kTopK ? visible : kTopK;

    uint32_t keys[ItemsPerThread];
#pragma unroll
    for (int item = 0; item < ItemsPerThread; ++item) {
        int candidate = threadIdx.x + item * kThreads;
        uint32_t key = 0;
        if (candidate < visible) {
            float sum = 0.0f;
#pragma unroll
            for (int head = 0; head < kHeads; ++head) {
                int offset;
#ifdef KS_TRANSPOSE_QK_LAYOUT
#ifdef KS_DIRECT_HEAD_MAJOR_Q
                offset = ((head * kBatch + batch) * kSequence + position) *
                    kCandidates + candidate;
#else
                offset = ((batch * kHeads + head) * kSequence + position) *
                    kCandidates + candidate;
#endif
#else
                offset = (bs * kHeads + head) * kCandidates + candidate;
#endif
                float score = __bfloat162float(scores[offset]);
                score = score > 0.0f ? score : 0.0f;
                float weight = __bfloat162float(weights[bs * kHeads + head]);
                __nv_bfloat16 product =
                    __float2bfloat16_rn(score * weight);
                sum += __bfloat162float(product);
            }
            key = score_key(__float2bfloat16_rn(sum), candidate);
        }
        keys[item] = key;
    }

    if (threadIdx.x == 0) {
        threshold_score = 0;
        strict_above = 0;
    }
    __syncthreads();

    // Descend the 16-bit BF16 ordering key one nibble at a time. Only keys
    // sharing the chosen prefix participate in the next pass, so contention
    // falls quickly after the first histogram.
#pragma unroll
    for (int shift = 12; shift >= 0; shift -= 4) {
        if (threadIdx.x < 16) histogram[threadIdx.x] = 0;
        __syncthreads();
        int prefix = threshold_score;
#pragma unroll
        for (int item = 0; item < ItemsPerThread; ++item) {
            int candidate = threadIdx.x + item * kThreads;
            int ordered = keys[item] >> 16;
            bool prefix_match = shift == 12 ||
                (ordered >> (shift + 4)) == prefix;
            if (candidate < visible && prefix_match) {
                atomicAdd(&histogram[(ordered >> shift) & 0xf], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int count = strict_above;
            int digit = 15;
            for (; digit >= 0; --digit) {
                int bin_count = static_cast<int>(histogram[digit]);
                if (count + bin_count >= valid_topk) break;
                count += bin_count;
            }
            strict_above = count;
            threshold_score = (prefix << 4) | digit;
        }
        __syncthreads();
    }

    BlockExchange(storage.exchange).StripedToBlocked(keys);
    __syncthreads();

    int equal_count = 0;
#pragma unroll
    for (int item = 0; item < ItemsPerThread; ++item) {
        int candidate = threadIdx.x * ItemsPerThread + item;
        equal_count += candidate < visible &&
            static_cast<int>(keys[item] >> 16) == threshold_score;
    }
    int equal_prefix;
    BlockScan(storage.scan).ExclusiveSum(equal_count, equal_prefix);
    __syncthreads();

    int equal_seen = 0;
    int selected_count = 0;
    bool selected[ItemsPerThread];
    int ties_needed = valid_topk - strict_above;
#pragma unroll
    for (int item = 0; item < ItemsPerThread; ++item) {
        int candidate = threadIdx.x * ItemsPerThread + item;
        int ordered = keys[item] >> 16;
        bool take = candidate < visible && ordered > threshold_score;
        if (candidate < visible && ordered == threshold_score) {
            take = equal_prefix + equal_seen < ties_needed;
            ++equal_seen;
        }
        selected[item] = take;
        selected_count += take;
    }
    int selected_prefix;
    BlockScan(storage.scan).ExclusiveSum(selected_count, selected_prefix);
    __syncthreads();
    int local_rank = 0;
#pragma unroll
    for (int item = 0; item < ItemsPerThread; ++item) {
        if (selected[item]) {
            selected_keys[selected_prefix + local_rank] = keys[item];
            ++local_rank;
        }
    }
    __syncthreads();

    uint32_t rank_key[1] = {
        threadIdx.x < valid_topk ? selected_keys[threadIdx.x] : 0u};
    TopSort(storage.sort).SortDescending(rank_key, 16, 32);
    output[bs * kTopK + threadIdx.x] = threadIdx.x < valid_topk
        ? static_cast<int64_t>(0xffffu - (rank_key[0] & 0xffffu))
        : -1;
}

template <int ItemsPerThread>
void launch_topk_stage(
    const __nv_bfloat16* scores,
    const __nv_bfloat16* weights,
    const __nv_bfloat16* aggregated,
    int64_t* output,
    int position_start,
    int position_count,
    cudaStream_t stream) {
    if constexpr (ItemsPerThread >= KS_RADIX_SELECT_FROM_ITEMS) {
        reduce_topk_radix_select_kernel<ItemsPerThread>
            <<<kBatch * position_count, 128, 0, stream>>>(
                scores, weights, output, position_start, position_count);
    } else {
        reduce_topk_fullsort_kernel<ItemsPerThread>
            <<<kBatch * position_count, 128, 0, stream>>>(
                scores, weights, aggregated, output,
                position_start, position_count);
    }
}

void check_blas(mcblasStatus_t status, const char* operation) {
    TORCH_CHECK(status == MCBLAS_STATUS_SUCCESS, operation, " failed");
}

at::Tensor indexer_forward_out(
    const at::Tensor& x,
    const at::Tensor& qr,
    const at::Tensor& q_weight,
    const at::Tensor& weights_weight,
    const at::Tensor& freqs,
    const at::Tensor& kv_cache,
    const at::Tensor& q,
    const at::Tensor& q_transposed,
    const at::Tensor& weights,
    const at::Tensor& scores,
    const at::Tensor& aggregated_scores,
    const at::Tensor& output,
    int64_t start_pos,
    int64_t offset) {
    // This operator implements the prefill instance: the rotary table is
    // indexed from absolute position 0, the causal mask is applied
    // unconditionally, and the returned candidate indices carry no offset.
    // Rejecting the decode arguments here keeps the check inside the operator
    // instead of branching in the Python forward.
    TORCH_CHECK(start_pos == 0 && offset == 0,
                "this kernel implements start_pos == 0 and offset == 0, got "
                "start_pos=", start_pos, ", offset=", offset);
    // Deletion probe. KS_STAGE_LIMIT stops the pipeline after stage N so the
    // cumulative cost of each stage can be measured:
    //   1 q projection | 2 + weight projection | 3 + rotary/prepare
    //   4 + QK GEMMs   | 5 + top-k (the full pipeline, and the default)
    // Only kernel launches are skipped; nothing removes synchronisation.
#ifndef KS_STAGE_LIMIT
#define KS_STAGE_LIMIT 5
#endif
    mcblasHandle_t handle = blas_handle();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    check_blas(mcblasSetStream(handle, stream), "mcblasSetStream");
    const float alpha = 1.0f;
#ifdef KS_FUSE_WEIGHT_SCALE
    const float weights_alpha = kWeightScale;
#else
    const float weights_alpha = 1.0f;
#endif
    const float beta = 0.0f;
    const auto* x_ptr = x.data_ptr<at::BFloat16>();
    const auto* qr_ptr = qr.data_ptr<at::BFloat16>();
    const auto* q_weight_ptr = q_weight.data_ptr<at::BFloat16>();
    const auto* weights_weight_ptr =
        weights_weight.data_ptr<at::BFloat16>();
    auto* q_ptr = q.data_ptr<at::BFloat16>();
    auto* q_transposed_ptr = q_transposed.data_ptr<at::BFloat16>();
    auto* weights_ptr = weights.data_ptr<at::BFloat16>();
    auto* scores_ptr = scores.data_ptr<at::BFloat16>();
    auto* aggregated_ptr = aggregated_scores.data_ptr<at::BFloat16>();
#ifdef KS_TRANSPOSE_QK_LAYOUT
    const auto* qk_input_ptr = q_transposed_ptr;
#else
    const auto* qk_input_ptr = q_ptr;
#endif
#ifdef KS_DIRECT_HEAD_MAJOR_Q
    check_blas(
        mcblasGemmStridedBatchedEx(
            handle, MCBLAS_OP_T, MCBLAS_OP_N,
            kHeadDim, kBatch * kSequence, kQrDim,
            &alpha, q_weight_ptr, MACA_R_16BF, kQrDim,
            kHeadDim * kQrDim,
            qr_ptr, MACA_R_16BF, kQrDim, 0,
            &beta, q_transposed_ptr, MACA_R_16BF, kHeadDim,
            kBatch * kSequence * kHeadDim,
            kHeads, MCBLAS_COMPUTE_32F,
            static_cast<mcblasGemmAlgo_t>(g_q_projection_algo)),
        "direct head-major q projection");
#else
    check_blas(
        mcblasGemmEx(
            handle, MCBLAS_OP_T, MCBLAS_OP_N,
            kHeads * kHeadDim, kBatch * kSequence, kQrDim,
            &alpha, q_weight_ptr, MACA_R_16BF, kQrDim,
            qr_ptr, MACA_R_16BF, kQrDim,
            &beta, q_ptr, MACA_R_16BF, kHeads * kHeadDim,
            MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT_TENSOR_OP),
        "q projection");
#endif
#if KS_STAGE_LIMIT >= 2
    check_blas(
        mcblasGemmEx(
            handle, MCBLAS_OP_T, MCBLAS_OP_N,
            kHeads, kBatch * kSequence, kModelDim,
            &weights_alpha, weights_weight_ptr, MACA_R_16BF, kModelDim,
            x_ptr, MACA_R_16BF, kModelDim,
            &beta, weights_ptr, MACA_R_16BF, kHeads,
            MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT_TENSOR_OP),
        "weight projection");
#endif
#if KS_STAGE_LIMIT >= 3
    constexpr int block = KS_PREPARE_BLOCK;
#ifdef KS_TRANSPOSE_QK_LAYOUT
#ifdef KS_DIRECT_HEAD_MAJOR_Q
    constexpr int kPrepareValues =
        kBatch * kSequence * kHeads * (kRopeDim / 2);
    prepare_direct_head_major_kernel
        <<<(kPrepareValues + block - 1) / block, block, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(q_transposed_ptr),
            reinterpret_cast<const float*>(
                freqs.data_ptr<c10::complex<float>>()));
#else
    constexpr int kPrepareValues =
        kBatch * kSequence * kHeads * (kHeadDim / 2);
    prepare_transposed_kernel
        <<<(kPrepareValues + block - 1) / block, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_ptr),
            reinterpret_cast<__nv_bfloat16*>(q_transposed_ptr),
            reinterpret_cast<const float*>(
                freqs.data_ptr<c10::complex<float>>()));
#endif
#else
    constexpr int kPrepareValues =
        kBatch * kSequence * kHeads * (kRopeDim / 2);
    prepare_kernel<<<(kPrepareValues + block - 1) / block, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(q_ptr),
        reinterpret_cast<__nv_bfloat16*>(weights_ptr),
        reinterpret_cast<const float*>(
            freqs.data_ptr<c10::complex<float>>()));
#endif
#endif
#if KS_STAGE_LIMIT >= 4
#ifdef KS_FUSED_WMMA_QK
    dim3 fused_grid(
        (kCandidates + 15) / 16,
        (kSequence + 15) / 16,
        kBatch);
    fused_wmma_qk_aggregate_kernel<<<fused_grid, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_transposed_ptr),
        reinterpret_cast<const __nv_bfloat16*>(
            kv_cache.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
        reinterpret_cast<__nv_bfloat16*>(aggregated_ptr));
#elif defined(KS_USE_LT_QK)
    auto& lt = lt_qk_config();
    for (int batch = 0; batch < kBatch; ++batch) {
        const auto* kv_batch = kv_cache.data_ptr<at::BFloat16>() +
            batch * kCandidates * kHeadDim;
#ifdef KS_TRANSPOSE_QK_LAYOUT
#ifdef KS_DIRECT_HEAD_MAJOR_Q
        const auto* q_batch = q_transposed_ptr +
            batch * kSequence * kHeadDim;
        auto* scores_batch = scores_ptr +
            batch * kSequence * kCandidates;
        constexpr int q_ld = kHeadDim;
        constexpr int q_batch_stride =
            kBatch * kSequence * kHeadDim;
        constexpr int score_ld = kCandidates;
        constexpr int score_batch_stride =
            kBatch * kSequence * kCandidates;
#else
        const auto* q_batch = q_transposed_ptr +
            batch * kHeads * kSequence * kHeadDim;
        auto* scores_batch = scores_ptr +
            batch * kHeads * kSequence * kCandidates;
        constexpr int q_ld = kHeadDim;
        constexpr int q_batch_stride = kSequence * kHeadDim;
        constexpr int score_ld = kCandidates;
        constexpr int score_batch_stride = kSequence * kCandidates;
#endif
#else
        const auto* q_batch = q_ptr +
            batch * kSequence * kHeads * kHeadDim;
        auto* scores_batch = scores_ptr +
            batch * kSequence * kHeads * kCandidates;
        constexpr int q_ld = kHeads * kHeadDim;
        constexpr int q_batch_stride = kHeadDim;
        constexpr int score_ld = kHeads * kCandidates;
        constexpr int score_batch_stride = kCandidates;
#endif
        check_blas(
            mcblasLtMatmul(
                lt.handle, lt.operation, &alpha,
                kv_batch, lt.a, q_batch, lt.b, &beta,
                scores_batch, lt.c, scores_batch, lt.c,
                nullptr, nullptr, 0, stream),
            "Lt causal qk batched projection");
    }
#elif defined(KS_USE_GROUPED_QK)
    update_qk_pointer_cache(
        kv_cache.data_ptr<at::BFloat16>(), qk_input_ptr, scores_ptr, stream);
    auto& qk_cache = qk_pointer_cache();
    constexpr mcblasOperation_t transa[kBatch] = {
        MCBLAS_OP_T, MCBLAS_OP_T, MCBLAS_OP_T, MCBLAS_OP_T,
        MCBLAS_OP_T, MCBLAS_OP_T, MCBLAS_OP_T, MCBLAS_OP_T};
    constexpr mcblasOperation_t transb[kBatch] = {
        MCBLAS_OP_N, MCBLAS_OP_N, MCBLAS_OP_N, MCBLAS_OP_N,
        MCBLAS_OP_N, MCBLAS_OP_N, MCBLAS_OP_N, MCBLAS_OP_N};
    constexpr int m[kBatch] = {
        kCandidates, kCandidates, kCandidates, kCandidates,
        kCandidates, kCandidates, kCandidates, kCandidates};
    constexpr int n[kBatch] = {
        kSequence, kSequence, kSequence, kSequence,
        kSequence, kSequence, kSequence, kSequence};
    constexpr int k[kBatch] = {
        kHeadDim, kHeadDim, kHeadDim, kHeadDim,
        kHeadDim, kHeadDim, kHeadDim, kHeadDim};
    constexpr int lda[kBatch] = {
        kHeadDim, kHeadDim, kHeadDim, kHeadDim,
        kHeadDim, kHeadDim, kHeadDim, kHeadDim};
#ifdef KS_TRANSPOSE_QK_LAYOUT
    constexpr int qk_group_ldb = kHeadDim;
    constexpr int qk_group_ldc = kCandidates;
#else
    constexpr int qk_group_ldb = kHeads * kHeadDim;
    constexpr int qk_group_ldc = kHeads * kCandidates;
#endif
    constexpr int ldb[kBatch] = {
        qk_group_ldb, qk_group_ldb, qk_group_ldb, qk_group_ldb,
        qk_group_ldb, qk_group_ldb, qk_group_ldb, qk_group_ldb};
    constexpr int ldc[kBatch] = {
        qk_group_ldc, qk_group_ldc, qk_group_ldc, qk_group_ldc,
        qk_group_ldc, qk_group_ldc, qk_group_ldc, qk_group_ldc};
    constexpr int group_size[kBatch] = {
        kHeads, kHeads, kHeads, kHeads,
        kHeads, kHeads, kHeads, kHeads};
    const float group_alpha[kBatch] = {
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const float group_beta[kBatch] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    check_blas(
        mcblasGemmGroupedBatchedEx(
            handle, transa, transb, m, n, k,
            group_alpha,
            reinterpret_cast<const void* const*>(qk_cache.a), MACA_R_16BF,
            lda,
            reinterpret_cast<const void* const*>(qk_cache.b), MACA_R_16BF,
            ldb, group_beta, qk_cache.c, MACA_R_16BF, ldc,
            kBatch, group_size, MCBLAS_COMPUTE_32F),
        "qk grouped-batched projection");
#elif defined(KS_USE_BATCHED_QK)
    update_qk_pointer_cache(
        kv_cache.data_ptr<at::BFloat16>(), qk_input_ptr, scores_ptr, stream);
    auto& qk_cache = qk_pointer_cache();
#ifdef KS_TRANSPOSE_QK_LAYOUT
    constexpr int qk_ldb = kHeadDim;
    constexpr int qk_ldc = kCandidates;
#else
    constexpr int qk_ldb = kHeads * kHeadDim;
    constexpr int qk_ldc = kHeads * kCandidates;
#endif
    check_blas(
        mcblasGemmBatchedEx(
            handle, MCBLAS_OP_T, MCBLAS_OP_N,
            kCandidates, kSequence, kHeadDim,
            &alpha, reinterpret_cast<const void* const*>(qk_cache.a),
            MACA_R_16BF, kHeadDim,
            reinterpret_cast<const void* const*>(qk_cache.b),
            MACA_R_16BF, qk_ldb,
            &beta, qk_cache.c, MACA_R_16BF,
            qk_ldc, kBatch * kHeads,
            MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT_TENSOR_OP),
        "qk pointer-batched projection");
#else
#if KS_QK_STREAMS > 1
    QkStreamPool& qk_pool = qk_stream_pool();
    // The side streams must not start before the rotary/prepare kernel that
    // produced q_transposed has finished on the main stream.
    cudaEventRecord(qk_pool.ready, stream);
    for (int i = 0; i < KS_QK_STREAMS; ++i) {
        cudaStreamWaitEvent(qk_pool.streams[i], qk_pool.ready, 0);
    }
#endif
    for (int batch = 0; batch < kBatch; ++batch) {
        const auto* kv_batch = kv_cache.data_ptr<at::BFloat16>() +
            batch * kCandidates * kHeadDim;
#if KS_QK_STREAMS > 1
        mcblasHandle_t qk_handle = qk_pool.handles[batch % KS_QK_STREAMS];
#else
        mcblasHandle_t qk_handle = handle;
#endif
#ifdef KS_TRANSPOSE_QK_LAYOUT
#ifdef KS_DIRECT_HEAD_MAJOR_Q
        const auto* q_batch = q_transposed_ptr +
            batch * kSequence * kHeadDim;
        auto* scores_batch = scores_ptr +
            batch * kSequence * kCandidates;
        constexpr int q_ld = kHeadDim;
        constexpr int q_batch_stride =
            kBatch * kSequence * kHeadDim;
        constexpr int score_ld = kCandidates;
        constexpr int score_batch_stride =
            kBatch * kSequence * kCandidates;
#else
        const auto* q_batch = q_transposed_ptr +
            batch * kHeads * kSequence * kHeadDim;
        auto* scores_batch = scores_ptr +
            batch * kHeads * kSequence * kCandidates;
        constexpr int q_ld = kHeadDim;
        constexpr int q_batch_stride = kSequence * kHeadDim;
        constexpr int score_ld = kCandidates;
        constexpr int score_batch_stride = kSequence * kCandidates;
#endif
#else
        const auto* q_batch = q_ptr +
            batch * kSequence * kHeads * kHeadDim;
        auto* scores_batch = scores_ptr +
            batch * kSequence * kHeads * kCandidates;
        constexpr int q_ld = kHeads * kHeadDim;
        constexpr int q_batch_stride = kHeadDim;
        constexpr int score_ld = kHeads * kCandidates;
        constexpr int score_batch_stride = kCandidates;
#endif
        constexpr int kPositionsPerChunk = kSequence / kQkChunks;
        for (int chunk = 0; chunk < kQkChunks; ++chunk) {
            int position_start = chunk * kPositionsPerChunk;
            int candidate_count =
                (position_start + kPositionsPerChunk) / 4;
            check_blas(
                mcblasGemmStridedBatchedEx(
                    qk_handle, MCBLAS_OP_T, MCBLAS_OP_N,
                    candidate_count, kPositionsPerChunk, kHeadDim,
                    &alpha, kv_batch, MACA_R_16BF, kHeadDim, 0,
                    q_batch + position_start * q_ld,
                    MACA_R_16BF, q_ld, q_batch_stride,
                    &beta,
                    scores_batch + position_start * score_ld,
                    MACA_R_16BF, score_ld, score_batch_stride,
                    kHeads, MCBLAS_COMPUTE_32F,
                    static_cast<mcblasGemmAlgo_t>(g_qk_algo)),
                "causal qk batched projection");
        }
    }
#if KS_QK_STREAMS > 1
    // The main stream must observe every side stream's scores before top-k.
    for (int i = 0; i < KS_QK_STREAMS; ++i) {
        cudaEventRecord(qk_pool.done[i], qk_pool.streams[i]);
        cudaStreamWaitEvent(stream, qk_pool.done[i], 0);
    }
#endif
#endif
#endif
#if KS_STAGE_LIMIT >= 5
#if defined(KS_PREAGGREGATE_SCORES) && !defined(KS_FUSED_WMMA_QK)
    constexpr int kAggregateValues = kBatch * kSequence * kCandidates;
    aggregate_scores_kernel
        <<<(kAggregateValues + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(scores_ptr),
            reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
            reinterpret_cast<__nv_bfloat16*>(aggregated_ptr));
#endif
#ifdef KS_USE_HIST_TOPK
    reduce_topk_kernel<<<kBatch * kSequence, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_ptr),
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
        output.data_ptr<int64_t>());
#elif defined(KS_USE_TWO_STAGE_TOPK)
    reduce_topk_fullsort_kernel<5><<<kBatch * 2560, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_ptr),
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
        output.data_ptr<int64_t>(), 0, 2560);
    reduce_topk_fullsort_kernel<6><<<kBatch * 40, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_ptr),
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
        output.data_ptr<int64_t>(), 2560, 40);
#else
#if KS_SORT_THREADS == 64
    reduce_topk_fullsort_kernel<2><<<kBatch * 512, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_ptr),
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
        nullptr,
        output.data_ptr<int64_t>(), 0, 512);
    reduce_topk_fullsort_kernel<4><<<kBatch * 512, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_ptr),
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
        nullptr,
        output.data_ptr<int64_t>(), 512, 512);
    reduce_topk_fullsort_kernel<6><<<kBatch * 512, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_ptr),
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
        nullptr,
        output.data_ptr<int64_t>(), 1024, 512);
    reduce_topk_fullsort_kernel<8><<<kBatch * 512, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_ptr),
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
        nullptr,
        output.data_ptr<int64_t>(), 1536, 512);
    reduce_topk_fullsort_kernel<10><<<kBatch * 512, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_ptr),
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
        nullptr,
        output.data_ptr<int64_t>(), 2048, 512);
    reduce_topk_fullsort_kernel<11><<<kBatch * 40, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_ptr),
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
        nullptr,
        output.data_ptr<int64_t>(), 2560, 40);
#elif KS_SORT_THREADS == 256
    reduce_topk_fullsort_kernel<1><<<kBatch * 1024, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_ptr),
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
        nullptr,
        output.data_ptr<int64_t>(), 0, 1024);
    reduce_topk_fullsort_kernel<2><<<kBatch * 1024, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_ptr),
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
        nullptr,
        output.data_ptr<int64_t>(), 1024, 1024);
    reduce_topk_fullsort_kernel<3><<<kBatch * 552, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scores_ptr),
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr),
        nullptr,
        output.data_ptr<int64_t>(), 2048, 552);
#else
    const auto* score_bf16 =
        reinterpret_cast<const __nv_bfloat16*>(scores_ptr);
    const auto* weight_bf16 =
        reinterpret_cast<const __nv_bfloat16*>(weights_ptr);
    const auto* aggregated_bf16 =
        reinterpret_cast<const __nv_bfloat16*>(aggregated_ptr);
    auto* output_ptr = output.data_ptr<int64_t>();
    launch_topk_stage<1>(
        score_bf16, weight_bf16, aggregated_bf16,
        output_ptr, 0, 512, stream);
    launch_topk_stage<2>(
        score_bf16, weight_bf16, aggregated_bf16,
        output_ptr, 512, 512, stream);
    launch_topk_stage<3>(
        score_bf16, weight_bf16, aggregated_bf16,
        output_ptr, 1024, 512, stream);
    launch_topk_stage<4>(
        score_bf16, weight_bf16, aggregated_bf16,
        output_ptr, 1536, 512, stream);
#ifdef KS_USE_256_LATE_TOPK
    reduce_topk_fullsort_kernel<3, 256>
        <<<kBatch * 552, 256, 0, stream>>>(
            score_bf16, weight_bf16, aggregated_bf16,
            output_ptr, 2048, 552);
#else
    launch_topk_stage<5>(
        score_bf16, weight_bf16, aggregated_bf16,
        output_ptr, 2048, 512, stream);
    launch_topk_stage<6>(
        score_bf16, weight_bf16, aggregated_bf16,
        output_ptr, 2560, 40, stream);
#endif
#endif
#endif
#endif
    return output;
}

}  // namespace

TORCH_LIBRARY(ks_indexer, module) {
    module.def("forward_out", &indexer_forward_out);
    module.def("set_qk_algo", &set_qk_algo);
    module.def("set_q_projection_algo", &set_q_projection_algo);
}
