#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int kNumTokens = 4096;
constexpr int kLayers = 2;
constexpr int kTables = 16;
#ifndef ENGRAM_BLOCK_SIZE
#define ENGRAM_BLOCK_SIZE 128
#endif
constexpr int kBlockSize = ENGRAM_BLOCK_SIZE;

__device__ __forceinline__ int32_t exact_mod(
    int64_t hash, int32_t divisor) {
    int64_t quotient = static_cast<int64_t>(
        static_cast<double>(hash) / static_cast<double>(divisor));
    int64_t remainder = hash - quotient * static_cast<int64_t>(divisor);
    if (remainder < 0) remainder += divisor;
    if (remainder >= divisor) remainder -= divisor;
    return static_cast<int32_t>(remainder);
}

__global__ void engram_hash_kernel(
    const int32_t* __restrict__ token_ids,
    const int64_t* __restrict__ multipliers,
    const int32_t* __restrict__ vocab_sizes,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ output) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int kOutputElements = kLayers * kNumTokens * kTables;
    if (index >= kOutputElements) return;

    int table = index & 15;
    int token = (index >> 4) & 4095;
    int layer = index >> 16;

    int token_base = token * 3;
    int multiplier_base = layer * 3;
    int64_t hash =
        static_cast<int64_t>(token_ids[token_base]) * multipliers[multiplier_base];
    hash ^= static_cast<int64_t>(token_ids[token_base + 1]) *
            multipliers[multiplier_base + 1];
    if (table >= 8) {
        hash ^= static_cast<int64_t>(token_ids[token_base + 2]) *
                multipliers[multiplier_base + 2];
    }

    int metadata_index = layer * kTables + table;
    output[index] = exact_mod(hash, vocab_sizes[metadata_index]) +
                    offsets[metadata_index];
}

__global__ void engram_hash_group16_kernel(
    const int32_t* __restrict__ token_ids,
    const int64_t* __restrict__ multipliers,
    const int32_t* __restrict__ vocab_sizes,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ output) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int kOutputElements = kLayers * kNumTokens * kTables;
    if (index >= kOutputElements) return;

    int table = index & 15;
    int token_layer = index >> 4;
    int token = token_layer & 4095;
    int layer = token_layer >> 12;
    int64_t hash_first = 0;
    int64_t hash_second = 0;
    if (table == 0) {
        int token_base = token * 3;
        int multiplier_base = layer * 3;
        hash_first =
            static_cast<int64_t>(token_ids[token_base]) *
            multipliers[multiplier_base];
        hash_first ^=
            static_cast<int64_t>(token_ids[token_base + 1]) *
            multipliers[multiplier_base + 1];
        hash_second = hash_first ^
            (static_cast<int64_t>(token_ids[token_base + 2]) *
             multipliers[multiplier_base + 2]);
    }

    int first_lo = __builtin_mxc_mov_shfl(
        static_cast<int>(hash_first), 0x150, 0xf, 0xf, 0);
    int first_hi = __builtin_mxc_mov_shfl(
        static_cast<int>(hash_first >> 32), 0x150, 0xf, 0xf, 0);
    int second_lo = __builtin_mxc_mov_shfl(
        static_cast<int>(hash_second), 0x150, 0xf, 0xf, 0);
    int second_hi = __builtin_mxc_mov_shfl(
        static_cast<int>(hash_second >> 32), 0x150, 0xf, 0xf, 0);
    int64_t hash = static_cast<int64_t>(
        (static_cast<uint64_t>(table < 8 ? first_hi : second_hi) << 32) |
        static_cast<uint32_t>(table < 8 ? first_lo : second_lo));

    int metadata_index = layer * kTables + table;
    output[index] = exact_mod(hash, vocab_sizes[metadata_index]) +
                    offsets[metadata_index];
}

at::Tensor engram_hash_forward_out(
    const at::Tensor& token_ids,
    const at::Tensor& multipliers,
    const at::Tensor& vocab_sizes,
    const at::Tensor& offsets,
    const at::Tensor& output) {
    constexpr int kOutputElements = kLayers * kNumTokens * kTables;
    constexpr int kGridSize = (kOutputElements + kBlockSize - 1) / kBlockSize;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    engram_hash_kernel<<<kGridSize, kBlockSize, 0, stream>>>(
        token_ids.data_ptr<int32_t>(),
        multipliers.data_ptr<int64_t>(),
        vocab_sizes.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        output.data_ptr<int32_t>());
    return output;
}

at::Tensor engram_hash_forward_group16_out(
    const at::Tensor& token_ids,
    const at::Tensor& multipliers,
    const at::Tensor& vocab_sizes,
    const at::Tensor& offsets,
    const at::Tensor& output) {
    constexpr int kOutputElements = kLayers * kNumTokens * kTables;
    constexpr int kGridSize = (kOutputElements + kBlockSize - 1) / kBlockSize;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    engram_hash_group16_kernel<<<kGridSize, kBlockSize, 0, stream>>>(
        token_ids.data_ptr<int32_t>(),
        multipliers.data_ptr<int64_t>(),
        vocab_sizes.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        output.data_ptr<int32_t>());
    return output;
}

}  // namespace

TORCH_LIBRARY(ks_engram_hash, module) {
    module.def("forward_out", &engram_hash_forward_out);
    module.def("forward_group16_out", &engram_hash_forward_group16_out);
}

PYBIND11_MODULE(ks_engram_hash_ext, module) {
    module.def("forward", &engram_hash_forward_out);
    module.def("forward_group16", &engram_hash_forward_group16_out);
}
