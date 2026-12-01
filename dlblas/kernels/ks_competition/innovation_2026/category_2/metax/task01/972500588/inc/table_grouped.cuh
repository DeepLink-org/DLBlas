#pragma once

#ifndef ENGRAM_BLOCK_SIZE
#define ENGRAM_BLOCK_SIZE 128
#endif

__device__ __forceinline__ int32_t table_grouped_mod(
    int64_t hash, int32_t divisor, double reciprocal) {
    int64_t quotient = static_cast<int64_t>(
        static_cast<double>(hash) * reciprocal);
    int64_t remainder = hash - quotient * static_cast<int64_t>(divisor);
    if (remainder < 0) remainder += divisor;
    if (remainder >= divisor) remainder -= divisor;
    return static_cast<int32_t>(remainder);
}

__global__ void engram_hash_kernel_opt(
    const int32_t* __restrict__ token_ids,
    const int64_t* __restrict__ multipliers,
    const int32_t* __restrict__ vocab_sizes,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ output,
    int num_tokens,
    int,
    int,
    int) {
    constexpr int blocks_per_table = 4096 / ENGRAM_BLOCK_SIZE;
    int token_block = blockIdx.x % blocks_per_table;
    int table_and_layer = blockIdx.x / blocks_per_table;
    int table = table_and_layer & 15;
    int layer = table_and_layer >> 4;
    int token = token_block * ENGRAM_BLOCK_SIZE + threadIdx.x;

    __shared__ int32_t divisor;
    __shared__ int32_t offset;
    __shared__ double reciprocal;
    if (threadIdx.x == 0) {
        int metadata_index = layer * 16 + table;
        divisor = vocab_sizes[metadata_index];
        offset = offsets[metadata_index];
        reciprocal = 1.0 / static_cast<double>(divisor);
    }
    __syncthreads();

    int token_base = token * 3;
    int multiplier_base = layer * 3;
    int64_t hash = static_cast<int64_t>(token_ids[token_base]) *
                   multipliers[multiplier_base];
    hash ^= static_cast<int64_t>(token_ids[token_base + 1]) *
            multipliers[multiplier_base + 1];
    if (table >= 8) {
        hash ^= static_cast<int64_t>(token_ids[token_base + 2]) *
                multipliers[multiplier_base + 2];
    }

    int output_index = layer * num_tokens * 16 + token * 16 + table;
    output[output_index] = table_grouped_mod(hash, divisor, reciprocal) + offset;
}

void test_tmp_kernel_opt(
    int32_t* token_ids,
    int64_t* multipliers,
    int32_t* vocab_sizes,
    int32_t* offsets,
    int32_t* output,
    int num_tokens,
    int max_ngram_size,
    int num_ngram_layers,
    int num_embed_table_per_ngram,
    cudaStream_t stream) {
    constexpr int blocks_per_table = 4096 / ENGRAM_BLOCK_SIZE;
    constexpr int grid_size = 2 * 16 * blocks_per_table;
    engram_hash_kernel_opt<<<grid_size, ENGRAM_BLOCK_SIZE, 0, stream>>>(
        token_ids,
        multipliers,
        vocab_sizes,
        offsets,
        output,
        num_tokens,
        max_ngram_size,
        num_ngram_layers,
        num_embed_table_per_ngram);
}
