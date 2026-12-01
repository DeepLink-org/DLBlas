#pragma once
// Fixed competition shape: one thread computes one output. Threads for a
// token are contiguous, so all 16 output stores are coalesced.

#ifndef ENGRAM_BLOCK_SIZE
#define ENGRAM_BLOCK_SIZE 128
#endif

#ifndef ENGRAM_LANES
#define ENGRAM_LANES 16
#endif

__device__ __forceinline__ int32_t fast_mod_i64_i32(int64_t hash, int32_t d) {
    int64_t q = (int64_t)((double)hash / (double)d);
    int64_t r = hash - q * (int64_t)d;
    if (r < 0) r += d;
    if (r >= d) r -= d;
    return (int32_t)r;
}

__global__ void engram_hash_kernel_opt(
    const int32_t* ngram_token_ids,
    const int64_t* multipliers,
    const int32_t* vocab_sizes,
    const int32_t* offsets,
    int32_t* output,
    int num_tokens,
    int max_ngram_size,
    int num_ngram_layers,
    int num_embed_table_per_ngram)
{
    int layer = blockIdx.y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int token = tid / ENGRAM_LANES;
    int lane = tid - token * ENGRAM_LANES;
    if (layer >= num_ngram_layers || token >= num_tokens) return;

    int token_base = token * 3;      // max_ngram_size=3
    int mult_base  = layer * 3;

    int32_t t0 = ngram_token_ids[token_base + 0];
    int32_t t1 = ngram_token_ids[token_base + 1];
    int64_t m0 = multipliers[mult_base + 0];
    int64_t m1 = multipliers[mult_base + 1];

    int64_t hash0 = (int64_t)t0 * m0;
    int64_t hash1 = hash0 ^ ((int64_t)t1 * m1);

    const int outputs_per_thread = 16 / ENGRAM_LANES;
    int first = lane * outputs_per_thread;
    int meta_base = layer * 16 + first;
    int out_base = layer * num_tokens * 16 + token * 16 + first;

    #pragma unroll
    for (int t = 0; t < outputs_per_thread; ++t) {
        int output_index = first + t;
        int32_t vs = vocab_sizes[meta_base + t];
        int64_t hash = hash1;
        if (output_index >= 8) {
            int32_t t2 = ngram_token_ids[token_base + 2];
            int64_t m2 = multipliers[mult_base + 2];
            hash ^= (int64_t)t2 * m2;
        }
        output[out_base + t] = fast_mod_i64_i32(hash, vs) + offsets[meta_base + t];
    }
}

void test_tmp_kernel_opt(
    int32_t* ngram_token_ids, int64_t* multipliers, int32_t* vocab_sizes, int32_t* offsets, int32_t* output,
    int num_tokens, int max_ngram_size, int num_ngram_layers, int num_embed_table_per_ngram,
    cudaStream_t stream)
{
    const int block_size = ENGRAM_BLOCK_SIZE;
    int total_threads = num_tokens * ENGRAM_LANES;
    int num_blocks_x = (total_threads + block_size - 1) / block_size;
    dim3 grid(num_blocks_x, num_ngram_layers);
    engram_hash_kernel_opt<<<grid, block_size, 0, stream>>>(
        ngram_token_ids, multipliers, vocab_sizes, offsets, output,
        num_tokens, max_ngram_size, num_ngram_layers, num_embed_table_per_ngram);
}
