// BSD 3- Clause License Copyright (c) 2024, Tecorigin Co., Ltd. All rights
// reserved.
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// Redistributions of source code must retain the above copyright notice,
// this list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
// Neither the name of the copyright holder nor the names of its contributors
// may be used to endorse or promote products derived from this software
// without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION)
// HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
// STRICT LIABILITY,OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)  ARISING IN ANY
// WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY
// OF SUCH DAMAGE.

#ifndef TECO_UAL_KERNEL_RESHAPE_AND_CACHE_RESHAPE_AND_CACHE_H_
#define TECO_UAL_KERNEL_RESHAPE_AND_CACHE_RESHAPE_AND_CACHE_H_

#include "ual/args/reshape_and_cache_args.h"

using tecoops::ual::args::ReshapeAndCacheArgs;

__global__ void teco_slave_reshape_and_cache_fp16(ReshapeAndCacheArgs args);

// Shared device implementation of the KV cache write.

// Both entry points use the same slot mapping and cache layout.

// Include the device definitions required by both kernel translation units.
#include <simd.h>
#include <slave.h>

#include "ual/args/reshape_and_cache_args.h"
#include "ual/com/rt.h"

using namespace sdaa;  // NOLINT

// Select the value cache layout consistently in the writer and attention reader.
#ifndef FA_V_SPLIT_PLANE
#define FA_V_SPLIT_PLANE 0
#endif
#define FA_V_PLANE_W 32   // == gemm_bn at both P@V sites
// ---------------------------------------------------------------------------

// Internal linkage allows both kernel translation units to include this implementation.
static __device__ void teco_reshape_and_cache_body_fp16(
    const tecoops::ual::args::ReshapeAndCacheArgs &args, int tid, int core_num) {
    int H = args.num_kv_heads;
    int D = args.size_per_head;
    int T = args.num_tokens;
    int block_size = args.block_size;

    int block_stride  = args.block_stride;
    int head_stride   = args.head_stride;
    int entry_stride  = args.entry_stride;
    int key_stride    = args.key_stride;
    int value_stride  = args.value_stride;

    const half *key   = (const half *)(args.key);
    const half *value = (const half *)(args.value);
    const int64_t *slot_mapping = args.slot_mapping;
    half *key_cache   = (half *)(args.key_cache);
    half *value_cache = (half *)(args.value_cache);

    int head_bytes = D * sizeof(half);
    int tile_bytes = D * block_size * sizeof(half);   // == head_stride

    // Full K blocks store dimensions contiguously across tokens for the decode reader.
    int64_t *slots  = (int64_t *)rt_spm_malloc(block_size * sizeof(int64_t));
    half    *gather = (half *)rt_spm_malloc(tile_bytes);   // [block_size][D]
    half    *tile   = (half *)rt_spm_malloc(tile_bytes);   // [D][block_size]
    // Column-source resolution for the hybrid owner path, hoisted out of the
    // head loop: token index in `key`, or -1 meaning "already in cache".
    int     *col_src = (int *)rt_spm_malloc(block_size * sizeof(int));

    int num_groups = (T + block_size - 1) / block_size;
    for (int g = tid; g < num_groups; g += core_num) {
        int t0 = g * block_size;
        int cnt = T - t0;
        if (cnt > block_size) cnt = block_size;

        memcpy(slots, slot_mapping + t0, cnt * sizeof(int64_t));

        // Fast path only when this group exactly fills one aligned cache block.
        int64_t s0 = slots[0];
        int fast = (cnt == block_size) && (s0 >= 0) && ((s0 % block_size) == 0);
        if (fast) {
            for (int i = 1; i < cnt; i++) {
                if (slots[i] != s0 + i) { fast = 0; break; }
            }
        }

        if (fast) {
            int block_id = (int)(s0 / block_size);
            for (int h = 0; h < H; h++) {
                // --- K: gather [block_size][D] -> SPM, transpose, one 4 KB write
                memcpy_stride(gather,
                              (const char *)key + (size_t)t0 * key_stride + h * head_bytes,
                              (size_t)block_size * head_bytes, head_bytes,
                              {0, (size_t)(key_stride - head_bytes)});
                for (int i = 0; i < block_size; i++) {
                    const half *srow = gather + i * D;
                    for (int d = 0; d < D; d++) {
                        tile[d * block_size + i] = srow[d];
                    }
                }
                memcpy((char *)key_cache + block_id * block_stride + h * head_stride,
                       tile, tile_bytes);

                // --- V: gathered token-major; written token-major or split-plane
                memcpy_stride(gather,
                              (const char *)value + (size_t)t0 * value_stride + h * head_bytes,
                              (size_t)block_size * head_bytes, head_bytes,
                              {0, (size_t)(value_stride - head_bytes)});
                if (FA_V_SPLIT_PLANE) {
                    // Permute d into planes in SPM, then one contiguous write --
                    // the same shape as the K transpose above, and free for the
                    // same reason: `gather` is already local. This is the cost the
                    // prefill reader stops paying S/BM times per block.
                    int np = D / FA_V_PLANE_W;
                    for (int s = 0; s < block_size; s++) {
                        const half *srow = gather + s * D;
                        for (int p = 0; p < np; p++) {
                            half *dst = tile + (size_t)p * block_size * FA_V_PLANE_W
                                      + (size_t)s * FA_V_PLANE_W;
                            const half *src = srow + p * FA_V_PLANE_W;
                            for (int k = 0; k < FA_V_PLANE_W; k++) dst[k] = src[k];
                        }
                    }
                    memcpy((char *)value_cache + block_id * block_stride + h * head_stride,
                           tile, tile_bytes);
                } else {
                    memcpy((char *)value_cache + block_id * block_stride + h * head_stride,
                           gather, tile_bytes);
                }
            }
        } else {
            // Incomplete K blocks use token-major storage. The completing token converts the block to dimension-major order.
            for (int i = 0; i < cnt; i++) {
                int t = t0 + i;
                int64_t slot = slots[i];
                if (slot < 0) continue;

                int block_id  = (int)(slot / block_size);
                int block_off = (int)(slot % block_size);

                const char *src_key   = (const char *)key   + (size_t)t * key_stride;
                const char *src_value = (const char *)value + (size_t)t * value_stride;

                // V: token-major within a slot under either layout -- the P@V gemm
                // reads it so. Under split-plane the slot's 128 B run becomes two
                // 64 B runs at fixed offsets; still disjoint from every other slot,
                // so this per-token write stays race-free with no protocol.
                if (FA_V_SPLIT_PLANE) {
                    int np = D / FA_V_PLANE_W;
                    int plane_bytes = FA_V_PLANE_W * (int)sizeof(half);
                    for (int h = 0; h < H; h++) {
                        char *vh = (char *)value_cache + block_id * block_stride
                                 + h * head_stride;
                        for (int p = 0; p < np; p++) {
                            memcpy(vh + (size_t)(p * block_size + block_off) * plane_bytes,
                                   src_value + h * head_bytes + p * plane_bytes,
                                   plane_bytes);
                        }
                    }
                } else {
                    for (int h = 0; h < H; h++) {
                        memcpy((char *)value_cache + block_id * block_stride
                                   + h * head_stride + block_off * entry_stride,
                               src_value + h * head_bytes, head_bytes);
                    }
                }

                int lo = t - block_size; if (lo < 0) lo = 0;
                int hi = t + block_size; if (hi > T) hi = T;
                int64_t base = slot - block_off;

                if (block_off != block_size - 1) {
                    // Not the owner. If the completer is in THIS call, defer:
                    // the owner will source this row straight from `key`.
                    // O(1) closed form first -- the completer sits exactly
                    // (block_size-1-block_off) positions ahead when the group is
                    // contiguous, which is every production call. The bounded
                    // scan is only a correctness fallback.
                    int deferred = 0;
                    int guess = t + (block_size - 1 - block_off);
                    if (guess < T && slot_mapping[guess] == base + block_size - 1) {
                        deferred = 1;
                    } else {
                        for (int t2 = lo; t2 < hi; t2++) {
                            if (slot_mapping[t2] == base + block_size - 1) {
                                deferred = 1;
                                break;
                            }
                        }
                    }
                    if (deferred) continue;

                    // Token-major K row: one contiguous head_bytes write, no scatter.
                    for (int h = 0; h < H; h++) {
                        memcpy((char *)key_cache + block_id * block_stride
                                   + h * head_stride + block_off * entry_stride,
                               src_key + h * head_bytes, head_bytes);
                    }
                    continue;
                }

                // OWNER: this token completes the block. Resolve every column's
                // source ONCE, outside the head loop, so the search runs
                // block_size times and not H*block_size times.
                for (int off = 0; off < block_size; off++) {
                    int src_t = t - (block_size - 1 - off);   // O(1) contiguous guess
                    if (!(src_t >= 0 && src_t < T
                          && slot_mapping[src_t] == base + off)) {
                        src_t = -1;
                        for (int t2 = lo; t2 < hi; t2++) {
                            if (slot_mapping[t2] == base + off) { src_t = t2; break; }
                        }
                    }
                    col_src[off] = src_t;   // -1 => already in cache, token-major
                }

                for (int h = 0; h < H; h++) {
                    for (int off = 0; off < block_size; off++) {
                        const half *col;
                        if (col_src[off] >= 0) {
                            col = (const half *)((const char *)key
                                      + (size_t)col_src[off] * key_stride
                                      + h * head_bytes);
                        } else {
                            col = (const half *)((const char *)key_cache
                                      + block_id * block_stride + h * head_stride
                                      + off * entry_stride);
                        }
                        for (int d = 0; d < D; d++) {
                            tile[d * block_size + off] = col[d];
                        }
                    }
                    memcpy((char *)key_cache + block_id * block_stride
                               + h * head_stride,
                           tile, tile_bytes);
                }
            }
        }
    }

    // Release scratch allocations in reverse order.
    rt_spm_free(col_src);
    rt_spm_free(tile);
    rt_spm_free(gather);
    rt_spm_free(slots);
}


#endif  // TECO_UAL_KERNEL_RESHAPE_AND_CACHE_RESHAPE_AND_CACHE_H_
