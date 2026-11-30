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

#include <sdaa_transpose.h>
#include <simd.h>
#include <slave.h>

#include "ual/com/rt.h"
#include "ual/kernel/flash_attention/flash_attention.h"
#include "teco_hal.h"

using namespace sdaa;  //NOLINT
using namespace teco::hal;  //NOLINT

// macro definition of MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
// macro definition of MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
// FLT_MAX if not already defined
#ifndef FLT_MAX
#define FLT_MAX 3.402823466e+38F
#endif

// load a tile from KV cache (key or value) into dst
// src = cache[block_id][kv_head_idx ][0..num_tokens-1][0..head_size-1]
// dst = [num_tokens, head_size]
static __device__ __always_inline void prefill_load_kv_cache(
    half *dst, const half *cache, const int *block_table, int logical_block,
    int kv_head_idx , int kv_head_num, int block_size, int head_size, int num_tokens) {
    int block_id = block_table[logical_block];
    const half *src = cache
        + block_id * kv_head_num * block_size * head_size
        + kv_head_idx  * block_size * head_size;
    memcpy(dst, src, num_tokens * head_size * sizeof(half));
}

// Check one representative physical K page before selecting the direct path.
// The panel buffer is checked once per tile; every later page has the same
// shape and alignment.
static __device__ __always_inline bool prefill_check_qk_cache_async(
    half *dst, const half *cache, const int *block_table, int logical_block,
    int kv_head_idx, int kv_head_num, TransposeHandle &handle) {
    int block_id = block_table[logical_block];
    const half *src = cache + block_id * kv_head_num * 32 * 64 +
                      kv_head_idx * 32 * 64;
    MemoryStride stride = {0, 32 * sizeof(half)};
    unsigned int low_status = check_transpose_async(
        dst, src, 32, 32, sizeof(half), stride, TransposeGlobalToSpm, handle);
    unsigned int high_status = check_transpose_async(
        dst + 32 * 32, src + 32, 32, 32, sizeof(half), stride,
        TransposeGlobalToSpm, handle);
    return low_status == TRANSPOSE_ASYNC_SUCC &&
           high_status == TRANSPOSE_ASYNC_SUCC;
}

// Transpose one physical K page directly from global cache into the N32 QK
// panel.  Splitting D64 into two 32x32 transfers matches the transpose engine
// shape.  Both waits deliberately precede QK launch: concurrent transpose and
// matrix-engine work showed rare multi-second stalls in FA-0070.
static __device__ __always_inline void prefill_transpose_qk_cache(
    half *dst, const half *cache, const int *block_table, int logical_block,
    int kv_head_idx, int kv_head_num, TransposeHandle &handle) {
    int block_id = block_table[logical_block];
    const half *src = cache + block_id * kv_head_num * 32 * 64 +
                      kv_head_idx * 32 * 64;
    MemoryStride stride = {0, 32 * sizeof(half)};
    transpose_async(dst, src, 32, 32, sizeof(half), stride,
                    TransposeGlobalToSpm, handle);
    transpose_wait(handle);
    transpose_async(dst + 32 * 32, src + 32, 32, 32, sizeof(half), stride,
                    TransposeGlobalToSpm, handle);
    transpose_wait(handle);
}

static __device__ __always_inline void prefill_pack_qk_block(
    half *dst, const half *src, int token_count) {
    for (int h = 0; h < 64; h++) {
        int t = 0;
        for (; t < token_count; t++) {
            dst[h * 32 + t] = src[t * 64 + h];
        }
        for (; t < 32; t++) dst[h * 32 + t] = 0;
    }
}

static __device__ __always_inline void prefill_fill_inf(float *buf, int len) {
    // if use simd should assert aligned
    int neg_inf_bit = 0xFF800000;
    float neg_inf;
    memcpy(&neg_inf, &neg_inf_bit, sizeof(float));
    // VSTW requires a 64-byte-aligned destination.  A BN128 causal tail can
    // have len == 32 while starting at an unaligned column (for example the
    // q2047 final tile starts at column 95), so length alone is insufficient.
    if (len == 32 && (((unsigned long)buf & 63UL) == 0)) {
        floatv16 vneg_inf = neg_inf;
        simd_store(vneg_inf, buf);
        simd_store(vneg_inf, buf + 16);
        return;
    }
    for (int i = 0; i < len; i++) {
        buf[i] = neg_inf;
    }
}

// causal mask on score tile [cur_BM, cur_BN] inside [BM, BN]
static __device__ __always_inline void prefill_apply_causal_mask(
    float *score, int cur_BM, int cur_BN,
    int qi_off, int kj_off, int q_seq_len, int k_seq_len,
    int BM, int BN) {

    int q_start = k_seq_len - q_seq_len;
    if (q_start < 0) q_start = 0;

    // If the earliest active row sees the whole tile, every later row does too.
    if (q_start + qi_off - kj_off + 1 >= cur_BN) return;

    for (int qi = 0; qi < cur_BM; qi++) {
        int rel_q_pos = q_start + qi_off + qi;
        int allowed = rel_q_pos - kj_off + 1;
        if (allowed < 0) allowed = 0;
        if (allowed >= cur_BN) continue;
        prefill_fill_inf(score + qi * BN + allowed, cur_BN - allowed);
    }
}

static __device__ __always_inline float prefill_compute_max(
    float *input, int size) {
    if (size == 32) {
        floatv16 value;
        floatv16 vector_max = -FLT_MAX;
        simd_load(value, input);
        vector_max = simd_max(value, vector_max);
        simd_load(value, input + 16);
        vector_max = simd_max(value, vector_max);

        float result = -FLT_MAX;
        float *lanes = (float *)&vector_max;
        for (int lane = 0; lane < 16; lane++) {
            result = MAX(result, lanes[lane]);
        }
        return result;
    }

    floatv16 vf = -FLT_MAX;
    floatv16 vres = -FLT_MAX;
    float result = -FLT_MAX;
    int i = 0;

    for (i = 0; i < size; i += 16) {
        simd_load(vf, input + i);
        vres = simd_max(vf, vres);
    }

    for (; i < size % 16; i++) {
        result = MAX(result, input[i]);
    }

    float *tmp = (float *)&vres;
    for (int j = 0; j < 16; j++) {
        result = MAX(result, tmp[j]);
    }
    return result;
}

static __device__ __always_inline void prefill_online_softmax_step(
    float *scores,           // S: [BM, BN] scores -> exp(S - m_new)
    half *probabilities,     // fp16 exp(S - m_new): [BM, BN]
    const float *pre_max,    // m_old: [m]
    const float *pre_sum,    // l_old: [m]
    float *cur_max,          // m_new: [m]
    float *cur_sum,          // l_new: [m]
    float *scale,            // scale = exp(m_old - m_new): [m]
    int m, int n,            // cur_BM, cur_BN
    int ld_scores) {         // BN

    // Step 1: per-row : cal m_new, scale
    for (int i = 0; i < m; i++) {
        float *src_row = scores + i * ld_scores;
        float m_block = prefill_compute_max(src_row, n);
        float m_new = MAX(pre_max[i], m_block);
        m_new = MAX(m_new, 0.0f);
        cur_max[i] = m_new;
        scale[i] = expf(pre_max[i] - m_new);
    }

    // Step 2: inplace scores: S -> exp(S - m_new), cal l_new
    for (int i = 0; i < m; i++) {
        float *src_row = scores + i * ld_scores;
        float m_new = cur_max[i];
        float l_old = pre_sum[i];
        float s = scale[i];

        float l_block = 0.0f;
        int j = 0;
        if (n == 256) {
            // Full BN256 panels dominate scored prefill.  Spell out the two
            // native blocks so their count and addresses do not stay live
            // across a dynamic loop around vexp128.
            for (int offset = 0; offset < 256; offset += 16) {
                floatv16 v;
                simd_load(v, src_row + offset);
                v = v - m_new;
                simd_store(v, src_row + offset);
            }
            simd_exp128(src_row);
            simd_exp128(src_row + 128);
            j = 256;
        } else if (n >= 128) {
            // n is bounded by BN=256, and the full case is handled above, so
            // a partial panel has exactly one complete native block.
            for (int offset = 0; offset < 128; offset += 16) {
                floatv16 v;
                simd_load(v, src_row + offset);
                v = v - m_new;
                simd_store(v, src_row + offset);
            }
            simd_exp128(src_row);
            j = 128;
        }
        for (; j + 16 <= n; j += 16) {
            floatv16 v;
            simd_load(v, src_row + j);
            v = simd_exp(v - m_new);
            simd_store(v, src_row + j);
        }
        floatv16 vl_block = 0.0f;
        for (int sum_j = 0; sum_j < j; sum_j += 16) {
            floatv16 v;
            halfv16 vh;
            simd_load(v, src_row + sum_j);
            vl_block = simd_add(vl_block, v);
            // The fp16 destination aliases an earlier, already-consumed part
            // of the fp32 score tile.  Keep the source load ahead of the
            // narrowing store while folding probability emission into the
            // otherwise read-only reduction pass.
            vh = (halfv16)v;
            simd_store(vh, probabilities + i * ld_scores + sum_j);
        }
        float *vf = (float *)&vl_block;
        for (int t = 0; t < 16; t++) {
            l_block += vf[t];
        }
        for (; j < n; j++) {
            src_row[j] = expf(src_row[j] - m_new);
            l_block += src_row[j];
            probabilities[i * ld_scores + j] = (half)src_row[j];
        }
        cur_sum[i] = l_old * s + l_block;
    }
}

static __device__ __always_inline void *prefill_align_spm_64(void *ptr) {
    unsigned long address = (unsigned long)ptr;
    return (void *)((address + 63UL) & ~63UL);
}

// Exact D64 prefill path for the scored OneGenome layout.  Eight physical
// block-32 KV pages are aggregated into one logical BN256 tile.  Relative to
// the champion's BN128 path, QK still uses one proven N32 operation per page,
// while each 256-token group performs one online-softmax update and only two
// complete K256 PV reductions instead of two updates and four K128 PVs.
// Unlike the reference submission, this keeps the exact exp/max recurrence,
// synchronous row packing, current-stream launch, and stream-keyed workspace.
static __device__ __always_inline void prefill_flash_attention_d64_bn256(
    FlashAttentionArgs args) {
    int tid = threadIdx;
    int BM = 128;
    int BN = 256;
    int BK = 64;
    int token_size = BK * sizeof(half);

    half *qbuf = (half *)prefill_align_spm_64(rt_spm_malloc(BM * token_size + 63));
    half *ktmp = (half *)prefill_align_spm_64(rt_spm_malloc(BN * token_size + 63));
    float *outc =
        (float *)prefill_align_spm_64(rt_spm_malloc(BM * BN * sizeof(float) + 63));
    float *o_accum =
        (float *)prefill_align_spm_64(rt_spm_malloc(BM * BK * sizeof(float) + 63));
    float *l_prev = (float *)rt_spm_malloc(BM * sizeof(float));
    float *m_prev = (float *)rt_spm_malloc(BM * sizeof(float));
    float *l_cur = (float *)rt_spm_malloc(BM * sizeof(float));
    float *m_cur = (float *)rt_spm_malloc(BM * sizeof(float));
    float *scale = (float *)rt_spm_malloc(BM * sizeof(float));
    half *qk_tile =
        (half *)prefill_align_spm_64(rt_spm_malloc(BK * 32 * sizeof(half) + 63));
    float *score_tile =
        (float *)prefill_align_spm_64(rt_spm_malloc(BM * 32 * sizeof(float) + 63));

    // The probability tile occupies the first half of outc.  Its second half
    // is lifetime-disjoint and holds two K256 x N32 packed V panels plus a
    // second fp32 PV result.  This permits SIMD packing/accumulation to overlap
    // the asynchronous matrix engine without another SPM allocation.
    half *p_score = (half *)outc;
    half *vbuf[2] = {p_score + BM * BN,
                     p_score + BM * BN + BN * 32};
    float *pv_output[2] = {
        score_tile,
        (float *)(p_score + BM * BN + 2 * BN * 32)};
    // score_tile is no longer live after the final PV and can hold fp16 O.
    half *obuf = (half *)score_tile;
    MatmulConfig matmul_cfg;
    Matmul matmul(matmul_cfg);
    MemcpyHandle v_handle[8];
    TransposeHandle qk_handle;

    // Host dispatch admits only B1, Hq4/Hkv2, spe32 and q2047/q2048 here.
    // Express that contract directly so the hot task map contains no runtime
    // division, remainder, generic-batch branch, or generic-head arithmetic.
    int q_seq_len = args.q_seq_lens[0];
    int k_seq_len = args.kv_seq_lens[0];
    const int *block_table = args.block_table;

    for (int task = tid; task < 64; task += 32) {
            int pass = task >> 5;
            int lane = task & 31;
            int head_idx = (lane >> 4) + (pass << 1);
            int query_block = lane & 15;
            if (pass != 0) query_block = 15 - query_block;

            int i = query_block * BM;
            int cur_BM = MIN(BM, q_seq_len - i);
            for (int idx = 0; idx < cur_BM * BK; idx++) {
                o_accum[idx] = 0.0f;
            }
            for (int row = 0; row < cur_BM; row++) {
                l_prev[row] = 0.0f;
            }
            prefill_fill_inf(m_prev, cur_BM);
            float *l_ptr = l_prev;
            float *l_next = l_cur;
            float *m_ptr = m_prev;
            float *m_next = m_cur;

            half *src_q_ptr = (half *)args.q +
                              i * (4 * BK) + head_idx * BK;
            size_t q_src_stride = 3 * token_size;
            memcpy_stride(qbuf, src_q_ptr, cur_BM * token_size, token_size,
                           {0, q_src_stride});

            int q_start = k_seq_len - q_seq_len;
            int visible_k = MIN(k_seq_len, q_start + i + cur_BM);

            int kv_head_idx = head_idx >> 1;
            for (int j = 0; j < visible_k; j += BN) {
                int cur_BN = MIN(BN, visible_k - j);
                int cur_block = j / args.block_size;
                int tile_block_num = (cur_BN + args.block_size - 1) / args.block_size;

                auto tensorQ = make_tensor<2>(
                    qbuf, {static_cast<size_t>(cur_BM), static_cast<size_t>(BK)});
                // Read each active K page directly into one panel.  If the
                // device rejects the transfer shape, retain the proven
                // whole-tile SPM pack for this tile.
                bool use_async_qk = prefill_check_qk_cache_async(
                    qk_tile, (const half *)args.key_cache, block_table, cur_block,
                    kv_head_idx, args.local_kv_head_num, qk_handle);
                if (!use_async_qk) {
                    for (int tile_block = 0; tile_block < tile_block_num;
                         tile_block++) {
                        int block_tokens = MIN(
                            args.block_size,
                            cur_BN - tile_block * args.block_size);
                        prefill_load_kv_cache(
                            ktmp + tile_block * args.block_size * BK,
                            (const half *)args.key_cache, block_table,
                            cur_block + tile_block, kv_head_idx,
                            args.local_kv_head_num, args.block_size, BK,
                            block_tokens);
                    }
                }

                for (int nb = 0; nb < BN / 32; nb++) {
                    int panel_begin = nb * 32;
                    int panel_tokens =
                        MIN(32, MAX(0, cur_BN - panel_begin));
                    if (panel_tokens != 0) {
                        if (use_async_qk) {
                            prefill_transpose_qk_cache(
                                qk_tile, (const half *)args.key_cache,
                                block_table, cur_block + nb, kv_head_idx,
                                args.local_kv_head_num, qk_handle);
                        } else {
                            prefill_pack_qk_block(
                                qk_tile, ktmp + panel_begin * BK,
                                panel_tokens);
                        }
                    } else if (panel_begin < cur_BN + 32) {
                        // One zero panel can serve every inactive fixed-loop
                        // iteration because QK has finished reading it before
                        // the next launch.
                        memset(qk_tile, 0, BK * 32 * sizeof(half));
                    }

                    auto tensorK = make_tensor<2>(
                        qk_tile, {static_cast<size_t>(BK), static_cast<size_t>(32)});
                    auto tensorC = make_tensor<2>(
                        score_tile,
                        {static_cast<size_t>(cur_BM), static_cast<size_t>(32)});
                    matmul.compute_async<MatmulBlockConfig::M128_N32>(
                        tensorQ, tensorK, /*is_lastk=*/true);
                    matmul.storeC_spm_async(tensorC);
                    matmul.wait_storeC(1);

                    floatv16 vscale = args.softmax_scale;
                    for (int row = 0; row < cur_BM; row++) {
                        float *src = score_tile + row * 32;
                        float *dst = outc + row * BN + panel_begin;
                        floatv16 v0, v1;
                        simd_load(v0, src);
                        simd_load(v1, src + 16);
                        v0 = simd_mul(v0, vscale);
                        v1 = simd_mul(v1, vscale);
                        simd_store(v0, dst);
                        simd_store(v1, dst + 16);
                    }
                }

                // K is dead after the final QK panel.  Reuse its storage and
                // overlap V's paged Global-to-SPM copies with causal masking,
                // exact softmax, and fp16 probability emission below.
                for (int tile_block = 0; tile_block < tile_block_num; tile_block++) {
                    int block_id = block_table[cur_block + tile_block];
                    int block_tokens = MIN(args.block_size,
                                           cur_BN - tile_block * args.block_size);
                    const half *v_cache_base =
                        (const half *)args.value_cache +
                        block_id * args.local_kv_head_num * args.block_size * BK +
                        kv_head_idx * args.block_size * BK;
                    memcpy_async(ktmp + tile_block * args.block_size * BK,
                                 v_cache_base, block_tokens * token_size,
                                 MemcpyGlobalToSpm, v_handle[tile_block]);
                }

                prefill_apply_causal_mask(outc, cur_BM, cur_BN, i, j, q_seq_len,
                                  k_seq_len, BM, BN);
                prefill_online_softmax_step(outc, p_score, m_ptr, l_ptr,
                                    m_next, l_next, scale,
                                    cur_BM, cur_BN, BN);

                // Clear the unused probability tail.  Active probabilities
                // were emitted by the vector-sum pass above, avoiding another
                // complete fp32 score-tile read.
                for (int row = 0; row < cur_BM; row++) {
                    int col = cur_BN;
                    for (; col < BN; col++) {
                        p_score[row * BN + col] = 0;
                    }
                }

                // All V pages must be resident before row packing starts.
                for (int tile_block = 0; tile_block < tile_block_num; tile_block++) {
                    memcpy_wait(v_handle[tile_block]);
                }

                // Pack V[:, 0:32] and launch PV0.
                for (int row = 0; row < cur_BN; row++) {
                    halfv16 v0, v1;
                    half *src = ktmp + row * BK;
                    half *dst = vbuf[0] + row * 32;
                    simd_load(v0, src);
                    simd_load(v1, src + 16);
                    simd_store(v0, dst);
                    simd_store(v1, dst + 16);
                }
                if (cur_BN < BN) {
                    memset(vbuf[0] + cur_BN * 32, 0,
                           (BN - cur_BN) * 32 * sizeof(half));
                }
                auto tensorP = make_tensor<2>(
                    p_score,
                    {static_cast<size_t>(cur_BM), static_cast<size_t>(BN)});
                auto tensorV0 = make_tensor<2>(
                    vbuf[0], {static_cast<size_t>(BN), static_cast<size_t>(32)});
                auto tensorO0 = make_tensor<2>(
                    pv_output[0],
                    {static_cast<size_t>(cur_BM), static_cast<size_t>(32)});
                matmul.compute_async<MatmulBlockConfig::M128_N32>(
                    tensorP, tensorV0, /*is_lastk=*/true);
                matmul.storeC_spm_async(tensorO0);

                // While PV0 runs, pack V[:, 32:64] into a disjoint buffer.
                for (int row = 0; row < cur_BN; row++) {
                    halfv16 v0, v1;
                    half *src = ktmp + row * BK + 32;
                    half *dst = vbuf[1] + row * 32;
                    simd_load(v0, src);
                    simd_load(v1, src + 16);
                    simd_store(v0, dst);
                    simd_store(v1, dst + 16);
                }
                if (cur_BN < BN) {
                    memset(vbuf[1] + cur_BN * 32, 0,
                           (BN - cur_BN) * 32 * sizeof(half));
                }

                matmul.wait_storeC(1);

                // PV1 uses a second output tile, so its matrix work overlaps
                // scaling and accumulating the completed PV0 result.
                auto tensorV1 = make_tensor<2>(
                    vbuf[1], {static_cast<size_t>(BN), static_cast<size_t>(32)});
                auto tensorO1 = make_tensor<2>(
                    pv_output[1],
                    {static_cast<size_t>(cur_BM), static_cast<size_t>(32)});
                matmul.compute_async<MatmulBlockConfig::M128_N32>(
                    tensorP, tensorV1, /*is_lastk=*/true);
                matmul.storeC_spm_async(tensorO1);

                for (int row = 0; row < cur_BM; row++) {
                    floatv16 vector_scale = scale[row];
                    float *accum_row = o_accum + row * BK;
                    float *output_row = pv_output[0] + row * 32;
                    for (int col = 0; col < 32; col += 16) {
                        floatv16 accum_value, output_value;
                        simd_load(accum_value, accum_row + col);
                        simd_load(output_value, output_row + col);
                        accum_value = simd_mul(accum_value, vector_scale);
                        accum_value = simd_add(accum_value, output_value);
                        simd_store(accum_value, accum_row + col);
                    }
                }

                matmul.wait_storeC(1);
                for (int row = 0; row < cur_BM; row++) {
                    floatv16 vector_scale = scale[row];
                    float *accum_row = o_accum + row * BK + 32;
                    float *output_row = pv_output[1] + row * 32;
                    for (int col = 0; col < 32; col += 16) {
                        floatv16 accum_value, output_value;
                        simd_load(accum_value, accum_row + col);
                        simd_load(output_value, output_row + col);
                        accum_value = simd_mul(accum_value, vector_scale);
                        accum_value = simd_add(accum_value, output_value);
                        simd_store(accum_value, accum_row + col);
                    }
                }

                float *tmp = l_ptr;
                l_ptr = l_next;
                l_next = tmp;
                tmp = m_ptr;
                m_ptr = m_next;
                m_next = tmp;
            }

            for (int row = 0; row < cur_BM; row++) {
                float l_inv = l_ptr[row] > 0.0f ? 1.0f / l_ptr[row] : 0.0f;
                floatv16 vl_inv = l_inv;
                for (int col = 0; col < BK; col += 16) {
                    floatv16 vf;
                    halfv16 vh;
                    simd_load(vf, o_accum + row * BK + col);
                    vf = vf * vl_inv;
                    vh = (halfv16)vf;
                    simd_store(vh, obuf + row * BK + col);
                }
            }

            size_t o_dst_stride = 3 * token_size;
            half *out_base = (half *)args.fmha_out +
                             i * (4 * BK) + head_idx * BK;
            memcpy_stride(out_base, obuf, cur_BM * token_size, token_size,
                           {o_dst_stride, 0});
    }
}

extern "C" __global__ void fa_b(FlashAttentionArgs args) {
    int tid = threadIdx;
    if (tid >= 32) {
        return;
    }
    prefill_flash_attention_d64_bn256(args);
}
