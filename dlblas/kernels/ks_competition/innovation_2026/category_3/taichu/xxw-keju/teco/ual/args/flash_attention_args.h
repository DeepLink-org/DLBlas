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

#ifndef TECO_UAL_ARGS_FLASH_ATTENTION_ARGS_H_
#define TECO_UAL_ARGS_FLASH_ATTENTION_ARGS_H_

#include "ual/com/def.h"
#include "interface/include/tecoops.h"
#include "ual/args/reshape_and_cache_args.h"

using tecoops::ual::common::UALDataType;
namespace tecoops {
namespace ual {
namespace args {

typedef struct FlashAttentionArgs {
    int spe_num;
    int batch_size;
    int size_per_head;
    int local_head_num;
    int local_kv_head_num;
    int block_size;
    int block_table_dim;
    int max_q_seq_len;
    int max_k_seq_len;
    int max_block_num;
    float softmax_scale;
    const int *q_seq_lens;
    const int *kv_seq_lens;
    const int *block_table;
    const void * q;
    void *key_cache;
    void *value_cache;
    void *fmha_out;
    void *workspace;
    // Split-KV decode stores partial softmax state for each split in the workspace.
    int kv_split;
    int phase;
    // Optional cache write performed before attention reads the cache.
    int rac_pending;
    ReshapeAndCacheArgs rac;
    // Optional cumulative query offsets of length batch + 1. Keep q_seq_lens valid when using these offsets.
    const int *q_cu_seqlens;
} FlashAttentionArgs;

typedef struct FlashAttentionPatchArgs {
    FlashAttentionArgs *rvargs;
    UALDataType data_type;
} FlashAttentionPatchArgs;

}  // namespace args
}  // namespace ual
}  // namespace tecoops

// Host declarations shared by the PyTorch binding and the operator interface.
/* A reshape_and_cache call whose kernel launch has been DEFERRED so that
 * FlashAttention can absorb it. Same arguments tecoopsReshapeAndCache takes.
 *
 * vLLM issues reshape_and_cache and then flash_attention back-to-back on every
 * attention layer, so at batch 1 the pair costs two launches per layer to attend
 * over a whole context and to move about two kilobytes. Handing the write to
 * tecoopsFlashAttentionFused makes it one launch: the kernel performs the write
 * in its prologue and orders it against every reader with a device barrier.
 *
 * tecoopsFlashAttention is unchanged and remains the entry point when there is
 * nothing pending; it simply forwards a NULL here.
 *
 * qCuSeqLens is an optional device pointer to the caller's CUMULATIVE query
 * offsets (batch+1 int32 entries, the varlen cu_seqlens_q). When non-NULL the
 * kernel derives q_seq_len(b) = qCuSeqLens[b+1] - qCuSeqLens[b] itself, which
 * lets the caller skip materialising q_seq_lens -- a device elementwise kernel
 * launch on every attention call. It is ADDITIONAL to q_seq_lens, never a
 * replacement: q_seq_lens must still be a valid in-bounds array. NULL is the
 * unchanged path, and the interface honours it only for prefill
 * (max_seqlen_q > 1).
 */
typedef struct tecoopsPendingCacheWrite {
    const void *key;
    const void *value;
    const int64_t *slot_mapping;
    void *key_cache;
    void *value_cache;
    int num_tokens;
    int num_kv_heads;
    int head_size;
    int num_blocks;
    int block_size;
} tecoopsPendingCacheWrite_t;

tecoopsStatus_t tecoopsFlashAttentionFused(tecoopsHandle_t handle,
                                           int max_seqlen_q, int max_seqlen_k,
                                           int max_block_num, const int *q_seq_lens,
                                           const int *kv_seq_lens,
                                           const tecoopsTensorDescriptor_t blockTableDesc,
                                           const void *blockTable,
                                           const tecoopsTensorDescriptor_t qDataDesc,
                                           const void *qData,
                                           const tecoopsTensorDescriptor_t kCacheDesc,
                                           const void *kCache,
                                           const tecoopsTensorDescriptor_t vCacheDesc,
                                           const void *vCache,
                                           const tecoopsTensorDescriptor_t oDataDesc,
                                           void *oData, void *workspace,
                                           const tecoopsPendingCacheWrite_t *pendingCacheWrite,
                                           const int *qCuSeqLens);


#endif  // TECO_UAL_ARGS_FLASH_ATTENTION_ARGS_H_
