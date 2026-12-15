// BSD 3-Clause License
//
// Copyright (c) 2024, Tecorigin Co., Ltd.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "ual/ops/flash_attention/flash_attention.hpp"

#include "interface/common/convert.h"
#include "interface/common/macro.h"
#include "interface/include/builtin_type.h"
#include "interface/include/tecoops.h"
#include "ual/args/flash_attention_args.h"

using tecoops::Convert;
using tecoops::ual::args::FlashAttentionArgs;
using tecoops::ual::args::FlashAttentionPatchArgs;
using tecoops::ual::ops::FlashAttentionOp;

// check the compliance of the args of reduce variance operator
static tecoopsStatus_t flashAttentionCheckArgs(tecoopsHandle_t handle,
                                               const tecoopsTensorDescriptor_t kCacheDesc,
                                               const tecoopsTensorDescriptor_t vCacheDesc) {
    if (handle == nullptr) {
        ERROR("NULL Error: tecoopsHandle_t is nullptr \n");
        return TECOOPS_STATUS_NOT_INITIALIZED;
    }

    if (kCacheDesc->dataType != vCacheDesc->dataType) {
        ERROR("k_cache data_type must be equal to v_cache data_type \n");
        return TECOOPS_STATUS_BAD_PARAM;
    }

    if (kCacheDesc->dataType != TECOOPS_DATA_HALF) {
        ERROR("k v cache can only support TECOOPS_DATA_HALF now\n");
        return TECOOPS_STATUS_BAD_PARAM;
    }

    for (int i = 0; i < kCacheDesc->nbDims; ++i) {
        if (kCacheDesc->dimA[i] != vCacheDesc->dimA[i]) {
            ERROR("shape of k v cache is not equal\n");
            return TECOOPS_STATUS_BAD_PARAM;
        }
    }
    return TECOOPS_STATUS_SUCCESS;
}

// Use a single RUN_OP expansion for the attention launch paths.
static tecoopsStatus_t flashAttentionLaunch(FlashAttentionArgs &args,
                                            FlashAttentionPatchArgs &patch_arg,
                                            tecoopsHandle_t handle) {
    RUN_OP(FlashAttentionOp, args, patch_arg, handle);
    return TECOOPS_STATUS_SUCCESS;
}

tecoopsStatus_t tecoopsFlashAttention(tecoopsHandle_t handle,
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
                                      void *oData, void *workspace) {
    // The standalone entry point supplies no pending cache write.
    return tecoopsFlashAttentionFused(handle, max_seqlen_q, max_seqlen_k, max_block_num,
                                      q_seq_lens, kv_seq_lens, blockTableDesc, blockTable,
                                      qDataDesc, qData, kCacheDesc, kCache,
                                      vCacheDesc, vCache, oDataDesc, oData, workspace,
                                      nullptr, nullptr);
}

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
                                      const int *qCuSeqLens) {
    auto input_error = flashAttentionCheckArgs(handle, kCacheDesc, vCacheDesc);
    checkTecoopsStatus(input_error);
    if (handle == nullptr) {
        return TECOOPS_STATUS_NOT_INITIALIZED;
    }

    FlashAttentionArgs args;
    args.spe_num = handle->spe_num;
    args.batch_size = blockTableDesc->dimA[0];
    args.size_per_head = qDataDesc->dimA[2];
    args.local_head_num = qDataDesc->dimA[1];
    args.local_kv_head_num = kCacheDesc->dimA[1];
    args.block_size = kCacheDesc->dimA[2];
    args.block_table_dim = blockTableDesc->dimA[1];
    args.max_q_seq_len = max_seqlen_q;              // useless
    args.max_k_seq_len = max_seqlen_k;
    args.max_block_num = kCacheDesc->dimA[0];

    args.softmax_scale = 1.0 / sqrtf(double(args.size_per_head));
    args.q_seq_lens = q_seq_lens;
    args.kv_seq_lens = kv_seq_lens;

    // Forward cumulative offsets only to prefill. Split-KV decode reads ordinary per-sequence lengths.
    args.q_cu_seqlens = (max_seqlen_q > 1) ? qCuSeqLens : nullptr;

    args.block_table = (int *)blockTable;
    args.q = qData;
    args.key_cache = (void *)kCache;
    args.value_cache = (void *)vCache;
    args.fmha_out = oData;
    args.workspace = workspace;
    args.kv_split = 1;
    args.phase = 0;

    // Validate a pending write before handing it to the device prologue.
    args.rac_pending = 0;
    if (pendingCacheWrite != nullptr) {
        if (!tecoops::interface::fillReshapeAndCacheArgs(
                &args.rac,
                pendingCacheWrite->key, pendingCacheWrite->value,
                pendingCacheWrite->slot_mapping,
                pendingCacheWrite->key_cache, pendingCacheWrite->value_cache,
                pendingCacheWrite->num_tokens, pendingCacheWrite->num_kv_heads,
                pendingCacheWrite->head_size, pendingCacheWrite->num_blocks,
                pendingCacheWrite->block_size)) {
            ERROR("pending reshape_and_cache args are invalid; not fusing\n");
            return TECOOPS_STATUS_BAD_PARAM;
        }
        // The kernel prologue hands this straight to the same device body the
        // standalone ReshapeAndCache kernel runs, with the same core count, so
        // the hybrid K layout the attention reader depends on is produced by
        // identical code either way.
        args.rac_pending = 1;
    }

    FlashAttentionPatchArgs patch_arg;
    patch_arg.rvargs = &args;
    patch_arg.data_type = tecoops::ual::common::UAL_DTYPE_HALF;


    // kv_split partitions the KV sweep across SPEs. Each split produces partial softmax state for the final reduction.
    int kv_split = 1;
    if (max_seqlen_q == 1 && workspace != nullptr && args.block_size > 0) {
        int units = args.batch_size * args.local_head_num;
        int spe = handle->spe_num;
        if (spe > 32) spe = 32;
        if (spe < 1) spe = 1;
        if (units > 0 && units < spe) {
            kv_split = spe / units;
        } else {
            // Use at least two splits when selecting the split-KV path.
            kv_split = 2;
        }
        // The split workspace stride scales with head size.
        int max_blocks = (max_seqlen_k + args.block_size - 1) / args.block_size;
        if (max_blocks < 1) max_blocks = 1;
        if (kv_split > max_blocks) kv_split = max_blocks;
        if (kv_split > 32) kv_split = 32;   // workspace is allocated for 32
        if (kv_split < 1) kv_split = 1;
    }

    if (kv_split > 1) {
        args.kv_split = kv_split;
        // Phase 2 combines the partial and reduction stages within one launch.
        args.phase = 2;
        return flashAttentionLaunch(args, patch_arg, handle);
    }

    return flashAttentionLaunch(args, patch_arg, handle);
}
