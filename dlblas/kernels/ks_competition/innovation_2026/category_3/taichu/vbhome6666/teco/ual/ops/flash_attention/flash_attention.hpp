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

#ifndef TECOOPS_UAL_OPS_FLASH_ATTENTION_FLASH_ATTENTION_HPP_
#define TECOOPS_UAL_OPS_FLASH_ATTENTION_FLASH_ATTENTION_HPP_

#include "ual/ops/base_op.hpp"
#include "ual/com/log.h"
#include "ual/kernel/flash_attention/flash_attention.h"
#include "ual/ops/flash_attention/find_flash_attention.h"

namespace tecoops {
namespace ual {
namespace ops {

using tecoops::ual::args::FlashAttentionArgs;
using tecoops::ual::args::FlashAttentionPatchArgs;
using tecoops::ual::common::Status;

struct FlashAttentionType {
    using ArgsType = FlashAttentionArgs;
    using PatchType = FlashAttentionPatchArgs;
    using RetType = void;
    using PImplType = void (*)(ArgsType);
};

// array of function pointers to different reduce variance operator algorithm
static const FlashAttentionType::PImplType FlashAttentionAlgos[] = {
    /* 00 */
    teco_slave_flash_attention_half,
};

// array of strings describied the names of reduce variance operator algorithm
static const char *FlashAttentionAlgosDiscription[] = {
    /* 00 */
    "teco_slave_flash_attention_half",
};
struct FlashAttentionOp : public BaseOp<FlashAttentionOp, FlashAttentionType> {
 public:
    using ArgsType = typename FlashAttentionType::ArgsType;
    using PatchType = typename FlashAttentionType::PatchType;
    using RetType = typename FlashAttentionType::RetType;
    using PImplType = typename FlashAttentionType::PImplType;

    FlashAttentionOp() = default;
    ~FlashAttentionOp() = default;

    static const char *name() { return "flash_attention"; }

    Status findImpl(const PatchType *args) {
        int index = findFlashAttentionBranch(args);
        if (index == -1) {
            ERROR("flash_attention branch is not exit!");
            return Status::NOT_IMPLEMENTED;
        }
        setInstance(FlashAttentionAlgos[index], FlashAttentionAlgosDiscription[index]);
        return Status::SUCCESS;
    }

    Status run(const ArgsType *args, sdaaStream_t stream_id) {
        bool use_d64_prefill_bn128 =
            args->batch_size == 1 &&
            args->spe_num == 32 &&
            args->local_head_num == 4 &&
            args->local_kv_head_num == 2 &&
            args->size_per_head == 64 &&
            args->block_size == 32 &&
            args->max_q_seq_len >= 2047 &&
            args->max_q_seq_len <= 2048 &&
            args->max_k_seq_len >= args->max_q_seq_len;
        if (use_d64_prefill_bn128) {
            fa_b<<<1, stream_id>>>(*args);
            return Status::SUCCESS;
        }
        bool use_split_kv = args->workspace != nullptr &&
                            args->spe_num >= 32 &&
                            args->batch_size == 1 &&
                            args->max_q_seq_len == 1 &&
                            args->max_k_seq_len >= 4096 &&
                            args->local_head_num == 4 &&
                            args->local_kv_head_num == 2 &&
                            args->size_per_head == 64 &&
                            args->block_size == 32;
        if (use_split_kv) {
            teco_slave_flash_attention_split_kv_stage1_half<<<1, stream_id>>>(*args);
            teco_slave_flash_attention_split_kv_stage2_half<<<1, stream_id>>>(*args);
            return Status::SUCCESS;
        }
        return BaseOp<FlashAttentionOp, FlashAttentionType>::run(args, stream_id);
    }
};

}  // namespace ops
}  // namespace ual
}  // namespace tecoops

#endif  // TECOOPS_UAL_OPS_FLASH_ATTENTION_FLASH_ATTENTION_HPP_
