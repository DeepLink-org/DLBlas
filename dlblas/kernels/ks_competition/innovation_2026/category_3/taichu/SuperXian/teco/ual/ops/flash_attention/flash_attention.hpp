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
        // 算法分支固定（findFlashAttentionBranch 恒返回 0），每次 RUN_OP 都会
        // 新建栈对象并重走 find 链；这里缓存解析结果，热路径上省掉
        // findFlashAttentionBranch 外部函数调用（decode 每层每 step 触发）。
        static PImplType s_algo = nullptr;
        static const char *s_desc = nullptr;
        if (s_algo == nullptr) {
            int index = findFlashAttentionBranch(args);
            if (index == -1) {
                ERROR("flash_attention branch is not exit!");
                return Status::NOT_IMPLEMENTED;
            }
            s_algo = FlashAttentionAlgos[index];
            s_desc = FlashAttentionAlgosDiscription[index];
        }
        setInstance(s_algo, s_desc);
        return Status::SUCCESS;
    }
};

}  // namespace ops
}  // namespace ual
}  // namespace tecoops

#endif  // TECOOPS_UAL_OPS_FLASH_ATTENTION_FLASH_ATTENTION_HPP_
