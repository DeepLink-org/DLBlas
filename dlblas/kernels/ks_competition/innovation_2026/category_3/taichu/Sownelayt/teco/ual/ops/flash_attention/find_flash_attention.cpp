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

// #include "ual/ops/ops_com/discriptor_finder.h"
#include "ual/ops/flash_attention/find_flash_attention.h"
#include "ual/kernel/flash_attention/flash_attention.h"
#include "ual/com/log.h"

namespace tecoops {
namespace ual {
namespace ops {

using tecoops::ual::args::FlashAttentionPatchArgs;


int findFlashAttentionBranch(const FlashAttentionPatchArgs *args) {
    const auto *rvargs = args->rvargs;
    const int paired_q_rows = 128;
    const int q_macros_per_task = 2;
    const int paired_kv_lanes = 2;
    const int min_kv_to_q_ratio = 2;
    int q_macros =
        (rvargs->max_q_seq_len + paired_q_rows - 1) / paired_q_rows;
    int task_count = q_macros / q_macros_per_task
                     * rvargs->local_kv_head_num * paired_kv_lanes;
    bool use_wide_prefill = rvargs->spe_num == 32
                            && rvargs->batch_size == 1
                            && rvargs->local_head_num == 4
                            && rvargs->local_kv_head_num == 2
                            && rvargs->size_per_head == 64
                            && rvargs->max_q_seq_len > 1
                            && rvargs->max_k_seq_len
                               >= min_kv_to_q_ratio
                                  * rvargs->max_q_seq_len
                            && q_macros % q_macros_per_task == 0
                            && task_count >= rvargs->spe_num
                            && task_count % rvargs->spe_num == 0;
    return use_wide_prefill ? 1 : 0;
}

}  // namespace ops
}  // namespace ual
}  // namespace tecoops
