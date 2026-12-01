// BSD 3-Clause License Copyright (c) 2024, Tecorigin Co., Ltd. All rights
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
// HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
// LIABILITY,OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
// OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#ifndef TECO_INTERFACE_OPS_FLASH_ATTENTION_INTERNAL_H_
#define TECO_INTERFACE_OPS_FLASH_ATTENTION_INTERNAL_H_

#include "interface/include/tecoops.h"

namespace tecoops {
namespace interface {

tecoopsStatus_t flashAttention(tecoopsHandle_t handle, int max_seqlen_q, int max_seqlen_k,
                               int max_block_num, const int* q_seq_lens, bool q_seq_lens_cumulative,
                               const int* kv_seq_lens,
                               const tecoopsTensorDescriptor_t blockTableDesc,
                               const void* blockTable, const tecoopsTensorDescriptor_t qDataDesc,
                               const void* qData, const tecoopsTensorDescriptor_t kCacheDesc,
                               const void* kCache, const tecoopsTensorDescriptor_t vCacheDesc,
                               const void* vCache, const tecoopsTensorDescriptor_t oDataDesc,
                               void* oData, void* workspace);

}  // namespace interface
}  // namespace tecoops

#endif  // TECO_INTERFACE_OPS_FLASH_ATTENTION_INTERNAL_H_
