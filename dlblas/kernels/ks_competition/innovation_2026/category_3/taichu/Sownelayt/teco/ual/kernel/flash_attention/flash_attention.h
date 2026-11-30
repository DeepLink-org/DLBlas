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

#ifndef TECO_UAL_KERNEL_FLASH_ATTENTION_FLASH_ATTENTION_H_
#define TECO_UAL_KERNEL_FLASH_ATTENTION_FLASH_ATTENTION_H_

#include "ual/args/flash_attention_args.h"

using tecoops::ual::args::FlashAttentionArgs;

__device__ __attribute__((noinline)) void
flash_attention_gqa_prefill_wide_native(
    FlashAttentionArgs args, int tid);

__device__ __attribute__((noinline)) void
flash_attention_gqa_decode_mixed_native(
    FlashAttentionArgs args, int tid, int k_seq_len,
    int lane_rounds, int long_slot_count, bool use_native_exp);

__global__ void teco_slave_flash_attention_half(FlashAttentionArgs arg);
__global__ void teco_slave_flash_attention_prefill_wide_half(
    FlashAttentionArgs arg);

#endif  // TECO_UAL_KERNEL_FLASH_ATTENTION_FLASH_ATTENTION_H_
