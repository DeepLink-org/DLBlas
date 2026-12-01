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
    // 发射成本随 args 字节数线性增长，**但斜率强烈依赖调用线程所在的 NUMA
    // 节点** —— 这是本条早前两个版本互相打架的真正原因。
    //
    // 2026-08-22 用 taskset 逐节点重测 bench/launch_args_probe（本机 4 节点
    // ×32 核，**所有加速卡都在 node 2**）：
    //
    //     绑到 node2（卡所在）  16B 6.9µs   512B 8.5µs   ⇒ 斜率 **0.32µs/100B**
    //     绑到 node0/1/3        16B 12.7~14.3  512B 31.6~35.8 ⇒ 斜率 ~3.9µs/100B
    //
    // 不绑核时读数在两档之间随机跳（5 次里 4 次落慢档）—— 本条早前写的
    // 「每 100B ~3.9µs」是**离节点**测的，而我一度"更正"成 0.40 则是碰巧撞上
    // 了在节点上的那次。两个数都对，只是条件不同。
    //
    // **我们实际运行在 node 2**（算子里的 NUMA 亲和绑定；已用整进程 taskset
    // 对照验证：钉 node2 与不钉的 TPOT 差 0.19~0.45ms，在 0.53ms 噪声内 ⇒
    // 绑定本来就有效）。故适用斜率是 **0.32µs/100B**：
    // 本结构 88B 总共只值 0.28µs，把全部派生字段删掉（-24B）也只省
    // 0.077µs/次 × 24 次/step ≈ **0.0013 分**。不做。
    //
    // 这条 NUMA 依赖同时解释了 NUMA 亲和当初为何值 4ms（36→32ms）：
    // 它把每一次 kernel 发射从 ~13µs 拉到 ~7µs，而每步有 ~120 次发射。
    //
    // 算子入口的分段实测（TECO_OP_PROF，serving 内）：
    //     fa  setup 0.10 + find 0.06 + **launch 11.5** = 11.7µs/次
    //     rac setup 0.04 + find 0.09 + **launch 11.9** = 12.1µs/次
    // ⇒ **发射占 98%，且几乎全是与 args 无关的基础成本。**
    // （in-situ 11.5µs 比独立探针的 7.3µs 高约 4µs，原因未查明，
    //   疑与 TP=4 四进程共享驱动有关；无论如何都不在可改范围。）
    //
    // max_q_seq_len / max_k_seq_len / max_block_num / workspace 四个字段
    // kernel 零读取，已剔除（C API 参数面保持不变）。
    float softmax_scale;
    const int *q_seq_lens;
    const int *kv_seq_lens;
    const int *block_table;
    const void * q;
    void *key_cache;
    void *value_cache;
    void *fmha_out;
} FlashAttentionArgs;

typedef struct FlashAttentionPatchArgs {
    FlashAttentionArgs *rvargs;
    UALDataType data_type;
    bool use_tp4_decode;
} FlashAttentionPatchArgs;

}  // namespace args
}  // namespace ual
}  // namespace tecoops

#endif  // TECO_UAL_ARGS_FLASH_ATTENTION_ARGS_H_
