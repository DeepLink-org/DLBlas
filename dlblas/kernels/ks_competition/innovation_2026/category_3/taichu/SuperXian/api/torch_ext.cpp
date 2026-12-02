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

#include <torch/extension.h>
#include <torch_sdaa/sdaa_extension.h>
#include <torch/csrc/autograd/python_variable.h>  // THPVariable_Unpack

#include <c10/sdaa/SDAAStream.h>

#include <unordered_map>
#include <mutex>
#include <vector>

#include "interface/include/tecoops.h"

namespace {

// ─── Per-stream handle 缓存 ───────────────────────────────────────────────────
// 问题：原实现用单个全局 handle，每次函数调用都必须重新 tecoopsSetStream 以确保
// kernel launch 到 torch current stream 上。decode 热路径下 stream 固定不变，
// 这些 SetStream 调用全部冗余（每次 ~5-10µs × 2函数 × 32层 = ~320-640µs/step）。
//
// 方案：为每个 stream 创建一个独立 handle，创建时 SetStream 一次后永不再 Set。
// decode 热路径：map lookup O(1)，零 SetStream，零 Create。
// 正确性保证：handle 与 stream 一一对应，kernel 始终 launch 到正确 stream。
// 多 stream（warmup/prefill/decode 使用不同 stream）自动创建各自的 handle。

static std::unordered_map<sdaaStream_t, tecoopsHandle_t> g_stream_handle_map;
static std::mutex g_map_mutex;

static tecoopsHandle_t getHandleForStream(sdaaStream_t stream) {
    // 快路径：大多数情况 stream 已在 map 中，直接返回
    {
        std::lock_guard<std::mutex> lock(g_map_mutex);
        auto it = g_stream_handle_map.find(stream);
        if (it != g_stream_handle_map.end()) return it->second;
    }
    // 慢路径：首次遇到新 stream，创建 handle 并永久绑定（唯一一次 SetStream）
    tecoopsHandle_t h;
    tecoopsCreate(&h);
    tecoopsSetStream(h, stream);
    {
        std::lock_guard<std::mutex> lock(g_map_mutex);
        // double-check：避免并发重复创建
        auto it = g_stream_handle_map.find(stream);
        if (it != g_stream_handle_map.end()) {
            tecoopsDestroy(h);
            return it->second;
        }
        g_stream_handle_map[stream] = h;
    }
    return h;
}

// 获取当前 torch stream 对应的 handle（热路径入口，decode 下零 SetStream）
static inline tecoopsHandle_t getCurrentHandle() {
    // 无锁快路径：thread_local 缓存上一次的 (stream, handle)——decode 热路径
    // 单线程同 stream 连续调用，直接命中，零 mutex 零 map 查找。
    // 线程切换 stream（warmup/prefill/decode）时比较失败，走慢路径更新缓存。
    static thread_local sdaaStream_t s_cached_stream = nullptr;
    static thread_local tecoopsHandle_t s_cached_handle = nullptr;
    static thread_local bool s_inited = false;   // 区分"未初始化"与"stream==nullptr 已缓存"
    sdaaStream_t stream = c10::sdaa::getCurrentSDAAStream().stream();
    if (s_inited && stream == s_cached_stream) return s_cached_handle;
    tecoopsHandle_t h = getHandleForStream(stream);
    s_cached_stream = stream;
    s_cached_handle = h;
    s_inited = true;
    return h;
}

// ─── FaDescCache：descriptor 句柄 + shape 缓存 ───────────────────────────────
// 问题：flash_attn 每次调用 5 次 tecoopsSetTensorNdDescriptor；decode 热路径
// shape 完全固定，这 5 次 API 调用全部冗余。
//
// 方案：缓存每个 slot 上次 Set 时的 ndim/dtype/dims，shape 不变则跳过 Set。
// decode 热路径：5次 API 调用降为 0；shape 变化时（prefill↔decode 切换）正常更新。

struct FaDescCache {
    tecoopsTensorDescriptor_t desc[5]          = {};
    int    cached_ndim[5]                      = {-1, -1, -1, -1, -1};
    tecoopsDataType_t cached_dtype[5]          = {};
    int    cached_dims[5][TECOOPS_DIM_MAX]     = {};

    ~FaDescCache() {
        for (auto d : desc)
            if (d) tecoopsDestroyTensorDescriptor(d);
    }

    // 仅在 shape/dtype 变化时才调用 SetTensorNdDescriptor，返回句柄
    tecoopsTensorDescriptor_t getAndSet(int idx, tecoopsDataType_t dtype,
                                        int ndim, const int *dims) {
        if (!desc[idx]) {
            tecoopsCreateTensorDescriptor(&desc[idx]);
            cached_ndim[idx] = -1;  // 强制首次 Set
        }
        bool same = (cached_ndim[idx] == ndim && cached_dtype[idx] == dtype);
        if (same) {
            for (int i = 0; i < ndim; i++) {
                if (cached_dims[idx][i] != dims[i]) {
                    same = false;
                    break;
                }
            }
        }
        if (!same) {
            tecoopsSetTensorNdDescriptor(desc[idx], dtype, ndim, dims, nullptr);
            cached_ndim[idx]  = ndim;
            cached_dtype[idx] = dtype;
            for (int i = 0; i < ndim && i < TECOOPS_DIM_MAX; i++)
                cached_dims[idx][i] = dims[i];
        }
        return desc[idx];
    }
};

FaDescCache &faDescCache() {
    static FaDescCache cache;
    return cache;
}

// ─── q_lens device tensor 缓存 ───────────────────────────────────────────────
// decode（max_seqlen_q==1）：q_lens 全 1，仅 batch_size 变化时重建，否则零分配零拷贝。
// prefill：从 cu_seqlens_q 计算后 H2D 拷贝进缓存 buffer（复用已分配空间）。
torch::Tensor &cachedQLens(int batch_size, bool all_ones, const int *lens_host) {
    static torch::Tensor q_lens_dev;
    static int  cached_batch    = -1;
    static bool cached_all_ones = false;

    if (all_ones) {
        if (cached_batch != batch_size || !cached_all_ones) {
            q_lens_dev      = torch::ones({batch_size},
                                torch::dtype(torch::kInt32).device("sdaa"));
            cached_batch    = batch_size;
            cached_all_ones = true;
        }
    } else {
        if (cached_batch != batch_size || cached_all_ones) {
            q_lens_dev      = torch::empty({batch_size},
                                torch::dtype(torch::kInt32).device("sdaa"));
            cached_batch    = batch_size;
            cached_all_ones = false;
        }
        if (lens_host) {
            // tensor() 做深拷贝，避免 from_blob 引用即将析构的栈内存
            q_lens_dev.copy_(torch::tensor(
                torch::ArrayRef<int>(lens_host, batch_size), torch::kInt32));
        }
    }
    return q_lens_dev;
}

}  // namespace

// ─── reshape_and_cache ───────────────────────────────────────────────────────
void reshape_and_cache_torch(
    torch::Tensor key, torch::Tensor value,
    torch::Tensor slot_mapping,
    torch::Tensor key_cache, torch::Tensor value_cache) {

    tecoopsHandle_t handle = getCurrentHandle();  // 已绑定 current stream，无需 SetStream

    tecoopsReshapeAndCache(
        handle,
        key.data_ptr(), value.data_ptr(),
        slot_mapping.data_ptr<int64_t>(),
        key_cache.data_ptr(), value_cache.data_ptr(),
        key.size(0), key.size(1), key.size(2),
        key_cache.size(0), key_cache.size(2));
}

// ─── flash_attn_varlen_func ──────────────────────────────────────────────────
void flash_attn_varlen_func_torch(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    int max_seqlen_q,
    torch::Tensor cu_seqlens_q,
    int max_seqlen_k,
    torch::Tensor cu_seqlens_k,
    torch::Tensor seqused_k,
    double softmax_scale,
    bool causal,
    torch::Tensor window_size,
    torch::Tensor block_table,
    bool return_softmax_lse,
    torch::Tensor out) {

    tecoopsHandle_t handle = getCurrentHandle();  // 已绑定 current stream，无需 SetStream

    int batch_size    = seqused_k.size(0);
    int max_block_num = k.size(0);

    // ── q_lens：decode 全1零分配，prefill 按需 H2D ──────────────────────────
    torch::Tensor &q_lens_dev = [&]() -> torch::Tensor & {
        if (max_seqlen_q == 1) {
            // decode 快路径：全1缓存，零分配零拷贝
            return cachedQLens(batch_size, /*all_ones=*/true, nullptr);
        }
        // prefill：从 cu_seqlens_q 计算 q_len 数组
        // 用栈数组（batch_size ≤ 128 在 vLLM 典型配置下），避免 vector 堆分配
        int ql_host[128];
        auto cu_seqlens_q_cpu = cu_seqlens_q.cpu();
        const int *cu_ptr = cu_seqlens_q_cpu.data_ptr<int>();
        for (int b = 0; b < batch_size && b < 128; b++)
            ql_host[b] = cu_ptr[b + 1] - cu_ptr[b];
        return cachedQLens(batch_size, /*all_ones=*/false, ql_host);
    }();

    // ── out buffer ──────────────────────────────────────────────────────────
    if (!out.defined()) {
        out = torch::empty_like(q);
    } else if (max_seqlen_q > 1) {
        out.zero_();  // prefill 才清零；decode kernel 全覆盖输出
    }

    // ── descriptor：shape 缓存，decode 热路径 5次 API 调用降为 0 ────────────
    tecoopsTensorDescriptor_t blockTableDesc, qDataDesc, kCacheDesc, vCacheDesc, oDataDesc;
    auto make_desc = [&](int idx, tecoopsTensorDescriptor_t &desc,
                         tecoopsDataType_t dtype, torch::Tensor &t) {
        int ndim = t.dim();
        int dims[TECOOPS_DIM_MAX] = {};
        for (int i = 0; i < ndim && i < TECOOPS_DIM_MAX; i++) dims[i] = t.size(i);
        desc = faDescCache().getAndSet(idx, dtype, ndim, dims);
    };
    make_desc(0, blockTableDesc, TECOOPS_DATA_INT32, block_table);
    make_desc(1, qDataDesc,      TECOOPS_DATA_HALF,  q);
    make_desc(2, kCacheDesc,     TECOOPS_DATA_HALF,  k);
    make_desc(3, vCacheDesc,     TECOOPS_DATA_HALF,  v);
    make_desc(4, oDataDesc,      TECOOPS_DATA_HALF,  out);

    tecoopsFlashAttention(handle,
                          max_seqlen_q, max_seqlen_k, max_block_num,
                          (const int*)q_lens_dev.data_ptr(),
                          (const int*)seqused_k.data_ptr(),
                          blockTableDesc, block_table.data_ptr(),
                          qDataDesc,      q.data_ptr(),
                          kCacheDesc,     k.data_ptr(),
                          vCacheDesc,     v.data_ptr(),
                          oDataDesc,      out.data_ptr(),
                          /*workspace=*/nullptr);
}

// ─── 手动 tensor unpack（pybind 自动 cast 的替代）───────────────────────────
// py::object 参数在 pybind11 里零转换（引用透传）；THPVariable_Unpack 直接取
// THPVariable 内部指针（~ns），跳过 pybind11 torch::Tensor caster 的 isinstance/
// dtype 检查链（9 个 tensor 参数每次调用省 ~2-5µs）。
// 前提：调用方（vLLM bridge）固定传入 torch.Tensor——非 Tensor 会 UB，勿滥用。
static inline torch::Tensor unpackTensor(const py::object &o) {
    return THPVariable_Unpack(o.ptr());
}

PYBIND11_MODULE(_torch_ext, m) {
    m.def("reshape_and_cache",
        [](py::object key, py::object value, py::object slot_mapping,
           py::object key_cache, py::object value_cache) {
            reshape_and_cache_torch(unpackTensor(key), unpackTensor(value),
                                    unpackTensor(slot_mapping),
                                    unpackTensor(key_cache), unpackTensor(value_cache));
        },
        "reshape_and_cache (SDAA)");
    m.def("flash_attn_varlen_func",
        [](py::object q, py::object k, py::object v, int64_t max_seqlen_q,
           py::object cu_seqlens_q, int64_t max_seqlen_k, py::object cu_seqlens_k,
           py::object seqused_k, double softmax_scale, bool causal,
           py::object window_size, py::object block_table,
           bool return_softmax_lse, py::object out) {
            flash_attn_varlen_func_torch(
                unpackTensor(q), unpackTensor(k), unpackTensor(v),
                static_cast<int>(max_seqlen_q), unpackTensor(cu_seqlens_q),
                static_cast<int>(max_seqlen_k), unpackTensor(cu_seqlens_k),
                unpackTensor(seqused_k), softmax_scale, causal,
                unpackTensor(window_size), unpackTensor(block_table),
                return_softmax_lse, unpackTensor(out));
        },
        "flash_attn_varlen_func (SDAA)");
}
