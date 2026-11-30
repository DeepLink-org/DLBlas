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

#ifndef TORCH_VERSION
#define TORCH_VERSION 21200
#define STAGE291_DEFINED_NUMERIC_TORCH_VERSION
#endif
#include <c10/core/CachingDeviceAllocator.h>
#include <c10/sdaa/caching_allocator.h>
#ifdef STAGE291_DEFINED_NUMERIC_TORCH_VERSION
#undef TORCH_VERSION
#undef STAGE291_DEFINED_NUMERIC_TORCH_VERSION
#endif
#include <ATen/Context.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/stack.h>
#include <c10/core/Storage.h>
#include <c10/sdaa/SDAAStream.h>
#include <glob.h>
#include <sched.h>
#include <sdaa_runtime.h>
#include <torch/extension.h>
#include <torch_sdaa/sdaa_extension.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>

#include <aten/sdaa_functions.h>
#include "interface/include/builtin_type.h"
#include "interface/include/tecoops.h"
#include "interface/ops/flash_attention_internal.h"
#include "interface/ops/reshape_and_cache_internal.h"

static tecoopsHandle_t g_handle = nullptr;

namespace {

std::string readLine(const std::string& path) {
    std::ifstream input(path);
    std::string line;
    std::getline(input, line);
    return line;
}

bool parseCpuList(const std::string& list, cpu_set_t& mask) {
    CPU_ZERO(&mask);
    const char* next = list.c_str();
    while (*next != '\0') {
        char* end;
        int64_t first = std::strtol(next, &end, 10);
        if (end == next || first < 0 || first >= CPU_SETSIZE)
            return false;
        int64_t last = first;
        if (*end == '-') {
            next = end + 1;
            last = std::strtol(next, &end, 10);
            if (end == next || last < first || last >= CPU_SETSIZE)
                return false;
        }
        for (int64_t cpu = first; cpu <= last; ++cpu)
            CPU_SET(cpu, &mask);
        if (*end == '\0')
            return true;
        if (*end != ',')
            return false;
        next = end + 1;
    }
    return false;
}

bool findLocalSdaaCpus(cpu_set_t& mask) {
    glob_t paths {};
    if (glob("/sys/bus/pci/devices/*", 0, nullptr, &paths) != 0)
        return false;
    std::string local_cpus;
    for (size_t index = 0; index < paths.gl_pathc; ++index) {
        std::string device_path = paths.gl_pathv[index];
        if (readLine(device_path + "/vendor") != "0x2006" ||
            readLine(device_path + "/class") != "0x120000")
            continue;
        std::string current = readLine(device_path + "/local_cpulist");
        if (current.empty() || (!local_cpus.empty() && current != local_cpus)) {
            globfree(&paths);
            return false;
        }
        local_cpus = current;
    }
    globfree(&paths);
    return !local_cpus.empty() && parseCpuList(local_cpus, mask);
}

void bindToLocalSdaaCpus() {
    // Place model workers near SDAA devices before model memory is first-touched.
    cpu_set_t target;
    cpu_set_t allowed;
    cpu_set_t selected;
    if (!findLocalSdaaCpus(target) || sched_getaffinity(0, sizeof(allowed), &allowed) != 0)
        return;
    CPU_ZERO(&selected);
    bool has_cpu = false;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &target) && CPU_ISSET(cpu, &allowed)) {
            CPU_SET(cpu, &selected);
            has_cpu = true;
        }
    }
    if (has_cpu)
        sched_setaffinity(0, sizeof(selected), &selected);
}

constexpr size_t kWindowCopySize = 2 * sizeof(int32_t);
constexpr size_t kWindowStagingSlabSize = 16 * 1024 * 1024;
constexpr size_t kWindowDeviceSliceStride = 512;
constexpr size_t kWindowDeviceSliceCapacity = 512 * 1024;
constexpr size_t kWindowDeviceSlabSize = kWindowDeviceSliceStride * kWindowDeviceSliceCapacity;
constexpr int kWindowMaxDevices = 64;

struct WindowStagingState {
    std::mutex init_mutex;
    c10::DataPtr slab;
    void* base = nullptr;
    bool initialized = false;
    bool available = false;
    std::atomic<size_t> next_offset {0};
};

WindowStagingState& windowStagingState() {
    // The slab and every issued slice remain alive until worker exit. This makes
    // the asynchronous H2D independent of the temporary source tensor lifetime.
    static auto* state = new WindowStagingState();
    return *state;
}

struct WindowDeviceSlabState {
    std::mutex init_mutex;
    c10::DataPtr slab;
    void* base = nullptr;
    void* native_context = nullptr;
    c10::Allocator* allocator = nullptr;
    c10::DispatchKeySet key_set;
    sdaaStream_t initialized_stream = nullptr;
    std::atomic<size_t> next_slice {0};
    std::atomic<bool> initialized {false};
    std::atomic<bool> available {false};
};

std::array<WindowDeviceSlabState, kWindowMaxDevices>& windowDeviceSlabs() {
    // Process-lifetime by design: each returned Storage owns a distinct,
    // non-overlapping slice, and no slice is ever reissued.
    static auto* states = new std::array<WindowDeviceSlabState, kWindowMaxDevices>();
    return *states;
}

namespace window_sdaa_allocator = c10::sdaa::SDAACachingAllocator;

thread_local bool window_copy_armed = false;
thread_local int window_copy_device = -1;

void redispatchToCopy(const c10::OperatorHandle& op, c10::DispatchKeySet dispatch_keys,
                      torch::jit::Stack* stack) {
    auto remaining = dispatch_keys & c10::DispatchKeySet(c10::DispatchKeySet::FULL_AFTER,
                                                         c10::DispatchKey::PrivateUse1);
    op.redispatchBoxed(remaining, stack);
}

bool initializeWindowStaging() {
    auto& state = windowStagingState();
    std::lock_guard<std::mutex> guard(state.init_mutex);
    if (state.initialized)
        return state.available;

    state.initialized = true;
    try {
        auto* pinned = at::globalContext().getPinnedMemoryAllocator(c10::DeviceType::PrivateUse1);
        state.slab = pinned->allocate(kWindowStagingSlabSize);
        state.base = state.slab.get();
        state.available = state.base != nullptr;
    } catch (...) {
        state.available = false;
    }
    return state.available;
}

void* acquireWindowStagingSlice() {
    auto& state = windowStagingState();
    if (!state.available)
        return nullptr;

    size_t offset = state.next_offset.fetch_add(kWindowCopySize, std::memory_order_relaxed);
    if (offset > kWindowStagingSlabSize - kWindowCopySize)
        return nullptr;
    return static_cast<unsigned char*>(state.base) + offset;
}

bool initializeWindowDeviceSlab(int device) {
    if (device < 0 || device >= kWindowMaxDevices)
        return false;
    auto& state = windowDeviceSlabs()[device];
    if (state.initialized.load(std::memory_order_acquire))
        return state.available.load(std::memory_order_acquire);

    std::lock_guard<std::mutex> guard(state.init_mutex);
    if (state.initialized.load(std::memory_order_relaxed))
        return state.available.load(std::memory_order_relaxed);

    bool available = false;
    try {
        auto* allocator = window_sdaa_allocator::get();
        auto prototype = at::empty({0}, at::TensorOptions().dtype(at::kInt).device(
                                            c10::Device(c10::kPrivateUse1, device)));
        auto slab =
            allocator == nullptr ? c10::DataPtr() : allocator->allocate(kWindowDeviceSlabSize);
        auto stream = c10::sdaa::getCurrentSDAAStream(device).stream();
        available = slab && slab.device().type() == c10::DeviceType::PrivateUse1 &&
                    slab.device().index() == device && slab.get_context() != nullptr &&
                    sdaaMemsetAsync(slab.get(), 0xff, kWindowDeviceSlabSize, stream) == sdaaSuccess;
        if (available) {
            state.base = slab.get();
            state.native_context = slab.get_context();
            state.allocator = allocator;
            state.key_set = prototype.key_set();
            state.initialized_stream = stream;
            state.slab = std::move(slab);
        }
    } catch (...) {
        available = false;
    }
    state.available.store(available, std::memory_order_release);
    state.initialized.store(true, std::memory_order_release);
    return available;
}

void releaseWindowDeviceSlice(void*) {
    // The parent slab remains owned until process exit. Individual monotonic
    // slices intentionally have no release action and are never reissued.
}

at::Tensor acquireWindowDeviceTensor(int device) {
    if (device < 0 || device >= kWindowMaxDevices)
        return {};
    auto& state = windowDeviceSlabs()[device];
    if (!state.available.load(std::memory_order_acquire))
        return {};
    auto current_stream = c10::sdaa::getCurrentSDAAStream(device).stream();
    if (current_stream != state.initialized_stream)
        return {};

    size_t slice = state.next_slice.fetch_add(1, std::memory_order_relaxed);
    if (slice >= kWindowDeviceSliceCapacity)
        return {};
    auto* data = static_cast<unsigned char*>(state.base) + slice * kWindowDeviceSliceStride;
    c10::DataPtr data_ptr(data, state.native_context, releaseWindowDeviceSlice,
                          state.slab.device());
    c10::Storage storage(c10::Storage::use_byte_size_t(), kWindowCopySize, std::move(data_ptr),
                         state.allocator, true);
    auto result = at::detail::make_tensor<c10::TensorImpl>(std::move(storage), state.key_set,
                                                           caffe2::TypeMeta::Make<int32_t>());
    result.unsafeGetTensorImpl()->set_sizes_contiguous({2});
    return result;
}

void prepareWindowDeviceSlab(int device) {
    initializeWindowDeviceSlab(device);
}

void armWindowCopy(int device) {
    if (!windowStagingState().initialized && !initializeWindowStaging())
        return;
    if (!initializeWindowDeviceSlab(device))
        return;
    window_copy_device = device;
    window_copy_armed = true;
}

void disarmWindowCopy() {
    window_copy_armed = false;
    window_copy_device = -1;
}

at::Tensor& targetWindowCopy(at::Tensor& self, const at::Tensor& src, bool non_blocking) {
    if (!window_copy_armed)
        return at::sdaa::copy_(self, src, non_blocking);
    disarmWindowCopy();

    bool exact_window =
        src.device().is_cpu() && self.device().type() == c10::DeviceType::PrivateUse1 &&
        src.scalar_type() == at::kInt && self.scalar_type() == at::kInt && src.numel() == 2 &&
        self.numel() == 2 && src.is_contiguous() && self.is_contiguous();
    if (!exact_window)
        return at::sdaa::copy_(self, src, non_blocking);

    void* staging = acquireWindowStagingSlice();
    if (staging == nullptr)
        return at::sdaa::copy_(self, src, non_blocking);

    std::memcpy(staging, src.data_ptr(), kWindowCopySize);
    auto stream = c10::sdaa::getCurrentSDAAStream(self.get_device()).stream();
    auto status =
        sdaaMemcpyAsync(self.data_ptr(), staging, kWindowCopySize, sdaaMemcpyHostToDevice, stream);
    TORCH_CHECK(status == sdaaSuccess, "target window async copy failed with status ",
                static_cast<int>(status));
    return self;
}

void monotonicTargetWindowToCopy(const c10::OperatorHandle& op, c10::DispatchKeySet dispatch_keys,
                                 torch::jit::Stack* stack) {
    constexpr size_t kArgumentCount = 7;
    if (!window_copy_armed) {
        redispatchToCopy(op, dispatch_keys, stack);
        return;
    }
    int armed_device = window_copy_device;
    disarmWindowCopy();

    const auto& source_value = torch::jit::peek(stack, 0, kArgumentCount);
    const auto& dtype_value = torch::jit::peek(stack, 1, kArgumentCount);
    const auto& layout_value = torch::jit::peek(stack, 2, kArgumentCount);
    const auto& device_value = torch::jit::peek(stack, 3, kArgumentCount);
    const auto& pin_memory_value = torch::jit::peek(stack, 4, kArgumentCount);
    const auto& non_blocking_value = torch::jit::peek(stack, 5, kArgumentCount);
    const auto& memory_format_value = torch::jit::peek(stack, 6, kArgumentCount);

    bool exact_dtype = !dtype_value.isNone() && dtype_value.toScalarType() == at::kInt;
    bool exact_options = exact_dtype && layout_value.isNone() && !device_value.isNone() &&
                         device_value.toDevice().type() == c10::DeviceType::PrivateUse1 &&
                         device_value.toDevice().index() == armed_device &&
                         pin_memory_value.isNone() && !non_blocking_value.toBool() &&
                         memory_format_value.isNone();
    if (!source_value.isTensor() || !exact_options) {
        redispatchToCopy(op, dispatch_keys, stack);
        return;
    }

    const at::Tensor& source = source_value.toTensor();
    bool exact_window = source.device().is_cpu() && source.scalar_type() == at::kInt &&
                        source.dim() == 1 && source.size(0) == 2 && source.is_contiguous() &&
                        !source.requires_grad();
    if (!exact_window) {
        redispatchToCopy(op, dispatch_keys, stack);
        return;
    }
    const auto* window = source.const_data_ptr<int32_t>();
    if (window[0] != -1 || window[1] != -1) {
        redispatchToCopy(op, dispatch_keys, stack);
        return;
    }

    auto result = acquireWindowDeviceTensor(armed_device);
    if (!result.defined()) {
        redispatchToCopy(op, dispatch_keys, stack);
        return;
    }
    torch::jit::drop(stack, kArgumentCount);
    stack->emplace_back(std::move(result));
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("_to_copy", torch::CppFunction::makeFromBoxedFunction<&monotonicTargetWindowToCopy>());
    m.impl("copy_", TORCH_FN(targetWindowCopy));
}

static tecoopsHandle_t getGlobalHandle() {
    if (g_handle == nullptr) {
        tecoopsCreate(&g_handle);
    }
    return g_handle;
}

void flatten_rays_torch(torch::Tensor rays, uint32_t N, uint32_t M, torch::Tensor res) {
    tecoopsHandle_t handle = getGlobalHandle();
    tecoopsFlattenRays(handle,
                       rays.data_ptr<int>(),
                       N, M,
                       res.data_ptr<int>(),
                       TECOOPS_ALGO_0);
}

void morton3D_invert_torch(torch::Tensor indices, uint32_t N, torch::Tensor coords) {
    tecoopsHandle_t handle = getGlobalHandle();
    tecoopsMorton3DInvert(handle,
                          indices.data_ptr<int>(),
                          N,
                          coords.data_ptr<int>());
}

void reshape_and_cache_torch(
    torch::Tensor key, torch::Tensor value,
    torch::Tensor slot_mapping,
    torch::Tensor key_cache, torch::Tensor value_cache) {
    tecoopsHandle_t handle = getGlobalHandle();
    TORCH_CHECK(key.dim() == 3 && value.dim() == 3, "key and value must be 3D tensors");
    TORCH_CHECK(key.sizes() == value.sizes(), "key and value must have identical shapes");
    TORCH_CHECK(key.scalar_type() == torch::kFloat16 && value.scalar_type() == torch::kFloat16,
                "key and value must use float16");
    TORCH_CHECK(key.stride(2) == 1 && value.stride(2) == 1,
                "key and value head dimensions must be contiguous");
    int num_tokens = key.size(0);
    int num_kv_heads = key.size(1);
    int head_size = key.size(2);
    int num_blocks = key_cache.size(0);
    int block_size = key_cache.size(2);
    TORCH_CHECK(key.stride(1) == head_size && value.stride(1) == head_size,
                "key and value heads must be contiguous");
    TORCH_CHECK(key_cache.is_contiguous() && value_cache.is_contiguous(),
                "key and value caches must be contiguous");

    constexpr int kHalfSize = 2;
    int64_t key_stride = key.stride(0) * kHalfSize;
    int64_t value_stride = value.stride(0) * kHalfSize;
    TORCH_CHECK(key_stride <= std::numeric_limits<int>::max() &&
                    value_stride <= std::numeric_limits<int>::max(),
                "key or value token stride exceeds the supported range");

    auto status = tecoops::interface::reshapeAndCache(
        handle, key.data_ptr(), value.data_ptr(), slot_mapping.data_ptr<int64_t>(),
        key_cache.data_ptr(), value_cache.data_ptr(), num_tokens, num_kv_heads, head_size,
        num_blocks, block_size, static_cast<int>(key_stride), static_cast<int>(value_stride));
    TORCH_CHECK(status == TECOOPS_STATUS_SUCCESS, "reshape_and_cache failed with status ",
                static_cast<int>(status));
    if (head_size == 64 && block_size == 32) {
        prepareWindowDeviceSlab(key.get_device());
        if (num_tokens == 1)
            armWindowCopy(key.get_device());
    }
}

void rms_norm_torch(
    torch::Tensor input, torch::Tensor weight,
    c10::optional<torch::Tensor> residual,
    torch::Tensor output, c10::optional<torch::Tensor> residual_out,
    double eps) {
    tecoopsHandle_t handle = getGlobalHandle();
    int num_tokens = input.size(0);
    int hidden_size = input.size(1);

    const void *residual_ptr = residual.has_value() ? residual.value().data_ptr() : nullptr;
    void *res_out_ptr = residual_out.has_value() ? residual_out.value().data_ptr() : nullptr;

    tecoopsRmsNorm(handle,
                   input.data_ptr(), weight.data_ptr(),
                   residual_ptr, output.data_ptr(), res_out_ptr,
                   num_tokens, hidden_size, static_cast<float>(eps));
}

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
    disarmWindowCopy();
    int batch_size = block_table.size(0);
    int max_block_num = k.size(0);

    TORCH_CHECK(cu_seqlens_q.numel() == batch_size + 1,
                "cu_seqlens_q must contain batch_size + 1 elements");
    bool q_seq_lens_cumulative = cu_seqlens_q.is_contiguous();
    torch::Tensor q_lens;
    const int* q_seq_lens;
    if (q_seq_lens_cumulative) {
        q_seq_lens = cu_seqlens_q.data_ptr<int>();
    } else {
        q_lens = cu_seqlens_q.slice(0, 1, batch_size + 1) - cu_seqlens_q.slice(0, 0, batch_size);
        q_seq_lens = q_lens.data_ptr<int>();
    }

    if (!out.defined()) {
        out = torch::empty_like(q);
    }

    tecoopsHandle_t handle = getGlobalHandle();
    torch::Tensor workspace;
    thread_local torch::Tensor workspace_cache;
    if (max_seqlen_q == 1) {
        int batch_head_num = batch_size * q.size(1);
        bool gqa2_decode_bn64 = q.size(2) == 64 && k.size(2) == 32 && q.size(1) == 2 * k.size(1);
        int split_task_num = gqa2_decode_bn64 ? batch_size * k.size(1) : batch_head_num;
        int split_count =
            std::min((max_seqlen_k + 31) / 32, std::max(1, handle->spe_num / split_task_num));
        if (split_count > 1) {
            int64_t workspace_elements =
                static_cast<int64_t>(batch_head_num) * split_count * (q.size(2) + 2);
            if (!workspace_cache.defined() || workspace_cache.device() != q.device() ||
                workspace_cache.numel() < workspace_elements) {
                workspace_cache =
                    torch::empty({workspace_elements}, q.options().dtype(torch::kFloat32));
            }
            workspace = workspace_cache;
        }
    }

    tecoopsTensorStruct blockTableDescStorage, qDataDescStorage, kCacheDescStorage;
    tecoopsTensorStruct vCacheDescStorage, oDataDescStorage;
    tecoopsTensorDescriptor_t blockTableDesc = &blockTableDescStorage;
    tecoopsTensorDescriptor_t qDataDesc = &qDataDescStorage;
    tecoopsTensorDescriptor_t kCacheDesc = &kCacheDescStorage;
    tecoopsTensorDescriptor_t vCacheDesc = &vCacheDescStorage;
    tecoopsTensorDescriptor_t oDataDesc = &oDataDescStorage;
    auto make_desc = [&](tecoopsTensorDescriptor_t& desc, tecoopsDataType_t dtype,
                         torch::Tensor& t) {
        int ndim = t.dim();
        int dims[TECOOPS_DIM_MAX];
        for (int i = 0; i < ndim; i++)
            dims[i] = t.size(i);
        tecoopsSetTensorNdDescriptor(desc, dtype, ndim, dims, nullptr);
    };
    make_desc(blockTableDesc, TECOOPS_DATA_INT32, block_table);
    make_desc(qDataDesc, TECOOPS_DATA_HALF, q);
    make_desc(kCacheDesc, TECOOPS_DATA_HALF, k);
    make_desc(vCacheDesc, TECOOPS_DATA_HALF, v);
    make_desc(oDataDesc, TECOOPS_DATA_HALF, out);

    tecoops::interface::flashAttention(
        handle, max_seqlen_q, max_seqlen_k, max_block_num, q_seq_lens, q_seq_lens_cumulative,
        seqused_k.data_ptr<int>(), blockTableDesc, block_table.data_ptr(), qDataDesc, q.data_ptr(),
        kCacheDesc, k.data_ptr(), vCacheDesc, v.data_ptr(), oDataDesc, out.data_ptr(),
        workspace.defined() ? workspace.data_ptr() : nullptr);
}

void causal_conv1d_fn_torch(
    torch::Tensor out,          // [dim, totalSeqLen]  (modified in-place)
    torch::Tensor conv_states,  // [num_entries, convStateLen, dim]  (modified in-place)
    torch::Tensor x,            // [dim, totalSeqLen]
    torch::Tensor weight,       // [width, dim]
    torch::Tensor query_start_loc,  // [batch+1] int32
    torch::Tensor cache_indices,    // [batch] int32
    torch::Tensor has_initial_state, // [batch] int8
    int64_t pad_slot_id) {
    tecoopsHandle_t handle = getGlobalHandle();

    int dim = x.size(0);
    int totalSeqLen = x.size(1);
    int batch = query_start_loc.size(0) - 1;
    int width = weight.size(0);
    int convStateStride = conv_states.stride(0);
    int xSeqStride = dim;
    int outSeqStride = dim;

    // C API expects [totalSeqLen, dim]; torch passes [dim, totalSeqLen]
    auto x_t = x.t().contiguous();
    auto out_t = out.t().contiguous();

    tecoopsCausalConv1d(
        handle,
        batch, totalSeqLen, dim, width,
        convStateStride, xSeqStride, outSeqStride,
        pad_slot_id,
        /*api_mode=*/0, /*actMode=*/0,
        x_t.data_ptr(),
        conv_states.data_ptr(),
        weight.data_ptr(),
        out_t.data_ptr(),
        query_start_loc.data_ptr<int>(),
        cache_indices.data_ptr<int>(),
        has_initial_state.data_ptr<int8_t>());

    // Copy result from [totalSeqLen, dim] back to original out [dim, totalSeqLen]
    out.copy_(out_t.t());
}

PYBIND11_MODULE(_torch_ext, m) {
    bindToLocalSdaaCpus();
    m.def("flatten_rays", &flatten_rays_torch, "flatten_rays (SDAA)");
    m.def("morton3D_invert", &morton3D_invert_torch, "morton3D_invert (SDAA)");
    m.def("reshape_and_cache", &reshape_and_cache_torch, "reshape_and_cache (SDAA)");
    m.def("rms_norm", &rms_norm_torch, "rms_norm (SDAA)");
    m.def("flash_attn_varlen_func", &flash_attn_varlen_func_torch, "flash_attn_varlen_func (SDAA)");
    m.def("causal_conv1d_fn_torch", &causal_conv1d_fn_torch, "causal_conv1d_fn_torch (SDAA)");
}
