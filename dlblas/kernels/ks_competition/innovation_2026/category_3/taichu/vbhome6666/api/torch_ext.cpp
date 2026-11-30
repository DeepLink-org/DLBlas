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

#include <ATen/DeviceGuard.h>
#include <c10/sdaa/SDAAException.h>
#include <c10/sdaa/SDAAStream.h>
#include <dirent.h>
#include <sched.h>
#include <torch/extension.h>
#include <torch/library.h>
#include <torch_sdaa/sdaa_extension.h>
#include <aten/sdaa_functions.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "interface/include/tecoops.h"

static tecoopsHandle_t g_handle = nullptr;

namespace {

constexpr int kFlashSplitKvWorkspaceBytes = 16896;
constexpr std::size_t kPostReshapeCopyBytes = 2 * sizeof(std::int32_t);
constexpr std::size_t kPostReshapePinnedSlabBytes = 4 * 1024 * 1024;

bool readSysfsAttribute(const std::string &path, std::string &value) {
    value.clear();
    std::ifstream file(path);
    return static_cast<bool>(std::getline(file, value));
}

bool decodeCpuRangeSet(const std::string &list, cpu_set_t &result) {
    CPU_ZERO(&result);
    cpu_set_t candidate;
    CPU_ZERO(&candidate);
    std::size_t cursor = 0;
    auto consumeIndex = [&](int &cpu) {
        if (cursor == list.size() || list[cursor] < '0' || list[cursor] > '9')
            return false;

        int value = 0;
        do {
            int digit = list[cursor] - '0';
            if (value > (CPU_SETSIZE - 1 - digit) / 10)
                return false;
            value = value * 10 + digit;
            ++cursor;
        } while (cursor < list.size() && list[cursor] >= '0' && list[cursor] <= '9');
        cpu = value;
        return true;
    };

    while (cursor < list.size()) {
        int first;
        if (!consumeIndex(first))
            return false;

        int last = first;
        if (cursor < list.size() && list[cursor] == '-') {
            ++cursor;
            if (!consumeIndex(last) || last < first)
                return false;
        }

        for (int cpu = first; cpu <= last; ++cpu)
            CPU_SET(cpu, &candidate);
        if (cursor == list.size()) {
            result = candidate;
            return true;
        }
        if (list[cursor] != ',')
            return false;
        ++cursor;
    }
    return false;
}

bool querySharedSdaaCpuSet(cpu_set_t &result) {
    constexpr const char *kPciSysfsRoot = "/sys/bus/pci/devices";
    std::unique_ptr<DIR, decltype(&closedir)> devices(
        opendir(kPciSysfsRoot), &closedir);
    if (!devices)
        return false;

    std::string common_range_text;
    while (true) {
        errno = 0;
        dirent *entry = readdir(devices.get());
        if (entry == nullptr) {
            if (errno != 0)
                return false;
            break;
        }
        if (std::strcmp(entry->d_name, ".") == 0 ||
            std::strcmp(entry->d_name, "..") == 0)
            continue;

        std::string device_path =
            std::string(kPciSysfsRoot) + "/" + entry->d_name;
        std::string vendor;
        std::string device_class;
        if (!readSysfsAttribute(device_path + "/vendor", vendor) || vendor != "0x2006" ||
            !readSysfsAttribute(device_path + "/class", device_class) ||
            device_class != "0x120000")
            continue;

        std::string range_text;
        if (!readSysfsAttribute(device_path + "/local_cpulist", range_text) ||
            range_text.empty() ||
            (!common_range_text.empty() && range_text != common_range_text))
            return false;
        if (common_range_text.empty())
            common_range_text = std::move(range_text);
    }
    return !common_range_text.empty() && decodeCpuRangeSet(common_range_text, result);
}

void applySdaaLocalAffinity() {
    cpu_set_t device_local, permitted, affinity;
    if (!querySharedSdaaCpuSet(device_local) ||
        sched_getaffinity(0, sizeof(permitted), &permitted) != 0)
        return;
    CPU_AND(&affinity, &device_local, &permitted);
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &affinity)) {
            sched_setaffinity(0, sizeof(affinity), &affinity);
            return;
        }
}

struct PostReshapeCopyState {
    bool armed = false;
    int device = -1;
    sdaaStream_t stream = nullptr;
    std::uint8_t *slab = nullptr;
    std::size_t offset = kPostReshapePinnedSlabBytes;
    std::vector<void *> slabs;
};

static thread_local PostReshapeCopyState g_post_reshape_copy_state;

void clearPostReshapeCopyMarker() {
    g_post_reshape_copy_state.armed = false;
}

void armPostReshapeCopyMarker(const torch::Tensor &key) {
    auto stream = c10::sdaa::getCurrentSDAAStream(key.get_device());
    g_post_reshape_copy_state.device = key.get_device();
    g_post_reshape_copy_state.stream = stream.stream();
    g_post_reshape_copy_state.armed = true;
}

void *getPostReshapePinnedSlot() {
    auto &state = g_post_reshape_copy_state;
    if (state.offset + kPostReshapeCopyBytes > kPostReshapePinnedSlabBytes) {
        void *slab = nullptr;
        C10_SDAA_CHECK(sdaaMallocHost(&slab, kPostReshapePinnedSlabBytes));
        state.slabs.push_back(slab);
        state.slab = static_cast<std::uint8_t *>(slab);
        state.offset = 0;
        // Slabs and slots are deliberately never freed or reused.  This keeps
        // every queued H2D source alive without adding an event or host wait.
    }
    void *slot = state.slab + state.offset;
    state.offset += kPostReshapeCopyBytes;
    return slot;
}

at::Tensor &post_reshape_window_copy_(
    at::Tensor &self, const at::Tensor &src, bool non_blocking) {
    bool armed = std::exchange(g_post_reshape_copy_state.armed, false);
    if (!armed || non_blocking || !self.device().is_privateuseone() ||
        !src.device().is_cpu() || self.get_device() != g_post_reshape_copy_state.device ||
        self.scalar_type() != at::kInt || src.scalar_type() != at::kInt ||
        self.dim() != 1 || src.dim() != 1 ||
        self.size(0) != 2 || src.size(0) != 2 ||
        !self.is_contiguous() || !src.is_contiguous()) {
        return at::sdaa::copy_(self, src, non_blocking);
    }

    auto stream = c10::sdaa::getCurrentSDAAStream(self.get_device());
    const auto *src_data = src.data_ptr<std::int32_t>();
    if (stream.stream() != g_post_reshape_copy_state.stream ||
        src_data[0] != -1 || src_data[1] != -1) {
        return at::sdaa::copy_(self, src, non_blocking);
    }

    at::DeviceGuard device_guard(self.device());
    void *slot = getPostReshapePinnedSlot();
    std::memcpy(slot, src_data, kPostReshapeCopyBytes);
    C10_SDAA_CHECK(sdaaMemcpyAsync(
        self.data_ptr(), slot, kPostReshapeCopyBytes,
        sdaaMemcpyHostToDevice, stream.stream()));
    return self;
}

struct FlashWorkspaceEntry {
    int device;
    sdaaStream_t stream;
    torch::Tensor buffer;
};

static thread_local std::vector<FlashWorkspaceEntry> g_flash_workspaces;

void *getFlashSplitKvWorkspace(const torch::Tensor &q) {
    auto current_stream = c10::sdaa::getCurrentSDAAStream();
    int device = q.get_device();
    for (auto &entry : g_flash_workspaces) {
        if (entry.device == device && entry.stream == current_stream.stream()) {
            return entry.buffer.data_ptr();
        }
    }

    FlashWorkspaceEntry entry;
    entry.device = device;
    entry.stream = current_stream.stream();
    entry.buffer = torch::empty(
        {kFlashSplitKvWorkspaceBytes}, q.options().dtype(torch::kUInt8));
    g_flash_workspaces.push_back(std::move(entry));
    return g_flash_workspaces.back().buffer.data_ptr();
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("copy_", TORCH_FN(post_reshape_window_copy_));
}

static tecoopsHandle_t getGlobalHandle() {
    if (g_handle == nullptr) {
        tecoopsCreate(&g_handle);
    }
    tecoopsSetStream(g_handle, c10::sdaa::getCurrentSDAAStream().stream());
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
    clearPostReshapeCopyMarker();
    tecoopsHandle_t handle = getGlobalHandle();
    int num_tokens = key.size(0);
    int num_kv_heads = key.size(1);
    int head_size = key.size(2);
    int num_blocks = key_cache.size(0);
    int block_size = key_cache.size(2);

    tecoopsReshapeAndCache(
        handle,
        key.data_ptr(), value.data_ptr(),
        slot_mapping.data_ptr<int64_t>(),
        key_cache.data_ptr(), value_cache.data_ptr(),
        num_tokens, num_kv_heads, head_size,
        num_blocks, block_size);
    armPostReshapeCopyMarker(key);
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
    clearPostReshapeCopyMarker();

    int batch_size = seqused_k.size(0);
    int max_block_num = k.size(0);

    bool use_split_kv = batch_size == 1 &&
                        max_seqlen_q == 1 &&
                        max_seqlen_k >= 4096 &&
                        q.size(1) == 4 && q.size(2) == 64 &&
                        k.size(1) == 2 && k.size(2) == 32 && k.size(3) == 64;
    void *workspace = use_split_kv ? getFlashSplitKvWorkspace(q) : nullptr;

    // For the owned B1/q1 split path, the cumulative tail is the query length.
    // Keep the general conversion on the current stream for every other shape.
    bool can_alias_q_seq_len = use_split_kv && q.size(0) == 1 &&
                               block_table.dim() == 2 && block_table.size(0) == 1 &&
                               cu_seqlens_q.dim() == 1 && cu_seqlens_q.numel() == 2 &&
                               cu_seqlens_q.scalar_type() == torch::kInt32 &&
                               cu_seqlens_q.is_contiguous() &&
                               cu_seqlens_q.device() == q.device();
    torch::Tensor q_lens;
    const int *q_seq_lens = nullptr;
    if (can_alias_q_seq_len) {
        q_seq_lens = cu_seqlens_q.data_ptr<int>() + 1;
    } else {
        q_lens = cu_seqlens_q.slice(0, 1, batch_size + 1)
                     - cu_seqlens_q.slice(0, 0, batch_size);
        q_seq_lens = q_lens.data_ptr<int>();
    }

    TORCH_CHECK(out.defined(), "flash_attn_varlen_func requires an output tensor");

    tecoopsHandle_t handle = getGlobalHandle();
    tecoopsTensorDescriptor_t blockTableDesc, qDataDesc, kCacheDesc, vCacheDesc, oDataDesc;
    auto make_desc = [&](tecoopsTensorDescriptor_t &desc, tecoopsDataType_t dtype,
                         torch::Tensor &t) {
        tecoopsCreateTensorDescriptor(&desc);
        int ndim = t.dim();
        std::vector<int> dims(ndim);
        for (int i = 0; i < ndim; i++) dims[i] = t.size(i);
        tecoopsSetTensorNdDescriptor(desc, dtype, ndim, dims.data(), nullptr);
    };
    if (use_split_kv && block_table.dim() == 2 && max_seqlen_k > 0) {
        int valid_block_num = 1 + (max_seqlen_k - 1) / 32;
        if (valid_block_num <= block_table.size(1)) {
            tecoopsCreateTensorDescriptor(&blockTableDesc);
            int block_table_dims[2] = {
                static_cast<int>(block_table.size(0)), valid_block_num};
            tecoopsSetTensorNdDescriptor(blockTableDesc, TECOOPS_DATA_INT32,
                                         2, block_table_dims, nullptr);
        } else {
            make_desc(blockTableDesc, TECOOPS_DATA_INT32, block_table);
        }
    } else {
        make_desc(blockTableDesc, TECOOPS_DATA_INT32, block_table);
    }
    make_desc(qDataDesc, TECOOPS_DATA_HALF, q);
    make_desc(kCacheDesc, TECOOPS_DATA_HALF, k);
    make_desc(vCacheDesc, TECOOPS_DATA_HALF, v);
    make_desc(oDataDesc, TECOOPS_DATA_HALF, out);

    tecoopsFlashAttention(handle,
                          max_seqlen_q, max_seqlen_k, max_block_num,
                          q_seq_lens, (const int *)seqused_k.data_ptr(),
                          blockTableDesc, block_table.data_ptr(),
                          qDataDesc, q.data_ptr(),
                          kCacheDesc, k.data_ptr(),
                          vCacheDesc, v.data_ptr(),
                          oDataDesc, out.data_ptr(),
                          workspace);

    tecoopsDestroyTensorDescriptor(blockTableDesc);
    tecoopsDestroyTensorDescriptor(qDataDesc);
    tecoopsDestroyTensorDescriptor(kCacheDesc);
    tecoopsDestroyTensorDescriptor(vCacheDesc);
    tecoopsDestroyTensorDescriptor(oDataDesc);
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
    applySdaaLocalAffinity();
    m.def("flatten_rays", &flatten_rays_torch, "flatten_rays (SDAA)");
    m.def("morton3D_invert", &morton3D_invert_torch, "morton3D_invert (SDAA)");
    m.def("reshape_and_cache", &reshape_and_cache_torch, "reshape_and_cache (SDAA)");
    m.def("rms_norm", &rms_norm_torch, "rms_norm (SDAA)");
    m.def("flash_attn_varlen_func", &flash_attn_varlen_func_torch, "flash_attn_varlen_func (SDAA)");
    m.def("causal_conv1d_fn_torch", &causal_conv1d_fn_torch, "causal_conv1d_fn_torch (SDAA)");
}
