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

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <iterator>
#include <new>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <ctime>
#include <utility>
#include <vector>

#include "interface/include/tecoops.h"
#include "ual/args/flash_attention_args.h"

static tecoopsHandle_t g_handle = nullptr;

static tecoopsHandle_t getGlobalHandle() {
    if (g_handle == nullptr) {
        tecoopsCreate(&g_handle);
    }
    return g_handle;
}

namespace {

static constexpr int kDefaultWorkerCpu[4] = {64, 72, 80, 88};
static constexpr int kDefaultSubmissionCpu[4] = {66, 74, 82, 90};

struct DeviceAffinity {
    int worker_cpu = -1;
    int submission_cpu = -1;
};

struct AffinityPlan {
    std::vector<DeviceAffinity> devices;
};

struct PhysicalCore {
    int package_id;
    int core_id;
    int cpu;
};

bool readIntegerFile(const std::string &path, int base, int *value) {
    std::ifstream input(path);
    std::string text;
    std::string extra;
    if (!(input >> text) || (input >> extra)) return false;

    errno = 0;
    char *end = nullptr;
    const long parsed = std::strtol(text.c_str(), &end, base);
    if (errno != 0 || end == text.c_str() || *end != '\0' || parsed < 0 ||
        parsed > INT_MAX) {
        return false;
    }
    *value = static_cast<int>(parsed);
    return true;
}

bool parseCpuList(const std::string &text, cpu_set_t *cpus) {
    CPU_ZERO(cpus);
    const char *cursor = text.c_str();
    bool found = false;
    while (*cursor != '\0') {
        while (*cursor == ' ' || *cursor == '\t' || *cursor == '\n') ++cursor;
        if (*cursor == '\0') break;

        errno = 0;
        char *end = nullptr;
        const long first = std::strtol(cursor, &end, 10);
        if (errno != 0 || end == cursor || first < 0 || first >= CPU_SETSIZE) {
            return false;
        }
        cursor = end;
        long last = first;
        if (*cursor == '-') {
            ++cursor;
            errno = 0;
            last = std::strtol(cursor, &end, 10);
            if (errno != 0 || end == cursor || last < first ||
                last >= CPU_SETSIZE) {
                return false;
            }
            cursor = end;
        }
        for (long cpu = first; cpu <= last; ++cpu) {
            CPU_SET(static_cast<int>(cpu), cpus);
        }
        found = true;

        while (*cursor == ' ' || *cursor == '\t') ++cursor;
        if (*cursor == ',') {
            ++cursor;
            continue;
        }
        if (*cursor == '\n') {
            ++cursor;
            while (*cursor == ' ' || *cursor == '\t' || *cursor == '\n') {
                ++cursor;
            }
        }
        if (*cursor != '\0') return false;
    }
    return found;
}

bool readCpuListFile(const std::string &path, cpu_set_t *cpus) {
    std::ifstream input(path);
    if (!input) return false;
    std::string text((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());
    return !input.bad() && parseCpuList(text, cpus);
}

bool findDeviceNumaNode(int device, int *numa_node) {
    sdaaDeviceProp_t properties{};
    if (sdaaGetDeviceProperties(&properties, device) != sdaaSuccess) {
        return false;
    }

    DIR *directory = opendir("/sys/bus/pci/devices");
    if (directory == nullptr) return false;

    if (properties.pciBusID < 0) {
        closedir(directory);
        return false;
    }
    const unsigned int runtime_bus =
        properties.pciBusID > 0xff
            ? (static_cast<unsigned int>(properties.pciBusID) >> 16) & 0xff
            : static_cast<unsigned int>(properties.pciBusID);

    bool matched = false;
    int matched_node = -1;
    while (dirent *entry = readdir(directory)) {
        unsigned int domain = 0;
        unsigned int bus = 0;
        unsigned int pci_device = 0;
        unsigned int function = 0;
        char trailing = '\0';
        if (std::sscanf(entry->d_name, "%x:%x:%x.%x%c", &domain, &bus,
                        &pci_device, &function, &trailing) != 4 ||
            bus != runtime_bus) {
            continue;
        }

        const std::string root =
            std::string("/sys/bus/pci/devices/") + entry->d_name;
        int vendor = -1;
        int pci_id = -1;
        int node = -1;
        if (!readIntegerFile(root + "/vendor", 0, &vendor) ||
            !readIntegerFile(root + "/device", 0, &pci_id) ||
            vendor != properties.pciVendor || pci_id != properties.pciDeviceID ||
            !readIntegerFile(root + "/numa_node", 10, &node)) {
            continue;
        }
        if (matched && node != matched_node) {
            closedir(directory);
            return false;
        }
        matched = true;
        matched_node = node;
    }
    closedir(directory);
    if (!matched || matched_node < 0) return false;
    *numa_node = matched_node;
    return true;
}

bool physicalCoresForNode(int numa_node, const cpu_set_t &allowed,
                          std::vector<int> *representatives) {
    cpu_set_t node_cpus;
    if (!readCpuListFile("/sys/devices/system/node/node" +
                             std::to_string(numa_node) + "/cpulist",
                         &node_cpus)) {
        return false;
    }

    std::vector<PhysicalCore> cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed) || !CPU_ISSET(cpu, &node_cpus)) continue;

        const std::string topology =
            "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        int package_id = -1;
        int core_id = -1;
        if (!readIntegerFile(topology + "physical_package_id", 10, &package_id) ||
            !readIntegerFile(topology + "core_id", 10, &core_id)) {
            return false;
        }

        auto existing = std::find_if(
            cores.begin(), cores.end(), [&](const PhysicalCore &core) {
                return core.package_id == package_id && core.core_id == core_id;
            });
        if (existing == cores.end()) {
            cores.push_back({package_id, core_id, cpu});
        } else if (cpu < existing->cpu) {
            existing->cpu = cpu;
        }
    }
    if (cores.empty()) return false;

    std::sort(cores.begin(), cores.end(),
              [](const PhysicalCore &left, const PhysicalCore &right) {
                  if (left.package_id != right.package_id) {
                      return left.package_id < right.package_id;
                  }
                  if (left.core_id != right.core_id) {
                      return left.core_id < right.core_id;
                  }
                  return left.cpu < right.cpu;
              });
    representatives->clear();
    for (const PhysicalCore &core : cores) representatives->push_back(core.cpu);
    return true;
}

AffinityPlan fallbackAffinityPlan(const cpu_set_t &allowed, int device_count) {
    const int plan_size = std::max(device_count, 4);
    AffinityPlan plan;
    plan.devices.resize(plan_size);
    for (int device = 0; device < 4; ++device) {
        if (CPU_ISSET(kDefaultWorkerCpu[device], &allowed)) {
            plan.devices[device].worker_cpu = kDefaultWorkerCpu[device];
        }
        if (CPU_ISSET(kDefaultSubmissionCpu[device], &allowed)) {
            plan.devices[device].submission_cpu = kDefaultSubmissionCpu[device];
        }
    }
    return plan;
}

AffinityPlan buildAffinityPlan() {
    cpu_set_t allowed;
    if (pthread_getaffinity_np(pthread_self(), sizeof(allowed), &allowed) != 0) {
        return {};
    }

    int device_count = 0;
    if (sdaaGetDeviceCount(&device_count) != sdaaSuccess || device_count <= 0) {
        return fallbackAffinityPlan(allowed, 4);
    }
    AffinityPlan fallback = fallbackAffinityPlan(allowed, device_count);

    std::vector<int> device_nodes(device_count, -1);
    for (int device = 0; device < device_count; ++device) {
        if (!findDeviceNumaNode(device, &device_nodes[device])) return fallback;
    }

    AffinityPlan dynamic;
    dynamic.devices.resize(device_count);
    std::vector<int> handled_nodes;
    for (int device = 0; device < device_count; ++device) {
        const int node = device_nodes[device];
        if (std::find(handled_nodes.begin(), handled_nodes.end(), node) !=
            handled_nodes.end()) {
            continue;
        }
        handled_nodes.push_back(node);

        std::vector<int> devices_on_node;
        for (int candidate = 0; candidate < device_count; ++candidate) {
            if (device_nodes[candidate] == node) devices_on_node.push_back(candidate);
        }
        std::vector<int> cores;
        if (!physicalCoresForNode(node, allowed, &cores) ||
            cores.size() < 2 * devices_on_node.size()) {
            return fallback;
        }

        for (size_t rank = 0; rank < devices_on_node.size(); ++rank) {
            const size_t begin = rank * cores.size() / devices_on_node.size();
            const size_t end = (rank + 1) * cores.size() / devices_on_node.size();
            if (begin + 1 >= end) return fallback;
            DeviceAffinity &target = dynamic.devices[devices_on_node[rank]];
            target.worker_cpu = cores[begin];
            target.submission_cpu = cores[begin + 1];
        }
    }
    return dynamic;
}

const AffinityPlan &processAffinityPlan() {
    static const AffinityPlan plan = buildAffinityPlan();
    return plan;
}

int affinityCpuForDevice(int device, bool worker) {
    const AffinityPlan &plan = processAffinityPlan();
    if (device < 0 || device >= static_cast<int>(plan.devices.size())) return -1;
    return worker ? plan.devices[device].worker_cpu
                  : plan.devices[device].submission_cpu;
}

}  // namespace

static void pinSubmissionThread(const torch::Tensor &tensor) {
    thread_local int pinned_device = -1;
    const int device = tensor.get_device();
    if (pinned_device == device) return;

    // Build the process plan before narrowing this submission thread. Retirement
    // workers inherit the narrowed mask and must reuse this original topology view.
    const int cpu = affinityCpuForDevice(device, false);
    if (cpu < 0 || cpu >= CPU_SETSIZE) return;

    cpu_set_t target;
    CPU_ZERO(&target);
    CPU_SET(cpu, &target);
    if (pthread_setaffinity_np(pthread_self(), sizeof(target), &target) == 0) {
        pinned_device = device;
    }
}

// Defer eligible KV writes so attention can issue the write and read in one launch. Flush a pending write before an incompatible call.
namespace {

struct PendingCacheWrite {
    bool valid = false;
    torch::Tensor key, value, slot_mapping, key_cache, value_cache;
    tecoopsPendingCacheWrite_t raw{};
};

struct RetiredPendingOwners {
    torch::Tensor key, value, slot_mapping, key_cache, value_cache;
    sdaaStream_t stream = nullptr;

    void take(PendingCacheWrite *state, sdaaStream_t producer_stream) {
        stream = producer_stream;
        key = std::move(state->key);
        value = std::move(state->value);
        slot_mapping = std::move(state->slot_mapping);
        key_cache = std::move(state->key_cache);
        value_cache = std::move(state->value_cache);
        state->valid = false;
    }

    void clear() {
        key = torch::Tensor();
        value = torch::Tensor();
        slot_mapping = torch::Tensor();
        key_cache = torch::Tensor();
        value_cache = torch::Tensor();
        stream = nullptr;
    }
};

struct AsyncRetirementQueue {
    static constexpr size_t kCapacity = 64;
    static constexpr int64_t kEntryByteLimit = 1024 * 1024;

    RetiredPendingOwners entries[kCapacity];
    std::atomic<size_t> head{0};
    std::atomic<size_t> tail{0};
    std::atomic<bool> ready{false};
    int device;
    pthread_t worker{};

    explicit AsyncRetirementQueue(int device_) : device(device_) {}

    static void *worker_main(void *opaque) {
        AsyncRetirementQueue *queue = static_cast<AsyncRetirementQueue *>(opaque);
        const int cpu = affinityCpuForDevice(queue->device, true);
        if (cpu < 0 || cpu >= CPU_SETSIZE) return nullptr;

        cpu_set_t target;
        CPU_ZERO(&target);
        CPU_SET(cpu, &target);
        if (pthread_setaffinity_np(pthread_self(), sizeof(target), &target) != 0) {
            return nullptr;
        }
        if (sdaaSetDevice(queue->device) != sdaaSuccess) return nullptr;
        queue->ready.store(true, std::memory_order_release);

        const timespec pause{0, 1000000};
        for (;;) {
            const size_t current_tail = queue->tail.load(std::memory_order_relaxed);
            const size_t current_head = queue->head.load(std::memory_order_acquire);
            if (current_tail == current_head) {
                nanosleep(&pause, nullptr);
                continue;
            }
            RetiredPendingOwners *owners = &queue->entries[current_tail];
            if (owners->stream == nullptr ||
                sdaaStreamSynchronize(owners->stream) != sdaaSuccess) {
                nanosleep(&pause, nullptr);
                continue;
            }
            owners->clear();
            queue->tail.store((current_tail + 1) % kCapacity,
                              std::memory_order_release);
        }
    }

    bool start() {
        // Initialize from the parent thread before pthread_create inherits its
        // already-narrowed submission affinity.
        (void)processAffinityPlan();
        if (pthread_create(&worker, nullptr, worker_main, this) != 0) return false;
        (void)pthread_detach(worker);
        return true;
    }

    bool retire(PendingCacheWrite *state, sdaaStream_t producer_stream) {
        if (!ready.load(std::memory_order_acquire) || producer_stream == nullptr) {
            return false;
        }
        const int64_t entry_bytes =
            state->key.numel() * state->key.element_size() +
            state->value.numel() * state->value.element_size() +
            state->slot_mapping.numel() * state->slot_mapping.element_size();
        if (entry_bytes > kEntryByteLimit) return false;
        const size_t current_head = head.load(std::memory_order_relaxed);
        const size_t next_head = (current_head + 1) % kCapacity;
        if (next_head == tail.load(std::memory_order_acquire)) return false;
        entries[current_head].take(state, producer_stream);
        head.store(next_head, std::memory_order_release);
        return true;
    }
};

AsyncRetirementQueue *g_retirement_queue = nullptr;

bool retire_pending_async(PendingCacheWrite *state, int device,
                          sdaaStream_t producer_stream) {
    if (g_retirement_queue == nullptr) {
        g_retirement_queue = new (std::nothrow) AsyncRetirementQueue(device);
        if (g_retirement_queue == nullptr || !g_retirement_queue->start()) return false;
    }
    return g_retirement_queue->device == device &&
           g_retirement_queue->retire(state, producer_stream);
}

// Keep the queue alive through runtime teardown.
PendingCacheWrite *pending_cache_write() {
    static PendingCacheWrite *state = new PendingCacheWrite();
    return state;
}

void release_pending(PendingCacheWrite *state) {
    state->valid = false;
    state->key = torch::Tensor();
    state->value = torch::Tensor();
    state->slot_mapping = torch::Tensor();
    state->key_cache = torch::Tensor();
    state->value_cache = torch::Tensor();
}

// Issue a recorded write as its own kernel, i.e. exactly what upstream did.
void flush_pending_cache_write() {
    PendingCacheWrite *state = pending_cache_write();
    if (!state->valid) {
        return;
    }
    tecoopsPendingCacheWrite_t raw = state->raw;
    // Clear the pending flag before dispatch to prevent a second flush of the same write.
    state->valid = false;
    tecoopsReshapeAndCache(getGlobalHandle(),
                           raw.key, raw.value, raw.slot_mapping,
                           raw.key_cache, raw.value_cache,
                           raw.num_tokens, raw.num_kv_heads, raw.head_size,
                           raw.num_blocks, raw.block_size);
    release_pending(state);
}

}  // namespace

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
    pinSubmissionThread(key);
    // Never hold two records at once.
    flush_pending_cache_write();

    int num_tokens = key.size(0);
    int num_kv_heads = key.size(1);
    int head_size = key.size(2);
    int num_blocks = key_cache.size(0);
    int block_size = key_cache.size(2);

    PendingCacheWrite *state = pending_cache_write();
    state->raw.key = key.data_ptr();
    state->raw.value = value.data_ptr();
    state->raw.slot_mapping = slot_mapping.data_ptr<int64_t>();
    state->raw.key_cache = key_cache.data_ptr();
    state->raw.value_cache = value_cache.data_ptr();
    state->raw.num_tokens = num_tokens;
    state->raw.num_kv_heads = num_kv_heads;
    state->raw.head_size = head_size;
    state->raw.num_blocks = num_blocks;
    state->raw.block_size = block_size;

    // Defer only a write the interface will certainly accept. These are the exact
    // preconditions of fillReshapeAndCacheArgs, checked here so that the deferred
    // path can never be rejected downstream after the launch has been skipped.
    // Anything else is launched immediately, i.e. upstream behaviour.
    const bool fusable =
        state->raw.key != nullptr && state->raw.value != nullptr &&
        state->raw.slot_mapping != nullptr && state->raw.key_cache != nullptr &&
        state->raw.value_cache != nullptr && num_tokens > 0 && num_kv_heads > 0 &&
        head_size > 0 && num_blocks > 0 && block_size > 0;
    if (!fusable) {
        tecoopsReshapeAndCache(
            getGlobalHandle(),
            state->raw.key, state->raw.value, state->raw.slot_mapping,
            state->raw.key_cache, state->raw.value_cache,
            num_tokens, num_kv_heads, head_size, num_blocks, block_size);
        release_pending(state);
        return;
    }

    state->key = key;
    state->value = value;
    state->slot_mapping = slot_mapping;
    state->key_cache = key_cache;
    state->value_cache = value_cache;
    state->valid = true;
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

    int batch_size = seqused_k.size(0);
    int max_block_num = k.size(0);

    // Determine query lengths on device to avoid synchronizing the submission thread.
    bool all_q_one = (max_seqlen_q == 1) && (q.size(0) == batch_size);


    // Prefill can derive lengths from contiguous int32 cumulative offsets with a valid batch sentinel.
    const bool cu_q_usable = (max_seqlen_q > 1) && cu_seqlens_q.is_contiguous() &&
                             cu_seqlens_q.scalar_type() == torch::kInt &&
                             block_table.size(0) == batch_size &&
                             cu_seqlens_q.numel() >= (int64_t)batch_size + 1;

    torch::Tensor q_lens;
    if (all_q_one) {
        // Retain the device tensor for the process lifetime to avoid releasing it after SDAA teardown.
        static torch::Tensor *q_ones = new torch::Tensor();
        if (!q_ones->defined() || q_ones->numel() < batch_size) {
            *q_ones = torch::ones({batch_size},
                                  cu_seqlens_q.options().dtype(torch::kInt32));
        }
        q_lens = *q_ones;
    } else if (cu_q_usable) {
        // The prefill accessor reads cumulative offsets. The ordinary length pointer must remain valid.
        q_lens = cu_seqlens_q;
    } else {
        q_lens = (cu_seqlens_q.slice(0, 1, batch_size + 1) -
                  cu_seqlens_q.slice(0, 0, batch_size)).contiguous();
    }

    // The kernel writes every output element.
    if (!out.defined()) {
        out = torch::empty_like(q);
    }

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
    make_desc(blockTableDesc, TECOOPS_DATA_INT32, block_table);
    make_desc(qDataDesc, TECOOPS_DATA_HALF, q);
    make_desc(kCacheDesc, TECOOPS_DATA_HALF, k);
    make_desc(vCacheDesc, TECOOPS_DATA_HALF, v);
    make_desc(oDataDesc, TECOOPS_DATA_HALF, out);

    // Allocate scratch for the partial maxima, sums and output vectors used by split-KV decode.
    void *fa_workspace = nullptr;
    // `all_q_one` is computed once, above, where the decode q_seq_lens fast path
    // also uses it. Same predicate, same proof, one evaluation.
    if (all_q_one) {
        // Keep device scratch alive through runtime teardown.
        static torch::Tensor *fa_ws = new torch::Tensor();
        int64_t need = (int64_t)block_table.size(0) * q.size(1) * 32 * (q.size(2) + 2);
        if (!fa_ws->defined() || fa_ws->numel() < need) {
            *fa_ws = torch::empty({need}, q.options().dtype(torch::kFloat32));
        }
        fa_workspace = fa_ws->data_ptr();
    }

    // Carry the deferred cache write into the attention launch when there is one.
    // Prefill no longer flushes above, so this is now non-null on BOTH paths and
    // the whole model runs one launch per layer instead of two.
    PendingCacheWrite *state = pending_cache_write();
    const tecoopsPendingCacheWrite_t *fused = state->valid ? &state->raw : nullptr;

    tecoopsStatus_t fa_status = tecoopsFlashAttentionFused(handle,
                          max_seqlen_q, max_seqlen_k, max_block_num,
                          (const int*)q_lens.data_ptr(), (const int *)seqused_k.data_ptr(),
                          blockTableDesc, block_table.data_ptr(),
                          qDataDesc, q.data_ptr(),
                          kCacheDesc, k.data_ptr(),
                          vCacheDesc, v.data_ptr(),
                          oDataDesc, out.data_ptr(),
                          fa_workspace, fused,
                          cu_q_usable ? (const int *)cu_seqlens_q.data_ptr() : nullptr);

    // Close the invariant. The record is released only once the launch that
    // carries it has been accepted; on any other status the write is handed back
    // and issued on its own, so a rejected fusion degrades to upstream behaviour
    // instead of dropping a KV write.
    if (fused != nullptr) {
        if (fa_status == TECOOPS_STATUS_SUCCESS) {
            if (!(all_q_one &&
                  retire_pending_async(state, q.get_device(),
                                       torch::sdaa::getCurrentSDAAStream()))) {
                release_pending(state);
            }
        } else {
            flush_pending_cache_write();
        }
    }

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

    // t1-k-r2
PYBIND11_MODULE(_torch_ext, m) {
    m.def("flatten_rays", &flatten_rays_torch, "flatten_rays (SDAA)");
    m.def("morton3D_invert", &morton3D_invert_torch, "morton3D_invert (SDAA)");
    m.def("reshape_and_cache", &reshape_and_cache_torch, "reshape_and_cache (SDAA)");
    m.def("rms_norm", &rms_norm_torch, "rms_norm (SDAA)");
    m.def("flash_attn_varlen_func", &flash_attn_varlen_func_torch, "flash_attn_varlen_func (SDAA)");
    m.def("causal_conv1d_fn_torch", &causal_conv1d_fn_torch, "causal_conv1d_fn_torch (SDAA)");
}
