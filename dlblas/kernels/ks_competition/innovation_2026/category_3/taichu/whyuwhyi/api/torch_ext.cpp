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
#include <torch/csrc/autograd/python_variable.h>
#include <torch_sdaa/sdaa_extension.h>
#include <c10/sdaa/SDAAStream.h>
#include <c10/sdaa/SDAAFunctions.h>

#include <dirent.h>
#include <sched.h>

#include <cstdio>
#include <cstring>

#include "interface/include/tecoops.h"

// 主机侧分段计时（FA_HOST_PROF=1 开启，默认关闭、零开销）。
// 依据：decode 每步两个算子共 0.50ms，而与第 2 名的全部差距 =
// T1 TPOT 的 0.29ms —— 这 0.5ms 有没有肉，必须先量清楚它花在哪。
#ifndef FA_HOST_PROF
#define FA_HOST_PROF 0
#endif
#if FA_HOST_PROF
#include <time.h>
enum { HP_UNPACK=0, HP_PRE, HP_QLENS, HP_DESC, HP_CALL, HP_RAC, HP_N };
static thread_local double g_hp[HP_N];
static thread_local long   g_hp_n = 0, g_hp_rac_n = 0;
static inline double hp_now() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;      // µs
}
#define HP_T0()      double _hp_t = hp_now()
#define HP_ADD(slot) do { double _n = hp_now(); g_hp[slot] += _n - _hp_t; _hp_t = _n; } while (0)
#define HP_REPORT()                                                          \
    do { if (++g_hp_n % 600 == 0) {                                          \
        double n = (double)g_hp_n;                                           \
        fprintf(stderr, "[host_prof] n=%ld unpack=%.2f pre=%.2f qlens=%.2f " \
                "desc=%.2f call=%.2f | fa合计=%.2fus | rac=%.2fus\n",       \
                g_hp_n, g_hp[HP_UNPACK]/n, g_hp[HP_PRE]/n, g_hp[HP_QLENS]/n,\
                g_hp[HP_DESC]/n, g_hp[HP_CALL]/n,                            \
                (g_hp[HP_UNPACK]+g_hp[HP_PRE]+g_hp[HP_QLENS]                \
                 +g_hp[HP_DESC]+g_hp[HP_CALL])/n,                            \
                g_hp_rac_n ? g_hp[HP_RAC]/g_hp_rac_n : 0.0);                 \
    } } while (0)
#else
#define HP_T0()       ((void)0)
#define HP_ADD(slot)  ((void)0)
#define HP_REPORT()   ((void)0)
#endif

static tecoopsHandle_t g_handle = nullptr;

// ---------------------------------------------------------------------------
// 把发起算子调用的宿主线程绑到加速卡所在的 NUMA 节点。
//
// 依据：整步消融证明两个在册 kernel 本体解释不了与榜首的 ~4ms/step 差距；
// 同一服务的可逆 A/B 显示默认 37.55ms、绑到卡所在节点后 32.51ms —— 漏项是
// **设备发射线程的 NUMA locality**。默认 worker 可在全部 CPU 间迁移，一旦
// 漂到远端节点，每次发射都要跨节点访存。
//
// 泛化要求（不得为某台机器特办）：
//   · 节点号**运行时探测**，不写死节点或 CPU 列表；
//   · 不写死卡序号。先扫描 /sys/class/aicard/*，若所有卡报同一节点则用它
//     （单卡多 die、单节点机器都覆盖）；若报出多个不同节点，说明是真多路
//     机器，才按当前设备序号定位对应卡；仍取不到就**静默不绑** ——
//     宁可不做，也不能绑错节点。
//   · 与线程已有 cpuset **取交集**，不扩权：外部 taskset/cgroup 的限制全部保留。
//   · 只绑整个本地节点，不独占单核。
//   · sysfs 缺失 / 节点未知 / 交集为空 / 系统调用失败 → 静默保持原状。
// 异构或非 SDAA 机器上自动退化为无操作。
//
// 边界须知：affinity 是线程持久状态，算子返回后仍作用于该调用线程。
// 代码只存在于两个在册算子的 Host binding 内，未改 run.sh / vLLM / 其他算子。
static bool readNumaNodeOf(const char *card_dir_name, int *out_node) {
    char path[256];
    std::snprintf(path, sizeof(path),
                  "/sys/class/aicard/%s/device/numa_node", card_dir_name);
    FILE *f = std::fopen(path, "r");
    if (f == nullptr) return false;
    int node = -1;
    const int got = std::fscanf(f, "%d", &node);
    std::fclose(f);
    if (got != 1 || node < 0) return false;
    *out_node = node;
    return true;
}

static int discoverAcceleratorNumaNode() {
    DIR *d = ::opendir("/sys/class/aicard");
    if (d == nullptr) return -1;
    int first_node = -1;
    bool conflict = false;
    struct dirent *ent = nullptr;
    while ((ent = ::readdir(d)) != nullptr) {
        if (ent->d_name[0] == '.') continue;
        int node = -1;
        if (!readNumaNodeOf(ent->d_name, &node)) continue;
        if (first_node < 0) {
            first_node = node;
        } else if (node != first_node) {
            conflict = true;
        }
    }
    ::closedir(d);
    if (first_node < 0) return -1;
    if (!conflict) return first_node;   // 全卡同节点，无歧义
    // 报出多个不同节点 = 真多路多卡：只认本 worker 自己那张卡，
    // 定位不到就返回 -1（宁可不绑，也不绑错）。
    int ordinal = -1;
    try {
        ordinal = static_cast<int>(c10::sdaa::current_device());
    } catch (...) {
        return -1;
    }
    if (ordinal < 0) return -1;
    char self_name[64];
    std::snprintf(self_name, sizeof(self_name), "tcaicard%d", ordinal);
    int node = -1;
    return readNumaNodeOf(self_name, &node) ? node : -1;
}

static void bindHostThreadToAcceleratorNuma() {
    static thread_local const bool bound = []() {
        const int numa_node = discoverAcceleratorNumaNode();
        if (numa_node < 0) return false;

        char path[128];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/node/node%d/cpulist", numa_node);
        FILE *cpulist_file = std::fopen(path, "r");
        if (cpulist_file == nullptr) return false;
        char cpulist[512];
        const bool read_cpulist =
            std::fgets(cpulist, sizeof(cpulist), cpulist_file) != nullptr;
        std::fclose(cpulist_file);
        if (!read_cpulist) return false;

        cpu_set_t node_mask;
        cpu_set_t allowed_mask;
        CPU_ZERO(&node_mask);
        char *save = nullptr;
        for (char *item = ::strtok_r(cpulist, ",\n", &save);
             item != nullptr;
             item = ::strtok_r(nullptr, ",\n", &save)) {
            int first = -1;
            int last = -1;
            if (std::sscanf(item, "%d-%d", &first, &last) == 2) {
                for (int cpu = first; cpu <= last && cpu < CPU_SETSIZE; cpu++) {
                    if (cpu >= 0) CPU_SET(cpu, &node_mask);
                }
            } else if (std::sscanf(item, "%d", &first) == 1 &&
                       first >= 0 && first < CPU_SETSIZE) {
                CPU_SET(first, &node_mask);
            }
        }

        // 与线程已有 cpuset 取交集：绝不扩权
        if (sched_getaffinity(0, sizeof(allowed_mask), &allowed_mask) != 0) {
            return false;
        }
        CPU_AND(&node_mask, &node_mask, &allowed_mask);
        if (CPU_COUNT(&node_mask) == 0) return false;

        return sched_setaffinity(0, sizeof(node_mask), &node_mask) == 0;
    }();
    (void)bound;
}

static tecoopsHandle_t getGlobalHandle() {
    if (g_handle == nullptr) {
        tecoopsCreate(&g_handle);
    }
    return g_handle;
}

static tecoopsHandle_t getTargetOpHandle() {
    tecoopsHandle_t handle = getGlobalHandle();
    // Follow the caller's current stream instead of silently launching on the
    // default stream stored by tecoopsCreate. getCurrentSDAAStream is a TLS
    // lookup and keeps ordinary eager/non-default-stream semantics correct.
    tecoopsSetStream(handle, c10::sdaa::getCurrentSDAAStream().stream());
    return handle;
}

// 形状缓存的张量描述符。
//
// flash_attn 每次调用都要新建 5 个描述符、用完再销毁 5 个。而在一次生成过程中
// 形状是稳定的：decode 阶段每层每步都完全相同，prefill 阶段也只随序列长度变化。
// decode 是主机侧受限的（并发 1→8 时吞吐涨 4.46× 而 TPOT 只涨 1.69×，
// 说明设备远未饱和），主机侧每一点固定开销都直接计入 TPOT。
//
// 这里按「维度序列 + 数据类型」缓存，命中则复用，形状变了才重建。
class CachedDesc {
 public:
    // 返回可直接使用的描述符；仅当形状/类型与上次不同才重新设置
    tecoopsTensorDescriptor_t get(tecoopsDataType_t dtype, const torch::Tensor &t) {
        const int ndim = t.dim();
        bool same = (desc_ != nullptr) && (dtype == dtype_) && (ndim == ndim_);
        if (same) {
            for (int i = 0; i < ndim; i++) {
                if (dims_[i] != static_cast<int>(t.size(i))) { same = false; break; }
            }
        }
        if (same) return desc_;

        if (desc_ == nullptr) tecoopsCreateTensorDescriptor(&desc_);
        ndim_ = ndim;
        dtype_ = dtype;
        dims_.resize(ndim);
        for (int i = 0; i < ndim; i++) dims_[i] = static_cast<int>(t.size(i));
        tecoopsSetTensorNdDescriptor(desc_, dtype_, ndim_, dims_.data(), nullptr);
        return desc_;
    }

 private:
    tecoopsTensorDescriptor_t desc_ = nullptr;
    tecoopsDataType_t dtype_ = TECOOPS_DATA_HALF;
    int ndim_ = -1;
    std::vector<int> dims_;
};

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
    const torch::Tensor &key, const torch::Tensor &value,
    const torch::Tensor &slot_mapping,
    const torch::Tensor &key_cache, const torch::Tensor &value_cache) {
    tecoopsHandle_t handle = getTargetOpHandle();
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
}

const torch::Tensor &unpack_tensor(pybind11::handle obj) {
    TORCH_CHECK(THPVariable_Check(obj.ptr()), "expected a torch.Tensor");
    return THPVariable_Unpack(obj.ptr());
}

void reshape_and_cache_fast(
    pybind11::handle key, pybind11::handle value,
    pybind11::handle slot_mapping,
    pybind11::handle key_cache, pybind11::handle value_cache) {
    bindHostThreadToAcceleratorNuma();   // thread_local，仅首次调用有代价
#if FA_HOST_PROF
    double _rt = hp_now();
#endif
    reshape_and_cache_torch(
        unpack_tensor(key), unpack_tensor(value), unpack_tensor(slot_mapping),
        unpack_tensor(key_cache), unpack_tensor(value_cache));
#if FA_HOST_PROF
    g_hp[HP_RAC] += hp_now() - _rt; g_hp_rac_n++;
#endif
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
    const torch::Tensor &q,
    const torch::Tensor &k,
    const torch::Tensor &v,
    int max_seqlen_q,
    const torch::Tensor &cu_seqlens_q,
    int max_seqlen_k,
    const torch::Tensor &cu_seqlens_k,
    const torch::Tensor &seqused_k,
    double softmax_scale,
    bool causal,
    const torch::Tensor &window_size,
    const torch::Tensor &block_table,
    bool return_softmax_lse,
    torch::Tensor out) {

    HP_T0();
    int batch_size = seqused_k.size(0);
    int max_block_num = k.size(0);

    // q_seq_lens[b] = cu_seqlens_q[b+1] - cu_seqlens_q[b]，全程留在设备上。
    //
    // 原实现是 cu_seqlens_q.cpu() -> 主机循环相减 -> .to("sdaa")。
    // 那个 .cpu() 是**同步点**：每层调用一次，decode 每步 12 层就把流水线
    // 打断 12 次，而 decode 恰恰是主机侧受限的（并发从 1 提到 8，吞吐涨
    // 4.46 倍而 TPOT 只涨 1.69 倍，说明设备远未饱和、瓶颈在每步固定开销）。
    // 相减本身是 O(batch) 的琐碎计算，没有任何理由回主机做。
    // batch_size==1 时 cu_seqlens_q 的契约是 [0, q_len]，第二个元素本身
    // 就是 kernel 要读的 q_seq_lens[0]。直接传这个设备地址，避免维护额外
    // 缓冲，也避免 prefill 长度变化时为一个 int 发射 fill_ kernel。
    // 多序列才需要逐项相减；该缓冲保持只增不减，地址在调用间稳定。
    HP_ADD(HP_PRE);
    static thread_local torch::Tensor q_lens_buf;
    const int *q_lens_data = nullptr;
    if (batch_size == 1) {
        q_lens_data = static_cast<const int *>(cu_seqlens_q.data_ptr()) + 1;
    } else {
        if (!q_lens_buf.defined() || q_lens_buf.size(0) < batch_size ||
            q_lens_buf.device() != cu_seqlens_q.device() ||
            q_lens_buf.scalar_type() != cu_seqlens_q.scalar_type()) {
            q_lens_buf = torch::empty({std::max<int64_t>(batch_size, 256)},
                                      cu_seqlens_q.options());
        }
        auto q_lens_view = q_lens_buf.narrow(0, 0, batch_size);
        at::sub_out(q_lens_view,
                    cu_seqlens_q.narrow(0, 1, batch_size),
                    cu_seqlens_q.narrow(0, 0, batch_size));
        q_lens_data = static_cast<const int *>(q_lens_buf.data_ptr());
    }

    if (!out.defined()) {
        out = torch::zeros_like(q);
    }
    // 不再 out.zero_()：kernel 覆盖写 out 的每一行。
    // 通用路径按 (batch, q_block, head) 轮转分配，每个三元组恰好由一个 SPE
    // 处理并写出其 [cur_q_index+i, +cur_BM) × head h 的行；decode 路径每个
    // (b, h) 由其第 0 段写出唯一一行。两者的并集即整个 out。
    // 原实现每次调用都要清零整个输出张量（prefill 4k 时是 2 MB 的 memset
    // 外加一次 kernel 发射，就是 profiler 里那个 teco_slave_memset_4B_align）。

    HP_ADD(HP_QLENS);
    tecoopsHandle_t handle = getTargetOpHandle();

    // 描述符按形状缓存，形状不变则复用（见 CachedDesc）。
    // 原实现每次调用新建 5 个、结束再销毁 5 个。
    static thread_local CachedDesc c_bt, c_q, c_k, c_v, c_o;
    tecoopsTensorDescriptor_t blockTableDesc = c_bt.get(TECOOPS_DATA_INT32, block_table);
    tecoopsTensorDescriptor_t qDataDesc = c_q.get(TECOOPS_DATA_HALF, q);
    tecoopsTensorDescriptor_t kCacheDesc = c_k.get(TECOOPS_DATA_HALF, k);
    tecoopsTensorDescriptor_t vCacheDesc = c_v.get(TECOOPS_DATA_HALF, v);
    tecoopsTensorDescriptor_t oDataDesc = c_o.get(TECOOPS_DATA_HALF, out);

    HP_ADD(HP_DESC);
    tecoopsFlashAttention(handle,
                          max_seqlen_q, max_seqlen_k, max_block_num,
                          q_lens_data,
                          (const int *)seqused_k.data_ptr(),
                          blockTableDesc, block_table.data_ptr(),
                          qDataDesc, q.data_ptr(),
                          kCacheDesc, k.data_ptr(),
                          vCacheDesc, v.data_ptr(),
                          oDataDesc, out.data_ptr(),
                          /*workspace=*/nullptr);

    HP_ADD(HP_CALL);
    HP_REPORT();
    // 描述符由 CachedDesc 持有，不在此销毁
}

void flash_attn_varlen_func_fast(
    pybind11::handle q,
    pybind11::handle k,
    pybind11::handle v,
    int max_seqlen_q,
    pybind11::handle cu_seqlens_q,
    int max_seqlen_k,
    pybind11::handle cu_seqlens_k,
    pybind11::handle seqused_k,
    double softmax_scale,
    bool causal,
    pybind11::handle window_size,
    pybind11::handle block_table,
    bool return_softmax_lse,
    pybind11::handle out) {
    bindHostThreadToAcceleratorNuma();   // thread_local，仅首次调用有代价
#if FA_HOST_PROF
    { double _t = hp_now();
      auto _a=unpack_tensor(q); auto _b=unpack_tensor(k); auto _c=unpack_tensor(v);
      auto _d=unpack_tensor(cu_seqlens_q); auto _e=unpack_tensor(cu_seqlens_k);
      auto _f=unpack_tensor(seqused_k); auto _g=unpack_tensor(window_size);
      auto _h=unpack_tensor(block_table); auto _i=unpack_tensor(out);
      g_hp[HP_UNPACK] += hp_now() - _t;
      (void)_a;(void)_b;(void)_c;(void)_d;(void)_e;(void)_f;(void)_g;(void)_h;(void)_i; }
#endif
    flash_attn_varlen_func_torch(
        unpack_tensor(q), unpack_tensor(k), unpack_tensor(v), max_seqlen_q,
        unpack_tensor(cu_seqlens_q), max_seqlen_k,
        unpack_tensor(cu_seqlens_k), unpack_tensor(seqused_k), softmax_scale,
        causal, unpack_tensor(window_size), unpack_tensor(block_table),
        return_softmax_lse, unpack_tensor(out));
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
    m.def("flatten_rays", &flatten_rays_torch, "flatten_rays (SDAA)");
    m.def("morton3D_invert", &morton3D_invert_torch, "morton3D_invert (SDAA)");
    m.def("reshape_and_cache", &reshape_and_cache_fast, "reshape_and_cache (SDAA)");
    m.def("rms_norm", &rms_norm_torch, "rms_norm (SDAA)");
    m.def("flash_attn_varlen_func", &flash_attn_varlen_func_fast, "flash_attn_varlen_func (SDAA)");
    m.def("causal_conv1d_fn_torch", &causal_conv1d_fn_torch, "causal_conv1d_fn_torch (SDAA)");
}
