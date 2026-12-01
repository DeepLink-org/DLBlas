#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <cstdint>

extern "C" void ks_sinkhorn_do(uint32_t blockDim, void* l2ctrl, void* stream,
                                uint8_t* x, uint8_t* y);

namespace {

void Launch(const at::Tensor& x, const at::Tensor& y)
{
    const auto stream = c10_npu::getCurrentNPUStream();
    ks_sinkhorn_do(
        32, nullptr, stream.stream(),
        reinterpret_cast<uint8_t*>(x.data_ptr()),
        reinterpret_cast<uint8_t*>(y.data_ptr()));
}

// Cost-attribution entry points. They exist so the launch path can be
// measured by deletion under the evaluator's own timing loop; production uses
// Launch only.
volatile void* g_sink = nullptr;

void LaunchNoKernel(const at::Tensor& x, const at::Tensor& y)
{
    const auto stream = c10_npu::getCurrentNPUStream();
    g_sink = stream.stream();
    g_sink = x.data_ptr();
    g_sink = y.data_ptr();
}

// Launch-cost attribution only: sweeping blockDim below CORE_COUNT leaves some
// matrices unprocessed (wrong output, never out of bounds), which is fine for
// measuring how dispatch cost scales with block count.
void LaunchDim(const at::Tensor& x, const at::Tensor& y, int64_t dim)
{
    const auto stream = c10_npu::getCurrentNPUStream();
    ks_sinkhorn_do(
        static_cast<uint32_t>(dim), nullptr, stream.stream(),
        reinterpret_cast<uint8_t*>(x.data_ptr()),
        reinterpret_cast<uint8_t*>(y.data_ptr()));
}

void Noop(const at::Tensor& x, const at::Tensor& y)
{
    g_sink = const_cast<void*>(static_cast<const void*>(&x));
    g_sink = const_cast<void*>(static_cast<const void*>(&y));
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("launch", &Launch);
    module.def("launch_no_kernel", &LaunchNoKernel);
    module.def("launch_dim", &LaunchDim);
    module.def("noop", &Noop);
}
