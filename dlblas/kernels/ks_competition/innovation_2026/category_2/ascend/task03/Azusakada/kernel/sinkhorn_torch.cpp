#include <cstdint>
#include "acl/acl.h"
#include <torch/extension.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" void sinkhorn_v3_do(uint32_t blockDim, void* l2ctrl, void* stream, uint8_t* x, uint8_t* y);

namespace ascend_kernel {

at::Tensor sinkhorn_v3_torch(const at::Tensor& x)
{
    TORCH_CHECK(x.scalar_type() == at::kFloat, "sinkhorn_v3: only FP32 supported");
    TORCH_CHECK(x.is_privateuseone(), "sinkhorn_v3: input must be on NPU");
    TORCH_CHECK(x.numel() == 1024 * 16, "sinkhorn_v3: expected 16384 elements");
    auto xc = x.is_contiguous() ? x : x.contiguous();
    at::Tensor y = at::empty_like(xc);
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    constexpr uint32_t blockNum = 16;
    sinkhorn_v3_do(blockNum, nullptr, aclStream,
        reinterpret_cast<uint8_t*>(xc.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(y.mutable_data_ptr()));
    return y;
}

at::Tensor sinkhorn_v3_out_torch(const at::Tensor& x, at::Tensor out)
{
    TORCH_CHECK(x.scalar_type() == at::kFloat, "sinkhorn_v3_out: only FP32 supported");
    TORCH_CHECK(x.is_privateuseone(), "sinkhorn_v3_out: input must be on NPU");
    TORCH_CHECK(x.numel() == 1024 * 16, "sinkhorn_v3_out: expected 16384 input elements");
    TORCH_CHECK(out.scalar_type() == at::kFloat, "sinkhorn_v3_out: output must be FP32");
    TORCH_CHECK(out.is_privateuseone(), "sinkhorn_v3_out: output must be on NPU");
    TORCH_CHECK(out.numel() == 1024 * 16, "sinkhorn_v3_out: expected 16384 output elements");
    TORCH_CHECK(out.device() == x.device(), "sinkhorn_v3_out: input/output device mismatch");
    TORCH_CHECK(out.is_contiguous(), "sinkhorn_v3_out: output must be contiguous");
    auto xc = x.is_contiguous() ? x : x.contiguous();
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    constexpr uint32_t blockNum = 16;
    sinkhorn_v3_do(blockNum, nullptr, aclStream,
        reinterpret_cast<uint8_t*>(xc.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()));
    return out;
}

at::Tensor sinkhorn_v3_meta(const at::Tensor& x)
{
    return at::empty_like(x);
}

at::Tensor sinkhorn_v3_out_meta(const at::Tensor&, at::Tensor out)
{
    return out;
}

TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("sinkhorn_v3(Tensor x) -> Tensor");
    m.def("sinkhorn_v3_out(Tensor x, Tensor(a!) out) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("sinkhorn_v3", TORCH_FN(ascend_kernel::sinkhorn_v3_torch));
    m.impl("sinkhorn_v3_out", TORCH_FN(ascend_kernel::sinkhorn_v3_out_torch));
}

TORCH_LIBRARY_IMPL(npu, Meta, m)
{
    m.impl("sinkhorn_v3", &ascend_kernel::sinkhorn_v3_meta);
    m.impl("sinkhorn_v3_out", &ascend_kernel::sinkhorn_v3_out_meta);
}

} // namespace ascend_kernel
