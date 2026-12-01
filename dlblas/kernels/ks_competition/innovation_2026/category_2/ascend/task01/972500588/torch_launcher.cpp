#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <third_party/acl/inc/acl/acl_rt.h>

#include <cstdint>
#include <string>

extern "C" aclError ksLaunchKernel8(
    aclrtFuncHandle function, uint32_t blockDim, aclrtStream stream,
    void* arg0, void* arg1, void* arg2, void* arg3,
    void* arg4, void* arg5, void* arg6, void* arg7);
extern "C" aclError aclrtBinaryLoadFromFile(
    const char* binaryPath, aclrtBinaryLoadOptions* options,
    aclrtBinHandle* binaryHandle);
extern "C" aclError aclrtBinaryGetFunction(
    aclrtBinHandle binaryHandle, const char* kernelName,
    aclrtFuncHandle* functionHandle);

namespace {

aclrtBinHandle binaryHandle = nullptr;
aclrtFuncHandle functionHandle = nullptr;

void Initialize(const std::string& binaryPath)
{
    if (functionHandle != nullptr) {
        return;
    }
    aclError result = aclrtBinaryLoadFromFile(
        binaryPath.c_str(), nullptr, &binaryHandle);
    TORCH_CHECK(result == ACL_SUCCESS,
                "aclrtBinaryLoadFromFile failed with ACL error ", result);
    result = aclrtBinaryGetFunction(
        binaryHandle, "ks_sparse_fused_mix", &functionHandle);
    TORCH_CHECK(result == ACL_SUCCESS,
                "aclrtBinaryGetFunction failed with ACL error ", result);
}

void Launch(const at::Tensor& q, const at::Tensor& kvTransposed,
            const at::Tensor& topk, const at::Tensor& sink,
            const at::Tensor& kv, const at::Tensor& output,
            const at::Tensor& scoreWorkspace,
            const at::Tensor& weightWorkspace)
{
    const auto stream = c10_npu::getCurrentNPUStream();
    const aclError result = ksLaunchKernel8(
        functionHandle, 20, stream.stream(),
        q.data_ptr(), kvTransposed.data_ptr(), topk.data_ptr(), sink.data_ptr(),
        kv.data_ptr(), output.data_ptr(), scoreWorkspace.data_ptr(),
        weightWorkspace.data_ptr());
    TORCH_CHECK(result == ACL_SUCCESS,
                "ksLaunchKernel8 failed with ACL error ", result);
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("initialize", &Initialize);
    module.def("launch", &Launch);
}
