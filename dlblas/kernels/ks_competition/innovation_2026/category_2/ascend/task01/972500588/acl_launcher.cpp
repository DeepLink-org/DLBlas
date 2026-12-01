#include <acl/acl_rt.h>

#include <cstddef>
#include <cstdint>

extern "C" aclError ksLaunchKernel8(
    aclrtFuncHandle function, uint32_t blockDim, aclrtStream stream,
    void* arg0, void* arg1, void* arg2, void* arg3,
    void* arg4, void* arg5, void* arg6, void* arg7)
{
    aclrtArgsHandle args = nullptr;
    aclError result = aclrtKernelArgsInit(function, &args);
    if (result != ACL_SUCCESS) {
        return result;
    }

    void* values[] = {arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7};
    for (void*& value : values) {
        aclrtParamHandle parameter = nullptr;
        result = aclrtKernelArgsAppend(
            args, &value, sizeof(value), &parameter);
        if (result != ACL_SUCCESS) {
            return result;
        }
    }

    result = aclrtKernelArgsFinalize(args);
    if (result != ACL_SUCCESS) {
        return result;
    }
    return aclrtLaunchKernelWithConfig(
        function, blockDim, stream, nullptr, args, nullptr);
}
