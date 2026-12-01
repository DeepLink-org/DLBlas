#include <acl/acl_rt.h>

#include <cstdint>

extern "C" aclError ksLaunchKernel2(
    aclrtFuncHandle function, uint32_t blockDim, aclrtStream stream,
    void* arg0, void* arg1)
{
    aclrtArgsHandle args = nullptr;
    aclError result = aclrtKernelArgsInit(function, &args);
    if (result != ACL_SUCCESS) {
        return result;
    }
    void* values[] = {arg0, arg1};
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

extern "C" aclError ksLaunchKernel3(
    aclrtFuncHandle function, uint32_t blockDim, aclrtStream stream,
    void* arg0, void* arg1, void* arg2)
{
    aclrtArgsHandle args = nullptr;
    aclError result = aclrtKernelArgsInit(function, &args);
    if (result != ACL_SUCCESS) {
        return result;
    }
    void* values[] = {arg0, arg1, arg2};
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

extern "C" aclError ksLaunchKernel5(
    aclrtFuncHandle function, uint32_t blockDim, aclrtStream stream,
    void* arg0, void* arg1, void* arg2, void* arg3, void* arg4)
{
    aclrtArgsHandle args = nullptr;
    aclError result = aclrtKernelArgsInit(function, &args);
    if (result != ACL_SUCCESS) {
        return result;
    }
    void* values[] = {arg0, arg1, arg2, arg3, arg4};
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

extern "C" aclError ksLaunchKernel6(
    aclrtFuncHandle function, uint32_t blockDim, aclrtStream stream,
    void* arg0, void* arg1, void* arg2, void* arg3, void* arg4, void* arg5)
{
    aclrtArgsHandle args = nullptr;
    aclError result = aclrtKernelArgsInit(function, &args);
    if (result != ACL_SUCCESS) {
        return result;
    }
    void* values[] = {arg0, arg1, arg2, arg3, arg4, arg5};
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
