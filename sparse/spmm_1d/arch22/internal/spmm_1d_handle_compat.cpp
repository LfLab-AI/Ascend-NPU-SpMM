#include <new>

#include "cann_ops_sparse.h"

// Minimal handle implementation used by the standalone AscSpMM package.
struct aclsparseContext {
    aclrtStream stream = nullptr;
};

extern "C" aclsparseStatus_t aclsparseCreate(aclsparseHandle_t *handle)
{
    if (handle == nullptr) {
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    if (*handle != nullptr) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    aclsparseContext *context = new (std::nothrow) aclsparseContext;
    if (context == nullptr) {
        return ACL_SPARSE_STATUS_ALLOC_FAILED;
    }

    *handle = context;
    return ACL_SPARSE_STATUS_SUCCESS;
}

extern "C" aclsparseStatus_t aclsparseDestroy(aclsparseHandle_t handle)
{
    if (handle == nullptr) {
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }

    delete handle;
    return ACL_SPARSE_STATUS_SUCCESS;
}

extern "C" aclsparseStatus_t aclsparseSetStream(aclsparseHandle_t handle, aclrtStream stream)
{
    if (handle == nullptr) {
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }

    handle->stream = stream;
    return ACL_SPARSE_STATUS_SUCCESS;
}

extern "C" aclsparseStatus_t aclsparseGetStream(aclsparseHandle_t handle, aclrtStream *stream)
{
    if (handle == nullptr) {
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
    if (stream == nullptr) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    *stream = handle->stream;
    return ACL_SPARSE_STATUS_SUCCESS;
}

extern "C" aclsparseStatus_t aclsparseGetVersion(aclsparseHandle_t handle, int *version)
{
    (void)handle;
    if (version == nullptr) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    constexpr int kVersion = 10000;  // 1.0.0
    *version = kVersion;
    return ACL_SPARSE_STATUS_SUCCESS;
}
