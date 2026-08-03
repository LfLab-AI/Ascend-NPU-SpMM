#ifndef CANN_OPS_SPARSE_H_
#define CANN_OPS_SPARSE_H_

#include <stddef.h>
#include <stdint.h>
#include <acl/acl_base_rt.h>

#ifdef __cplusplus
extern "C" {
#endif

struct aclsparseContext;
typedef struct aclsparseContext *aclsparseHandle_t;

typedef enum aclsparseStatus_t {
    ACL_SPARSE_STATUS_SUCCESS = 0,
    ACL_SPARSE_STATUS_NOT_INITIALIZED,
    ACL_SPARSE_STATUS_ALLOC_FAILED,
    ACL_SPARSE_STATUS_INVALID_VALUE,
    ACL_SPARSE_STATUS_ARCH_MISMATCH,
    ACL_SPARSE_STATUS_EXECUTION_FAILED,
    ACL_SPARSE_STATUS_INTERNAL_ERROR,
    ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED,
    ACL_SPARSE_STATUS_NOT_SUPPORTED,
    ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES,
    ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR
} aclsparseStatus_t;

/**
 * @brief Creates an aclSPARSE handle.
 *
 * @param handle Output pointer for the created handle. The pointed-to value
 *               must be null before the call.
 * @return ACL_SPARSE_STATUS_SUCCESS on success.
 */
aclsparseStatus_t aclsparseCreate(aclsparseHandle_t *handle);

/**
 * @brief Destroys an aclSPARSE handle.
 */
aclsparseStatus_t aclsparseDestroy(aclsparseHandle_t handle);

/**
 * @brief Associates an execution stream with a handle.
 */
aclsparseStatus_t aclsparseSetStream(aclsparseHandle_t handle, aclrtStream stream);

/**
 * @brief Returns the execution stream associated with a handle.
 */
aclsparseStatus_t aclsparseGetStream(aclsparseHandle_t handle, aclrtStream *stream);

/**
 * @brief Returns the library version encoded as MAJOR * 10000 + MINOR * 100 + PATCH.
 */
aclsparseStatus_t aclsparseGetVersion(aclsparseHandle_t handle, int *version);

/**
 * @brief Multiplies a vector-CSR sparse matrix by a dense matrix.
 *
 * Matrix A uses vertical vector blocks of length 16. Matrix B is FP16 and
 * row-major. Matrix C is FP32 and written in column-major order. The caller
 * must pad N to the granularity selected by the internal tiling policy and
 * provide a per-core double-buffered B-pack workspace.
 *
 * @param handle aclSPARSE handle containing the execution stream.
 * @param m Number of rows in A and C. Must be positive and divisible by 16.
 * @param n Padded number of columns in B and C.
 * @param k Number of columns in A and rows in B.
 * @param vectorLength Structured vector length. Must be 16.
 * @param values FP16 nonzero vector data in device memory.
 * @param maxVectorsPerRow Maximum number of nonzero vectors in any row block.
 * @param columnIndices Vector-CSR column indices in device memory.
 * @param rowOffsets Vector-CSR row-block offsets in device memory.
 * @param b FP16 row-major dense matrix B in device memory.
 * @param c FP32 output matrix C in device memory.
 * @param totalBPackElements Capacity of bPackWorkspace in FP16 elements.
 * @param bPackWorkspace Temporary device workspace for packed B rows.
 */
aclsparseStatus_t aclsparseSpmm_1d(
    aclsparseHandle_t handle,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t vectorLength,
    const void *values,
    int64_t maxVectorsPerRow,
    const int32_t *columnIndices,
    const int32_t *rowOffsets,
    const void *b,
    void *c,
    int64_t totalBPackElements,
    void *bPackWorkspace);

#ifdef __cplusplus
}
#endif

#endif  // CANN_OPS_SPARSE_H_
