// Copyright (c) 2026 AscSpMM Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "cann_ops_sparse.h"

#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "internal/spmm_1d_rt.h"
#include "spmm_1d.h"

#ifndef SPMM_1D_SUPPORTED_SOC
#define SPMM_1D_SUPPORTED_SOC 0
#endif

#ifndef SPMM_ENABLE_DEBUG
#define SPMM_ENABLE_DEBUG 0
#endif

namespace {

struct RegisteredBinaryStorage {
    std::unique_ptr<char[]> data;
    size_t size = 0;
};

struct SpmmLaunchPlan {
    SpmmTilingConfig tiling {};
    int64_t runtimeCoreCount = 0;
    int64_t groupDim = 0;
    int64_t paddedN = 0;
    int64_t bPackSlotStrideElements = 0;
    int64_t requiredBPackElements = 0;
    size_t requiredWorkspaceBytes = 0;
};

struct KernelArgs {
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t vectorLength;
    __fp16 *values;
    int32_t *columnIndices;
    int32_t *rowOffsets;
    __fp16 *b;
    float *c;
    void *fftsAddress;
    __fp16 *workspace;
    int64_t bPackSlotStrideElements;
    int64_t totalBPackElements;
    int64_t maxVectorsPerRow;
    int64_t numNBlocks;
    int64_t ldc;
    int32_t *debugOutput;
    int32_t debugEnable;
};

std::vector<RegisteredBinaryStorage> &BinaryStorage()
{
    static std::vector<RegisteredBinaryStorage> storage;
    return storage;
}

std::unordered_set<std::string> &RegisteredKernels()
{
    static std::unordered_set<std::string> kernels;
    return kernels;
}

std::mutex &RegistrationMutex()
{
    static std::mutex mutex;
    return mutex;
}

bool CheckedMultiplyInt64(int64_t lhs, int64_t rhs, int64_t *result)
{
    if (result == nullptr || lhs < 0 || rhs < 0) {
        return false;
    }
    if (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs) {
        return false;
    }
    *result = lhs * rhs;
    return true;
}

bool CheckedElementsToBytes(int64_t elements, size_t *bytes)
{
    if (bytes == nullptr || elements < 0) {
        return false;
    }
    const uint64_t unsignedElements = static_cast<uint64_t>(elements);
    if (unsignedElements > std::numeric_limits<size_t>::max() / sizeof(__fp16)) {
        return false;
    }
    *bytes = static_cast<size_t>(unsignedElements) * sizeof(__fp16);
    return true;
}

bool AlignWorkspaceBytes(size_t value, size_t *aligned)
{
    if (aligned == nullptr) {
        return false;
    }
    const size_t alignment = static_cast<size_t>(SPMM_1D_WORKSPACE_ALIGNMENT_BYTES);
    if (value > std::numeric_limits<size_t>::max() - (alignment - 1)) {
        return false;
    }
    *aligned = ((value + alignment - 1) / alignment) * alignment;
    if (*aligned == 0) {
        *aligned = alignment;
    }
    return true;
}

std::filesystem::path ResolveKernelBinary(const char *binaryName)
{
    const char *overrideDir = std::getenv("ACLSPARSE_SPMM_1D_KERNEL_DIR");
    if (overrideDir != nullptr && overrideDir[0] != '\0') {
        const auto candidate = std::filesystem::path(overrideDir) / binaryName;
        if (std::filesystem::is_regular_file(candidate)) {
            return candidate;
        }
    }

    Dl_info info {};
    if (dladdr(reinterpret_cast<const void *>(&aclsparseSpmm_1d), &info) != 0 &&
        info.dli_fname != nullptr) {
        const auto libraryDir = std::filesystem::path(info.dli_fname).parent_path();
        const auto installed = libraryDir / "spmm_1d_kernels" / binaryName;
        if (std::filesystem::is_regular_file(installed)) {
            return installed;
        }
    }

    const auto local = std::filesystem::current_path() / binaryName;
    if (std::filesystem::is_regular_file(local)) {
        return local;
    }

    return {};
}

aclError RegisterBinaryKernel(const char *kernelName, const char *binaryName)
{
    const std::filesystem::path binaryPath = ResolveKernelBinary(binaryName);
    if (binaryPath.empty()) {
        return static_cast<aclError>(1);
    }

    std::ifstream input(binaryPath, std::ios::binary | std::ios::ate);
    if (!input.is_open()) {
        return static_cast<aclError>(1);
    }

    const std::streampos end = input.tellg();
    if (end <= 0) {
        return static_cast<aclError>(1);
    }

    const size_t size = static_cast<size_t>(end);
    auto buffer = std::make_unique<char[]>(size);
    input.seekg(0, std::ios::beg);
    input.read(buffer.get(), static_cast<std::streamsize>(size));
    if (!input || static_cast<size_t>(input.gcount()) != size) {
        return static_cast<aclError>(1);
    }

    rtDevBinary_t binary {};
    binary.data = buffer.get();
    binary.length = size;
    binary.magic = RT_DEV_BINARY_MAGIC_ELF;
    binary.version = 0;

    void *binaryHandle = nullptr;
    aclError ret = rtDevBinaryRegister(&binary, &binaryHandle);
    if (ret != ACL_ERROR_NONE) {
        return ret;
    }

    ret = rtFunctionRegister(binaryHandle, kernelName, kernelName, kernelName, 0);
    if (ret != ACL_ERROR_NONE) {
        return ret;
    }

    BinaryStorage().push_back({std::move(buffer), size});
    return ACL_ERROR_NONE;
}

aclsparseStatus_t EnsureKernelRegistered(const SpmmTilingConfig &tiling)
{
    std::lock_guard<std::mutex> lock(RegistrationMutex());
    if (RegisteredKernels().count(tiling.kernel_name) != 0) {
        return ACL_SPARSE_STATUS_SUCCESS;
    }

    const aclError ret = RegisterBinaryKernel(tiling.kernel_name, tiling.binary_name);
    if (ret != ACL_ERROR_NONE) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    RegisteredKernels().insert(tiling.kernel_name);
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t QueryRuntimeAiCoreCount(int64_t *coreCount)
{
    if (coreCount == nullptr) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    int32_t deviceId = 0;
    aclError ret = aclrtGetDevice(&deviceId);
    if (ret != ACL_ERROR_NONE || deviceId < 0) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }

    int64_t queried = 0;
    ret = aclGetDeviceCapability(
        static_cast<uint32_t>(deviceId), ACL_DEVICE_INFO_AI_CORE_NUM, &queried);
    if (ret != ACL_ERROR_NONE || queried <= 0) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }
    *coreCount = queried;
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t BuildLaunchPlan(
    int32_t m,
    int32_t n,
    int32_t vectorLength,
    int64_t maxVectorsPerRow,
    bool requireAlignedN,
    SpmmLaunchPlan *plan)
{
    if (plan == nullptr || m <= 0 || n <= 0 || vectorLength != SPMM_1D_VECTOR_LENGTH ||
        (m % vectorLength) != 0 || maxVectorsPerRow < 0) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    SpmmTilingMode mode = SpmmTilingMode::Auto;
    if (!ResolveSpmmTilingModeFromEnvironment(&mode)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    plan->tiling = SelectSpmmTilingConfig(maxVectorsPerRow, n, mode);
    plan->paddedN = GetSpmmPaddedN(n, plan->tiling);
    if (plan->paddedN <= 0 || plan->paddedN > std::numeric_limits<int32_t>::max()) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    if (requireAlignedN && plan->paddedN != n) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    aclsparseStatus_t status = QueryRuntimeAiCoreCount(&plan->runtimeCoreCount);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }

    const int64_t numRowBlocks =
        (static_cast<int64_t>(m) + vectorLength - 1) / vectorLength;
    plan->groupDim = numRowBlocks < plan->runtimeCoreCount
        ? numRowBlocks
        : plan->runtimeCoreCount;
    if (plan->groupDim <= 0 || plan->groupDim > std::numeric_limits<uint32_t>::max()) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    const int64_t maxRowKRound = SpmmAlignUp(maxVectorsPerRow, 16);
    if (maxRowKRound < 0) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    int64_t bPackBatchColumns = 0;
    if (!CheckedMultiplyInt64(
            static_cast<int64_t>(plan->tiling.b_pack_n_batch),
            static_cast<int64_t>(vectorLength),
            &bPackBatchColumns) ||
        !CheckedMultiplyInt64(
            maxRowKRound, bPackBatchColumns, &plan->bPackSlotStrideElements)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    int64_t perCoreElements = 0;
    if (!CheckedMultiplyInt64(
            SPMM_1D_BPACK_PIPE_DEPTH,
            plan->bPackSlotStrideElements,
            &perCoreElements) ||
        !CheckedMultiplyInt64(
            plan->groupDim,
            perCoreElements,
            &plan->requiredBPackElements)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }

    size_t rawBytes = 0;
    if (!CheckedElementsToBytes(plan->requiredBPackElements, &rawBytes) ||
        !AlignWorkspaceBytes(rawBytes, &plan->requiredWorkspaceBytes)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return ACL_SPARSE_STATUS_SUCCESS;
}

aclsparseStatus_t LaunchSpmm(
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
    void *bPackWorkspace,
    size_t bPackWorkspaceSize,
    int32_t *debugOutput,
    int32_t debugEnable)
{
    if (handle == nullptr) {
        return ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR;
    }
#if !SPMM_1D_SUPPORTED_SOC
    return ACL_SPARSE_STATUS_ARCH_MISMATCH;
#endif
    if (m <= 0 || n <= 0 || k <= 0 || vectorLength != SPMM_1D_VECTOR_LENGTH ||
        (m % vectorLength) != 0 || maxVectorsPerRow < 0 ||
        (debugEnable != 0 && debugEnable != 1) ||
        values == nullptr || columnIndices == nullptr || rowOffsets == nullptr ||
        b == nullptr || c == nullptr || bPackWorkspace == nullptr ||
        (debugEnable != 0 && debugOutput == nullptr)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
#if !SPMM_ENABLE_DEBUG
    if (debugEnable != 0) {
        return ACL_SPARSE_STATUS_NOT_SUPPORTED;
    }
#endif

    SpmmLaunchPlan plan {};
    aclsparseStatus_t status = BuildLaunchPlan(
        m, n, vectorLength, maxVectorsPerRow, true, &plan);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }
    if (bPackWorkspaceSize < plan.requiredWorkspaceBytes) {
        return ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES;
    }

    aclrtStream stream = nullptr;
    status = aclsparseGetStream(handle, &stream);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }

    status = EnsureKernelRegistered(plan.tiling);
    if (status != ACL_SPARSE_STATUS_SUCCESS) {
        return status;
    }

    uint64_t fftsAddressRaw = 0;
    uint32_t fftsLength = 0;
    aclError ret = rtGetC2cCtrlAddr(&fftsAddressRaw, &fftsLength);
    if (ret != ACL_ERROR_NONE || fftsAddressRaw == 0 || fftsLength == 0) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }

    constexpr int64_t cubeBlock = 16;
    const int64_t numNBlocks = (static_cast<int64_t>(n) + cubeBlock - 1) / cubeBlock;

    KernelArgs args {};
    args.m = m;
    args.n = n;
    args.k = k;
    args.vectorLength = vectorLength;
    args.values = reinterpret_cast<__fp16 *>(const_cast<void *>(values));
    args.columnIndices = const_cast<int32_t *>(columnIndices);
    args.rowOffsets = const_cast<int32_t *>(rowOffsets);
    args.b = reinterpret_cast<__fp16 *>(const_cast<void *>(b));
    args.c = static_cast<float *>(c);
    args.fftsAddress = reinterpret_cast<void *>(fftsAddressRaw);
    args.workspace = static_cast<__fp16 *>(bPackWorkspace);
    args.bPackSlotStrideElements = plan.bPackSlotStrideElements;
    args.totalBPackElements = plan.requiredBPackElements;
    args.maxVectorsPerRow = maxVectorsPerRow;
    args.numNBlocks = numNBlocks;
    args.ldc = m;
    args.debugOutput = debugOutput;
    args.debugEnable = debugEnable;

    ret = rtKernelLaunch(
        plan.tiling.kernel_name,
        static_cast<uint32_t>(plan.groupDim),
        &args,
        sizeof(args),
        nullptr,
        stream);
    if (ret != ACL_ERROR_NONE) {
        return ACL_SPARSE_STATUS_EXECUTION_FAILED;
    }

    ret = aclrtSynchronizeStream(stream);
    return ret == ACL_ERROR_NONE
        ? ACL_SPARSE_STATUS_SUCCESS
        : ACL_SPARSE_STATUS_EXECUTION_FAILED;
}

}  // namespace

extern "C" aclsparseStatus_t aclsparseSpmm_1d(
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
    const int64_t *bPackOffsets,
    int64_t totalBPackElements,
    void *bPackWorkspace,
    int32_t *debugOutput,
    int32_t debugEnable)
{
    // The per-core ring does not consume row-block offsets. Keep the pointer
    // in the established ABI but intentionally ignore it.
    (void)bPackOffsets;
    size_t workspaceSize = 0;
    if (!CheckedElementsToBytes(totalBPackElements, &workspaceSize)) {
        return ACL_SPARSE_STATUS_INVALID_VALUE;
    }
    return LaunchSpmm(
        handle, m, n, k, vectorLength, values, maxVectorsPerRow,
        columnIndices, rowOffsets, b, c, bPackWorkspace,
        workspaceSize, debugOutput, debugEnable);
}
