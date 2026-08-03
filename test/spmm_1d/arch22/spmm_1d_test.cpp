#include <acl/acl.h>

#include "cann_ops_sparse.h"
#include "spmm_1d.h"
#include "utils/data_utils.h"
#include "utils/file_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#define CALL_SPARSE(x) \
    do { \
        const aclsparseStatus_t sparseRet = (x); \
        if (sparseRet != ACL_SPARSE_STATUS_SUCCESS) { \
            std::cerr << "[ERROR] Failed to execute " << #x \
                      << ", status: " << static_cast<int>(sparseRet) << std::endl; \
            return -1; \
        } \
    } while (0)

namespace {

bool CheckedMultiplySize(size_t lhs, size_t rhs, size_t *result)
{
    if (result == nullptr || (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs)) {
        return false;
    }
    *result = lhs * rhs;
    return true;
}

bool CheckedMultiplyInt64(int64_t lhs, int64_t rhs, int64_t *result)
{
    if (result == nullptr || lhs < 0 || rhs < 0 ||
        (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs)) {
        return false;
    }
    *result = lhs * rhs;
    return true;
}

struct VerificationMetrics {
    double max_upper_relative_error = 0.0;
    double max_lower_relative_error = 0.0;
    double mean_relative_error = 0.0;
    int64_t upper_count = 0;
    int64_t lower_count = 0;
    int64_t equal_count = 0;
    int64_t non_finite_count = 0;
    int64_t mismatch_count = 0;
};

bool VerifyColumnMajorOutput(
    const float *output,
    const float *reference,
    int32_t m,
    int32_t n,
    int32_t k,
    int max_print,
    VerificationMetrics *metrics)
{
    const char *absTolEnv = std::getenv("SPMM_VERIFY_ABS_TOL");
    const char *relTolEnv = std::getenv("SPMM_VERIFY_REL_TOL");
    const char *floorEnv = std::getenv("SPMM_VERIFY_REL_DENOM_FLOOR");
    const double absTol = absTolEnv ? std::atof(absTolEnv) : 2.0e-1;
    const double relTol = relTolEnv ? std::atof(relTolEnv) : 2.0e-2;
    double denomFloor = floorEnv ? std::atof(floorEnv) : 1.0e-1;
    if (!(denomFloor > 0.0) || !std::isfinite(denomFloor)) {
        denomFloor = 1.0e-1;
    }

    VerificationMetrics local {};
    double sumRelativeError = 0.0;
    double maxAbsError = 0.0;
    double maxToleranceRelativeError = 0.0;
    int64_t maxAbsI = 0;
    int64_t maxAbsJ = 0;

    for (int32_t i = 0; i < m; ++i) {
        for (int32_t j = 0; j < n; ++j) {
            const double got = output[static_cast<int64_t>(j) * m + i];
            const double ref = reference[static_cast<int64_t>(i) * n + j];
            if (!std::isfinite(got) || !std::isfinite(ref)) {
                if (local.mismatch_count < max_print) {
                    std::printf("[Mismatch %lld] C[%d,%d]: got=%g ref=%g non-finite\n",
                                static_cast<long long>(local.mismatch_count), i, j, got, ref);
                }
                ++local.non_finite_count;
                ++local.mismatch_count;
                continue;
            }

            const double signedError = got - ref;
            const double absError = std::fabs(signedError);
            const double toleranceRelativeError =
                absError / std::max(1.0, std::fabs(ref));
            const double relativeError =
                absError / std::max(std::fabs(ref), denomFloor);
            sumRelativeError += relativeError;

            if (signedError > 0.0) {
                ++local.upper_count;
                local.max_upper_relative_error =
                    std::max(local.max_upper_relative_error, relativeError);
            } else if (signedError < 0.0) {
                ++local.lower_count;
                local.max_lower_relative_error =
                    std::max(local.max_lower_relative_error, relativeError);
            } else {
                ++local.equal_count;
            }

            if (absError > maxAbsError) {
                maxAbsError = absError;
                maxToleranceRelativeError = toleranceRelativeError;
                maxAbsI = i;
                maxAbsJ = j;
            }

            if (absError > absTol && toleranceRelativeError > relTol) {
                if (local.mismatch_count < max_print) {
                    std::printf(
                        "[Mismatch %lld] C[%d,%d]: got=%g ref=%g abs=%e rel=%e\n",
                        static_cast<long long>(local.mismatch_count),
                        i, j, got, ref, absError, relativeError);
                }
                ++local.mismatch_count;
            }
        }
    }

    const int64_t total = static_cast<int64_t>(m) * n;
    local.mean_relative_error =
        local.non_finite_count == 0
            ? sumRelativeError / static_cast<double>(total)
            : std::numeric_limits<double>::infinity();

    std::printf("\n===== Verification =====\n");
    std::printf("Output layout : column-major\n");
    std::printf("Reference     : row-major\n");
    std::printf("Abs tol       : %.3e\n", absTol);
    std::printf("Rel tol       : %.3e\n", relTol);
    std::printf("Mismatch cnt  : %lld\n", static_cast<long long>(local.mismatch_count));
    std::printf("Max abs err   : %.9e at C[%lld,%lld]\n",
                maxAbsError,
                static_cast<long long>(maxAbsI),
                static_cast<long long>(maxAbsJ));
    std::printf("Rel at max abs: %.9e\n", maxToleranceRelativeError);
    std::printf("Max upper rel : %.17e\n", local.max_upper_relative_error);
    std::printf("Max lower rel : %.17e\n", local.max_lower_relative_error);
    std::printf("Mean rel err  : %.17e\n", local.mean_relative_error);
    std::printf("Direction cnt : upper=%lld lower=%lld equal=%lld non_finite=%lld\n",
                static_cast<long long>(local.upper_count),
                static_cast<long long>(local.lower_count),
                static_cast<long long>(local.equal_count),
                static_cast<long long>(local.non_finite_count));

    std::printf(
        "SPMM_VERIFY_METRICS,%d,%d,%d,%.17e,%.17e,%.17e,%lld,%lld,%lld,%.17e,%lld,%lld\n",
        m,
        n,
        k,
        local.max_upper_relative_error,
        local.max_lower_relative_error,
        local.mean_relative_error,
        static_cast<long long>(local.upper_count),
        static_cast<long long>(local.lower_count),
        static_cast<long long>(local.equal_count),
        denomFloor,
        static_cast<long long>(local.non_finite_count),
        static_cast<long long>(local.mismatch_count));

    if (const char *metricsPath = std::getenv("SPMM_VERIFY_METRICS_FILE")) {
        if (metricsPath[0] != '\0') {
            FILE *file = std::fopen(metricsPath, "a+");
            if (file != nullptr) {
                std::fseek(file, 0, SEEK_END);
                if (std::ftell(file) == 0) {
                    std::fprintf(
                        file,
                        "M,N,K,max_upper_relative_error,max_lower_relative_error,"
                        "mean_relative_error,upper_count,lower_count,equal_count,"
                        "relative_denominator_floor,non_finite_count,mismatch_count\n");
                }
                std::fprintf(
                    file,
                    "%d,%d,%d,%.17e,%.17e,%.17e,%lld,%lld,%lld,%.17e,%lld,%lld\n",
                    m, n, k,
                    local.max_upper_relative_error,
                    local.max_lower_relative_error,
                    local.mean_relative_error,
                    static_cast<long long>(local.upper_count),
                    static_cast<long long>(local.lower_count),
                    static_cast<long long>(local.equal_count),
                    denomFloor,
                    static_cast<long long>(local.non_finite_count),
                    static_cast<long long>(local.mismatch_count));
                std::fclose(file);
            }
        }
    }

    if (metrics != nullptr) {
        *metrics = local;
    }
    return local.mismatch_count == 0;
}

}  // namespace

int main(int argc, char **argv)
{
    if (argc == 3 && std::string(argv[1]) == "--query-core-count") {
        const int deviceId = std::stoi(argv[2]);
        int64_t coreCount = 0;
        CALL_RT(aclInit(nullptr));
        CALL_RT(aclrtSetDevice(deviceId));
        CALL_RT(aclGetDeviceCapability(
            static_cast<uint32_t>(deviceId), ACL_DEVICE_INFO_AI_CORE_NUM, &coreCount));
        std::cout << "SPMM_RUNTIME_AI_CORE_COUNT=" << coreCount << std::endl;
        CALL_RT(aclrtResetDevice(deviceId));
        CALL_RT(aclFinalize());
        return coreCount > 0 ? 0 : -1;
    }

    if (argc < 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <M> <N> <K> [verifyLevel] [deviceId] [dataDir]\n"
                  << "       " << argv[0] << " --query-core-count <deviceId>"
                  << std::endl;
        return -1;
    }

    const int32_t M = std::stoi(argv[1]);
    const int32_t NOriginal = std::stoi(argv[2]);
    const int32_t K = std::stoi(argv[3]);
    const int verifyLevel = argc > 4 ? std::stoi(argv[4]) : 0;
    const int deviceId = argc > 5 ? std::stoi(argv[5]) : 0;
    if (M <= 0 || NOriginal <= 0 || K <= 0 || (M % SPMM_1D_VECTOR_LENGTH) != 0) {
        std::cerr << "Invalid shape M=" << M << " N=" << NOriginal << " K=" << K
                  << std::endl;
        return -1;
    }

    std::string dataDir;
    if (argc > 6) {
        dataDir = argv[6];
    } else if (const char *env = std::getenv("SPMM_DATA_DIR")) {
        dataDir = env;
#ifdef SPMM_TEST_DATA_DIR
    } else {
        dataDir = SPMM_TEST_DATA_DIR;
#else
    } else {
        dataDir = (std::filesystem::current_path() / "data").string();
#endif
    }

    std::vector<__fp16> values;
    std::vector<int32_t> columnIndices;
    std::vector<int32_t> rowOffsets;
    int32_t numVectors = 0;
    int32_t vectorLength = 0;
    ReadAMatrixVectorCSR(
        dataDir, M, vectorLength, values, columnIndices, rowOffsets, numVectors);
    if (vectorLength != SPMM_1D_VECTOR_LENGTH) {
        std::cerr << "Unsupported vector length: " << vectorLength << std::endl;
        return -1;
    }

    int64_t maxVectorsPerRow = 0;
    for (size_t i = 0; i + 1 < rowOffsets.size(); ++i) {
        maxVectorsPerRow = std::max<int64_t>(
            maxVectorsPerRow,
            static_cast<int64_t>(rowOffsets[i + 1]) - rowOffsets[i]);
    }

    const SpmmTilingConfig tiling =
        SelectSpmmTilingConfig(maxVectorsPerRow, NOriginal);
    const int64_t paddedN64 = GetSpmmPaddedN(NOriginal, tiling);
    if (paddedN64 <= 0 || paddedN64 > std::numeric_limits<int32_t>::max()) {
        std::cerr << "Invalid padded N" << std::endl;
        return -1;
    }
    const int32_t NKernel = static_cast<int32_t>(paddedN64);

    std::cout << "SPMM data directory: " << dataDir << '\n'
              << "max_vectors_per_row=" << maxVectorsPerRow << '\n'
              << "dispatch=" << tiling.variant_name
              << ", runtime_kernel=" << tiling.kernel_name
              << ", AIC_N_BATCH=" << tiling.aic_n_batch
              << ", SPARSE_K_TILE=" << tiling.sparse_k_tile
              << ", B_PACK_COLS="
              << tiling.b_pack_n_batch * SPMM_1D_VECTOR_LENGTH
              << std::endl;

    int64_t runtimeCoreCount = 0;
    aclrtStream stream = nullptr;
    aclsparseHandle_t handle = nullptr;
    CALL_RT(aclInit(nullptr));
    CALL_RT(aclrtSetDevice(deviceId));
    CALL_RT(aclGetDeviceCapability(
        static_cast<uint32_t>(deviceId), ACL_DEVICE_INFO_AI_CORE_NUM,
        &runtimeCoreCount));
    if (runtimeCoreCount <= 0) {
        std::cerr << "Invalid runtime AI Core count" << std::endl;
        return -1;
    }
    CALL_SPARSE(aclsparseCreate(&handle));
    CALL_SPARSE(aclsparseGetStream(handle, &stream));

    const int64_t rowBlocks = M / SPMM_1D_VECTOR_LENGTH;
    const int64_t groupDim = std::min(rowBlocks, runtimeCoreCount);
    const int64_t maxRowKRound = SpmmAlignUp(maxVectorsPerRow, 16);
    const int64_t bPackColumns =
        static_cast<int64_t>(tiling.b_pack_n_batch) * SPMM_1D_VECTOR_LENGTH;
    int64_t slotStrideElements = 0;
    int64_t perCoreElements = 0;
    int64_t totalWorkspaceElements = 0;
    if (maxRowKRound < 0 ||
        !CheckedMultiplyInt64(maxRowKRound, bPackColumns, &slotStrideElements) ||
        !CheckedMultiplyInt64(
            SPMM_1D_BPACK_PIPE_DEPTH, slotStrideElements, &perCoreElements) ||
        !CheckedMultiplyInt64(groupDim, perCoreElements, &totalWorkspaceElements)) {
        std::cerr << "Workspace size overflow" << std::endl;
        return -1;
    }

    size_t bInputCount = 0;
    size_t bKernelCount = 0;
    size_t cReferenceCount = 0;
    size_t cKernelCount = 0;
    if (!CheckedMultiplySize(static_cast<size_t>(K), NOriginal, &bInputCount) ||
        !CheckedMultiplySize(static_cast<size_t>(K), NKernel, &bKernelCount) ||
        !CheckedMultiplySize(static_cast<size_t>(M), NOriginal, &cReferenceCount) ||
        !CheckedMultiplySize(static_cast<size_t>(M), NKernel, &cKernelCount)) {
        std::cerr << "Matrix size overflow" << std::endl;
        return -1;
    }

    const size_t bInputBytes = bInputCount * sizeof(__fp16);
    const size_t bKernelBytes = bKernelCount * sizeof(__fp16);
    const size_t cReferenceBytes = cReferenceCount * sizeof(float);
    const size_t cKernelBytes = cKernelCount * sizeof(float);
    size_t workspaceBytes =
        static_cast<size_t>(totalWorkspaceElements) * sizeof(__fp16);
    workspaceBytes = ((workspaceBytes + 511) / 512) * 512;
    if (workspaceBytes == 0) {
        workspaceBytes = 512;
    }

    __fp16 *hostB = nullptr;
    float *hostReference = nullptr;
    float *hostOutput = nullptr;
    CALL_RT(aclrtMallocHost(reinterpret_cast<void **>(&hostB), bKernelBytes));
    std::memset(hostB, 0, bKernelBytes);
    if (verifyLevel > 0) {
        CALL_RT(aclrtMallocHost(
            reinterpret_cast<void **>(&hostReference), cReferenceBytes));
        CALL_RT(aclrtMallocHost(
            reinterpret_cast<void **>(&hostOutput), cKernelBytes));
        std::memset(hostOutput, 0, cKernelBytes);
    }

    if (NKernel == NOriginal) {
        ReadFp16(
            (std::filesystem::path(dataDir) / "B_dense.bin").string(),
            hostB,
            bInputCount);
    } else {
        __fp16 *inputB = nullptr;
        CALL_RT(aclrtMallocHost(reinterpret_cast<void **>(&inputB), bInputBytes));
        ReadFp16(
            (std::filesystem::path(dataDir) / "B_dense.bin").string(),
            inputB,
            bInputCount);
        for (int32_t row = 0; row < K; ++row) {
            std::memcpy(
                hostB + static_cast<int64_t>(row) * NKernel,
                inputB + static_cast<int64_t>(row) * NOriginal,
                static_cast<size_t>(NOriginal) * sizeof(__fp16));
        }
        CALL_RT(aclrtFreeHost(inputB));
    }
    if (verifyLevel > 0) {
        ReadFloat32(
            (std::filesystem::path(dataDir) / "C_dense.bin").string(),
            hostReference,
            cReferenceCount);
    }

    __fp16 *deviceValues = nullptr;
    int32_t *deviceColumnIndices = nullptr;
    int32_t *deviceRowOffsets = nullptr;
    __fp16 *deviceB = nullptr;
    float *deviceC = nullptr;
    __fp16 *deviceWorkspace = nullptr;

    const size_t valuesBytes = values.size() * sizeof(__fp16);
    const size_t columnsBytes = columnIndices.size() * sizeof(int32_t);
    const size_t offsetsBytes = rowOffsets.size() * sizeof(int32_t);
    CALL_RT(aclrtMalloc(
        reinterpret_cast<void **>(&deviceValues), valuesBytes,
        ACL_MEM_MALLOC_HUGE_FIRST));
    CALL_RT(aclrtMalloc(
        reinterpret_cast<void **>(&deviceColumnIndices), columnsBytes,
        ACL_MEM_MALLOC_HUGE_FIRST));
    CALL_RT(aclrtMalloc(
        reinterpret_cast<void **>(&deviceRowOffsets), offsetsBytes,
        ACL_MEM_MALLOC_HUGE_FIRST));
    CALL_RT(aclrtMalloc(
        reinterpret_cast<void **>(&deviceB), bKernelBytes,
        ACL_MEM_MALLOC_HUGE_FIRST));
    CALL_RT(aclrtMalloc(
        reinterpret_cast<void **>(&deviceC), cKernelBytes,
        ACL_MEM_MALLOC_HUGE_FIRST));
    CALL_RT(aclrtMalloc(
        reinterpret_cast<void **>(&deviceWorkspace), workspaceBytes,
        ACL_MEM_MALLOC_HUGE_FIRST));

    CALL_RT(aclrtMemcpy(
        deviceValues, valuesBytes, values.data(), valuesBytes,
        ACL_MEMCPY_HOST_TO_DEVICE));
    CALL_RT(aclrtMemcpy(
        deviceColumnIndices, columnsBytes, columnIndices.data(), columnsBytes,
        ACL_MEMCPY_HOST_TO_DEVICE));
    CALL_RT(aclrtMemcpy(
        deviceRowOffsets, offsetsBytes, rowOffsets.data(), offsetsBytes,
        ACL_MEMCPY_HOST_TO_DEVICE));
    CALL_RT(aclrtMemcpy(
        deviceB, bKernelBytes, hostB, bKernelBytes,
        ACL_MEMCPY_HOST_TO_DEVICE));
    CALL_RT(aclrtMemset(deviceC, cKernelBytes, 0, cKernelBytes));

    const int launchCount = verifyLevel == 0 ? 21 : 1;
    std::cout << "Kernel start: launches=" << launchCount << std::endl;
    for (int launch = 0; launch < launchCount; ++launch) {
        CALL_SPARSE(aclsparseSpmm_1d(
            handle,
            M,
            NKernel,
            K,
            vectorLength,
            deviceValues,
            maxVectorsPerRow,
            deviceColumnIndices,
            deviceRowOffsets,
            deviceB,
            deviceC,
            static_cast<int64_t>(workspaceBytes / sizeof(__fp16)),
            deviceWorkspace));
    }
    CALL_RT(aclrtSynchronizeStream(stream));

    if (const char *holdEnv = std::getenv("SPMM_MEMORY_HOLD_MS")) {
        const int holdMs = std::atoi(holdEnv);
        if (holdMs > 0 && holdMs <= 60000) {
            std::this_thread::sleep_for(std::chrono::milliseconds(holdMs));
        }
    }

    bool passed = true;
    if (verifyLevel > 0) {
        CALL_RT(aclrtMemcpy(
            hostOutput, cKernelBytes, deviceC, cKernelBytes,
            ACL_MEMCPY_DEVICE_TO_HOST));
        VerificationMetrics metrics {};
        passed = VerifyColumnMajorOutput(
            hostOutput,
            hostReference,
            M,
            NOriginal,
            K,
            verifyLevel >= 2 ? 64 : 16,
            &metrics);
    }

    CALL_RT(aclrtFree(deviceValues));
    CALL_RT(aclrtFree(deviceColumnIndices));
    CALL_RT(aclrtFree(deviceRowOffsets));
    CALL_RT(aclrtFree(deviceB));
    CALL_RT(aclrtFree(deviceC));
    CALL_RT(aclrtFree(deviceWorkspace));
    CALL_RT(aclrtFreeHost(hostB));
    if (hostReference != nullptr) {
        CALL_RT(aclrtFreeHost(hostReference));
    }
    if (hostOutput != nullptr) {
        CALL_RT(aclrtFreeHost(hostOutput));
    }
    CALL_SPARSE(aclsparseDestroy(handle));
    CALL_RT(aclrtResetDevice(deviceId));
    CALL_RT(aclFinalize());

    std::cout << "Kernel end: " << (passed ? "PASS" : "FAIL") << std::endl;
    return passed ? 0 : -1;
}
