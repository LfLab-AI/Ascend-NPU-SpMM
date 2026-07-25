// Copyright (c) 2026 AscSpMM Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef ACLSPARSE_SPMM_1D_INTERNAL_H_
#define ACLSPARSE_SPMM_1D_INTERNAL_H_

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

struct SpmmTilingConfig {
    int64_t max_vectors_limit;
    int32_t aic_n_batch;
    int32_t sparse_k_tile;
    int32_t b_pack_n_batch;
    const char *kernel_name;
    const char *binary_name;
};

constexpr int32_t SPMM_1D_VECTOR_LENGTH = 16;
constexpr int32_t SPMM_1D_BPACK_512_N_BATCH = 32;
constexpr int32_t SPMM_1D_BPACK_1024_N_BATCH = 64;
constexpr int32_t SPMM_1D_BPACK_PIPE_DEPTH = 2;
constexpr int64_t SPMM_1D_AUTO_AIC16_MAX_VECTORS = 160;
constexpr int64_t SPMM_1D_AUTO_BPACK512_MAX_N = 1024;
constexpr int64_t SPMM_1D_WORKSPACE_ALIGNMENT_BYTES = 512;

enum class SpmmTilingMode {
    Auto,
    Baseline,
    Aic8K256Bpack512,
    Aic16K128Bpack512,
    Aic16K128Bpack1024
};

inline const char *SpmmTilingModeName(SpmmTilingMode mode)
{
    switch (mode) {
        case SpmmTilingMode::Auto:
            return "auto";
        case SpmmTilingMode::Baseline:
            return "baseline";
        case SpmmTilingMode::Aic8K256Bpack512:
            return "aic8_bpack512";
        case SpmmTilingMode::Aic16K128Bpack512:
            return "aic16_bpack512";
        case SpmmTilingMode::Aic16K128Bpack1024:
            return "aic16_bpack1024";
    }
    return "invalid";
}

inline bool ParseSpmmTilingMode(const char *value, SpmmTilingMode *mode)
{
    if (mode == nullptr || value == nullptr || value[0] == '\0' || std::strcmp(value, "auto") == 0) {
        if (mode != nullptr) {
            *mode = SpmmTilingMode::Auto;
        }
        return mode != nullptr;
    }
    if (std::strcmp(value, "baseline") == 0 || std::strcmp(value, "off") == 0 ||
        std::strcmp(value, "0") == 0) {
        *mode = SpmmTilingMode::Baseline;
        return true;
    }
    if (std::strcmp(value, "aic8_bpack512") == 0) {
        *mode = SpmmTilingMode::Aic8K256Bpack512;
        return true;
    }
    if (std::strcmp(value, "aic16_bpack512") == 0 || std::strcmp(value, "512") == 0) {
        *mode = SpmmTilingMode::Aic16K128Bpack512;
        return true;
    }
    if (std::strcmp(value, "aic16_bpack1024") == 0) {
        *mode = SpmmTilingMode::Aic16K128Bpack1024;
        return true;
    }
    return false;
}

inline bool ResolveSpmmTilingModeFromEnvironment(SpmmTilingMode *mode)
{
    if (mode == nullptr) {
        return false;
    }

    const char *value = std::getenv("ACLSPARSE_SPMM_1D_TILING_MODE");
    if (value == nullptr || value[0] == '\0') {
        value = std::getenv("SPMM_TILING_MODE");
    }
    if (value != nullptr && value[0] != '\0') {
        return ParseSpmmTilingMode(value, mode);
    }

    // Compatibility with commands emitted by the standalone development tree.
    value = std::getenv("SPMM_AIC16_B_PACK_COLS");
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "auto") == 0) {
        *mode = SpmmTilingMode::Auto;
        return true;
    }
    if (std::strcmp(value, "off") == 0 || std::strcmp(value, "0") == 0) {
        *mode = SpmmTilingMode::Baseline;
        return true;
    }
    if (std::strcmp(value, "512") == 0) {
        *mode = SpmmTilingMode::Aic16K128Bpack512;
        return true;
    }
    return false;
}

inline SpmmTilingConfig SelectSpmmTilingConfig(
    int64_t maxVectorsPerRow,
    int64_t nColumns,
    SpmmTilingMode mode = SpmmTilingMode::Auto)
{
    if (mode == SpmmTilingMode::Baseline) {
        return {256, 8, 256, SPMM_1D_BPACK_1024_N_BATCH,
                "spmm_1d_kernel_aic8_ktile256", "spmm_1d_kernel_aic8_ktile256.o"};
    }
    if (mode == SpmmTilingMode::Aic8K256Bpack512) {
        return {256, 8, 256, SPMM_1D_BPACK_512_N_BATCH,
                "spmm_1d_kernel_aic8_ktile256_bpack512",
                "spmm_1d_kernel_aic8_ktile256_bpack512.o"};
    }
    if (mode == SpmmTilingMode::Aic16K128Bpack1024 ||
        (mode == SpmmTilingMode::Auto &&
         maxVectorsPerRow <= SPMM_1D_AUTO_AIC16_MAX_VECTORS &&
         nColumns > SPMM_1D_AUTO_BPACK512_MAX_N)) {
        return {SPMM_1D_AUTO_AIC16_MAX_VECTORS, 16, 128, SPMM_1D_BPACK_1024_N_BATCH,
                "spmm_1d_kernel_aic16_ktile128_bpack1024",
                "spmm_1d_kernel_aic16_ktile128_bpack1024.o"};
    }
    if (mode == SpmmTilingMode::Aic16K128Bpack512 ||
        (mode == SpmmTilingMode::Auto &&
         maxVectorsPerRow <= SPMM_1D_AUTO_AIC16_MAX_VECTORS &&
         nColumns <= SPMM_1D_AUTO_BPACK512_MAX_N)) {
        return {SPMM_1D_AUTO_AIC16_MAX_VECTORS, 16, 128, SPMM_1D_BPACK_512_N_BATCH,
                "spmm_1d_kernel_aic16_ktile128_bpack512",
                "spmm_1d_kernel_aic16_ktile128_bpack512.o"};
    }

    if (maxVectorsPerRow <= 256) {
        return {256, 8, 256, SPMM_1D_BPACK_1024_N_BATCH,
                "spmm_1d_kernel_aic8_ktile256", "spmm_1d_kernel_aic8_ktile256.o"};
    }
    if (maxVectorsPerRow <= 512) {
        return {512, 4, 512, SPMM_1D_BPACK_1024_N_BATCH,
                "spmm_1d_kernel_aic4_ktile512", "spmm_1d_kernel_aic4_ktile512.o"};
    }
    if (maxVectorsPerRow <= 1024) {
        return {1024, 2, 1024, SPMM_1D_BPACK_1024_N_BATCH,
                "spmm_1d_kernel_aic2_ktile1024", "spmm_1d_kernel_aic2_ktile1024.o"};
    }
    return {std::numeric_limits<int64_t>::max(), 1, 2048, SPMM_1D_BPACK_1024_N_BATCH,
            "spmm_1d_kernel_aic1_ktile2048", "spmm_1d_kernel_aic1_ktile2048.o"};
}

inline int64_t SpmmAlignUp(int64_t value, int64_t alignment)
{
    if (value < 0 || alignment <= 0 || value > std::numeric_limits<int64_t>::max() - (alignment - 1)) {
        return -1;
    }
    return ((value + alignment - 1) / alignment) * alignment;
}

inline int64_t GetSpmmPaddedN(int64_t n, const SpmmTilingConfig &tiling)
{
    return SpmmAlignUp(n, static_cast<int64_t>(tiling.aic_n_batch) * SPMM_1D_VECTOR_LENGTH);
}

#endif  // ACLSPARSE_SPMM_1D_INTERNAL_H_
