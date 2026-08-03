#ifndef ACLSPARSE_SPMM_1D_INTERNAL_H_
#define ACLSPARSE_SPMM_1D_INTERNAL_H_

#include <cstdint>
#include <limits>

#include "internal/spmm_1d_tiling_keys.h"

struct SpmmTilingConfig {
    int32_t aic_n_batch;
    int32_t sparse_k_tile;
    int32_t b_pack_n_batch;
    int32_t tiling_key;
    const char *variant_name;
    const char *kernel_name;
    const char *binary_name;
};

constexpr int32_t SPMM_1D_VECTOR_LENGTH = 16;
constexpr int32_t SPMM_1D_BPACK_512_N_BATCH = 32;
constexpr int32_t SPMM_1D_BPACK_1024_N_BATCH = 64;
constexpr int32_t SPMM_1D_BPACK_2048_N_BATCH = 128;
constexpr int32_t SPMM_1D_BPACK_PIPE_DEPTH = 2;
constexpr int64_t SPMM_1D_SMALL_ROW_MAX_VECTORS = 160;
constexpr int64_t SPMM_1D_N_PANEL_512_COLUMNS = 512;
constexpr int64_t SPMM_1D_N_PANEL_1024_COLUMNS = 1024;
constexpr int64_t SPMM_1D_HALF_AIC32_TILE_COLUMNS = 256;
constexpr int64_t SPMM_1D_WORKSPACE_ALIGNMENT_BYTES = 512;

constexpr const char *SPMM_1D_WORKSPACE_KERNEL_NAME =
    "spmm_1d_kernel_workspace_unified";
constexpr const char *SPMM_1D_WORKSPACE_BINARY_NAME =
    "spmm_1d_kernel_workspace_unified.o";
constexpr const char *SPMM_1D_DIRECT_KERNEL_NAME =
    "spmm_1d_kernel_direct";
constexpr const char *SPMM_1D_DIRECT_BINARY_NAME =
    "spmm_1d_kernel_direct.o";

inline SpmmTilingConfig MakeWorkspaceTiling(
    int32_t aicNBatch,
    int32_t sparseKTile,
    int32_t bPackNBatch,
    int32_t tilingKey,
    const char *variantName)
{
    return {
        aicNBatch,
        sparseKTile,
        bPackNBatch,
        tilingKey,
        variantName,
        SPMM_1D_WORKSPACE_KERNEL_NAME,
        SPMM_1D_WORKSPACE_BINARY_NAME,
    };
}

inline SpmmTilingConfig MakeDirectTiling(
    int32_t aicNBatch,
    int32_t sparseKTile,
    int32_t bPackNBatch,
    int32_t tilingKey,
    const char *variantName)
{
    return {
        aicNBatch,
        sparseKTile,
        bPackNBatch,
        tilingKey,
        variantName,
        SPMM_1D_DIRECT_KERNEL_NAME,
        SPMM_1D_DIRECT_BINARY_NAME,
    };
}

inline int64_t SpmmCeilDivPositive(int64_t value, int64_t divisor)
{
    if (value <= 0 || divisor <= 0) {
        return 0;
    }
    return value / divisor + ((value % divisor) != 0 ? 1 : 0);
}

inline SpmmTilingConfig SelectSpmmProductionTilingConfig(
    int64_t maxVectorsPerRow,
    int64_t nColumns)
{
    /*
     * N is classified by the number of 512- and 1024-column panels.  Each
     * condition therefore represents a width range and also covers nearby
     * non-power-of-two shapes.
     */
    const int64_t nPack512Panels = SpmmCeilDivPositive(
        nColumns, SPMM_1D_N_PANEL_512_COLUMNS);
    const int64_t nPack1024Panels = SpmmCeilDivPositive(
        nColumns, SPMM_1D_N_PANEL_1024_COLUMNS);

    const bool one512Panel = (nPack512Panels == 1);
    const bool one1024Panel = (nPack1024Panels == 1);
    const bool two1024Panels = (nPack1024Panels == 2);
    const bool fourOrFewer1024Panels =
        (nPack1024Panels >= 1 && nPack1024Panels <= 4);
    const bool fourToEight1024Panels =
        (nPack1024Panels >= 4 && nPack1024Panels <= 8);
    const bool fiveToEight1024Panels =
        (nPack1024Panels >= 5 && nPack1024Panels <= 8);
    const bool atLeastHalf512Tile =
        nColumns > SPMM_1D_HALF_AIC32_TILE_COLUMNS;

    // Tiling policy for one 512-column panel.
    if (one512Panel && atLeastHalf512Tile) {
        if (maxVectorsPerRow <= 16) {
            return MakeWorkspaceTiling(
                32, 64, SPMM_1D_BPACK_512_N_BATCH,
                SPMM_TILING_AIVPP_L0CPP_P32_AIC32_K64_BPACK512,
                "aic32_ktile64_bpack512_aivpp_l0cpp_p32");
        }
        if (maxVectorsPerRow <= 32) {
            return MakeWorkspaceTiling(
                32, 64, SPMM_1D_BPACK_512_N_BATCH,
                SPMM_TILING_AIVPP_L0CPP_AIC32_K64_BPACK512,
                "aic32_ktile64_bpack512_aivpp_l0cpp");
        }
        if (maxVectorsPerRow <= 64) {
            return MakeWorkspaceTiling(
                16, 128, SPMM_1D_BPACK_512_N_BATCH,
                SPMM_TILING_AIVPP_AIC16_K128_BPACK512,
                "aic16_ktile128_bpack512_aivpp");
        }
        if (maxVectorsPerRow <= 128) {
            return MakeWorkspaceTiling(
                16, 128, SPMM_1D_BPACK_512_N_BATCH,
                SPMM_TILING_AIVPP_L0CPP_P32_AIC16_K128_BPACK512,
                "aic16_ktile128_bpack512_aivpp_l0cpp_p32");
        }
        if (maxVectorsPerRow <= 256 || maxVectorsPerRow > 1024) {
            return MakeWorkspaceTiling(
                32, 64, SPMM_1D_BPACK_512_N_BATCH,
                SPMM_TILING_AIVPP_L0CPP_P32_AIC32_K64_BPACK512,
                "aic32_ktile64_bpack512_aivpp_l0cpp_p32");
        }
    }

    // Very short rows use direct gather for two 1024-column panels.
    if (two1024Panels && maxVectorsPerRow <= 40) {
        return MakeDirectTiling(
            64, 32, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_DIRECT_AIC64_K32,
            "aic64_ktile32_direct");
    }

    // Use direct sparse gather for short rows with up to four panels.
    if (nColumns >= SPMM_1D_N_PANEL_1024_COLUMNS &&
        fourOrFewer1024Panels && maxVectorsPerRow <= 32) {
        return MakeDirectTiling(
            64, 32, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_DIRECT_AIC64_K32,
            "aic64_ktile32_direct");
    }

    // Use two 512-column packed panels for this width range.
    if (one1024Panel && nPack512Panels == 2 &&
        maxVectorsPerRow > 32 && maxVectorsPerRow <= 128) {
        return MakeWorkspaceTiling(
            32, 64, SPMM_1D_BPACK_512_N_BATCH,
            SPMM_TILING_AIVPP_L0CPP_P32_AIC32_K64_BPACK512,
            "aic32_ktile64_bpack512_aivpp_l0cpp_p32");
    }

    if (two1024Panels &&
        maxVectorsPerRow > 40 && maxVectorsPerRow <= 64) {
        return MakeWorkspaceTiling(
            32, 64, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_L0CPP_AIC32_K64_BPACK1024,
            "aic32_ktile64_bpack1024_l0cpp");
    }
    if (two1024Panels &&
        maxVectorsPerRow > 64 && maxVectorsPerRow <= 256) {
        return MakeWorkspaceTiling(
            16, 128, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_AIVPP_L0CPP_P32_AIC16_K128_BPACK1024,
            "aic16_ktile128_bpack1024_aivpp_l0cpp_p32");
    }

    // Fused AIV panel and L0C pipelines for medium and large N.
    if (fourToEight1024Panels &&
        maxVectorsPerRow > 160 && maxVectorsPerRow <= 1024) {
        return MakeWorkspaceTiling(
            16, 128, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_AIVPP_L0CPP_P32_AIC16_K128_BPACK1024,
            "aic16_ktile128_bpack1024_aivpp_l0cpp_p32");
    }
    if (fourToEight1024Panels &&
        maxVectorsPerRow > 32 && maxVectorsPerRow <= 160) {
        return MakeWorkspaceTiling(
            16, 128, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_AIVPP_L0CPP_AIC16_K128_BPACK1024,
            "aic16_ktile128_bpack1024_aivpp_l0cpp");
    }

    // L0C ping-pong for very short rows.
    if (fiveToEight1024Panels && maxVectorsPerRow <= 32) {
        return MakeWorkspaceTiling(
            32, 64, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_L0CPP_AIC32_K64_BPACK1024,
            "aic32_ktile64_bpack1024_l0cpp");
    }

    // Large-N policies use larger K tiles or 2048-column B packs.
    if (nPack1024Panels >= 16 &&
        maxVectorsPerRow > 256 && maxVectorsPerRow <= 512) {
        return MakeWorkspaceTiling(
            8, 256, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_AIVPP_AIC8_K256_BPACK1024,
            "aic8_ktile256_bpack1024_aivpp");
    }
    if (nPack1024Panels >= 16 &&
        maxVectorsPerRow > 512 && maxVectorsPerRow <= 2048) {
        return MakeWorkspaceTiling(
            16, 128, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_AIVPP_AIC16_K128_BPACK1024,
            "aic16_ktile128_bpack1024_aivpp");
    }
    if (nPack1024Panels >= 16 &&
        maxVectorsPerRow > 32 && maxVectorsPerRow <= 256) {
        return MakeWorkspaceTiling(
            16, 128, SPMM_1D_BPACK_2048_N_BATCH,
            SPMM_TILING_AIVPP_AIC16_K128_BPACK2048,
            "aic16_ktile128_bpack2048_aivpp");
    }

    // Tiling policies for mid-range large-N shapes.
    if (nPack1024Panels >= 8 &&
        maxVectorsPerRow >= 96 && maxVectorsPerRow <= 160) {
        return MakeWorkspaceTiling(
            16, 128, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_AIVPP_AIC16_K128_BPACK1024,
            "aic16_ktile128_bpack1024_aivpp");
    }
    if (nPack1024Panels >= 8 &&
        maxVectorsPerRow > 160 && maxVectorsPerRow <= 256) {
        return MakeWorkspaceTiling(
            8, 256, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_AIVPP_AIC8_K256_BPACK1024,
            "aic8_ktile256_bpack1024_aivpp");
    }

    if (maxVectorsPerRow <= SPMM_1D_SMALL_ROW_MAX_VECTORS) {
        if (nPack1024Panels <= 1) {
            return MakeWorkspaceTiling(
                16, 128, SPMM_1D_BPACK_512_N_BATCH,
                SPMM_TILING_WORKSPACE_AIC16_K128_BPACK512,
                "aic16_ktile128_bpack512");
        }
        return MakeWorkspaceTiling(
            16, 128, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_WORKSPACE_AIC16_K128_BPACK1024,
            "aic16_ktile128_bpack1024");
    }

    if (maxVectorsPerRow <= 256) {
        return MakeWorkspaceTiling(
            8, 256, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_WORKSPACE_AIC8_K256_BPACK1024,
            "aic8_ktile256");
    }
    if (maxVectorsPerRow <= 512) {
        return MakeWorkspaceTiling(
            4, 512, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_WORKSPACE_AIC4_K512_BPACK1024,
            "aic4_ktile512");
    }
    if (maxVectorsPerRow <= 1024) {
        return MakeWorkspaceTiling(
            2, 1024, SPMM_1D_BPACK_1024_N_BATCH,
            SPMM_TILING_WORKSPACE_AIC2_K1024_BPACK1024,
            "aic2_ktile1024");
    }
    return MakeWorkspaceTiling(
        1, 2048, SPMM_1D_BPACK_1024_N_BATCH,
        SPMM_TILING_WORKSPACE_AIC1_K2048_BPACK1024,
        "aic1_ktile2048");
}

inline SpmmTilingConfig SelectSpmmTilingConfig(
    int64_t maxVectorsPerRow,
    int64_t nColumns)
{
    return SelectSpmmProductionTilingConfig(maxVectorsPerRow, nColumns);
}

inline int64_t SpmmAlignUp(int64_t value, int64_t alignment)
{
    if (value < 0 || alignment <= 0 ||
        value > std::numeric_limits<int64_t>::max() - (alignment - 1)) {
        return -1;
    }
    return ((value + alignment - 1) / alignment) * alignment;
}

inline int64_t GetSpmmPaddedN(int64_t n, const SpmmTilingConfig &tiling)
{
    return SpmmAlignUp(
        n,
        static_cast<int64_t>(tiling.aic_n_batch) * SPMM_1D_VECTOR_LENGTH);
}

#endif  // ACLSPARSE_SPMM_1D_INTERNAL_H_
