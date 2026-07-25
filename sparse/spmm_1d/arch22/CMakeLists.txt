# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

set(SPMM_1D_HOST_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/spmm_1d_host.cpp
)
if(NOT EXISTS ${CMAKE_SOURCE_DIR}/sparse/common/aclsparse_auxiliary.cpp)
    list(APPEND SPMM_1D_HOST_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_handle_compat.cpp
    )
endif()
set(SPMM_1D_HOST_SOURCES ${SPMM_1D_HOST_SOURCES} PARENT_SCOPE)

if(NOT SPMM_1D_SUPPORTED_SOC)
    message(FATAL_ERROR "spmm_1d/arch22 supports Ascend 910B and Ascend 910_93 only; SOC_VERSION=${SOC_VERSION}")
endif()

find_program(SPMM_1D_CCEC ccec
    HINTS
        ${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec_compiler/bin
        ${ASCEND_CANN_PACKAGE_PATH}/compiler/bin
        ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/ccec_compiler/bin
)
find_program(SPMM_1D_LLD ld.lld
    HINTS
        ${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec_compiler/bin
        ${ASCEND_CANN_PACKAGE_PATH}/compiler/bin
        ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/ccec_compiler/bin
)
if(NOT SPMM_1D_CCEC)
    message(FATAL_ERROR "spmm_1d: ccec was not found under ASCEND_CANN_PACKAGE_PATH or PATH")
endif()
if(NOT SPMM_1D_LLD)
    message(FATAL_ERROR "spmm_1d: ld.lld was not found under ASCEND_CANN_PACKAGE_PATH or PATH")
endif()

set(SPMM_1D_KERNEL_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/spmm_1d_kernel.cce)
set(SPMM_1D_KERNEL_OUTPUT_DIR ${CMAKE_BINARY_DIR}/spmm_1d_kernels)
file(MAKE_DIRECTORY ${SPMM_1D_KERNEL_OUTPUT_DIR})

set(SPMM_1D_CCE_INCLUDE_OPTIONS
    -I${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/tikcfw
    -I${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/tikcfw/interface
    -I${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/tikcfw/impl
    -I${CMAKE_CURRENT_SOURCE_DIR}
)

set(SPMM_1D_KERNEL_BINARIES "")

function(add_spmm_1d_kernel_variant variant_name aic_n_batch sparse_k_tile b_pack_n_batch)
    set(aic_object ${SPMM_1D_KERNEL_OUTPUT_DIR}/${variant_name}_aic.o)
    set(aiv_object ${SPMM_1D_KERNEL_OUTPUT_DIR}/${variant_name}_aiv.o)
    set(kernel_binary ${SPMM_1D_KERNEL_OUTPUT_DIR}/${variant_name}.o)

    set(common_options
        -std=c++17
        -c
        -x cce
        -O2
        --cce-aicore-only
        -DASCEND910B3
        -DSPMM_KERNEL_NAME=${variant_name}
        -DSPMM_AIC_N_BATCH=${aic_n_batch}
        -DSPMM_SPARSE_K_TILE=${sparse_k_tile}
        -DSPMM_B_PACK_N_BATCH=${b_pack_n_batch}
        -DSPMM_B_PACK_PIPE_DEPTH=2
        -DSPMM_ENABLE_DEBUG=${SPMM_1D_ENABLE_DEBUG_VALUE}
        -DSPMM_ENABLE_B_L1_LOOKAHEAD=${SPMM_1D_ENABLE_B_L1_LOOKAHEAD_VALUE}
        ${SPMM_1D_CCE_INCLUDE_OPTIONS}
    )

    add_custom_command(
        OUTPUT ${aic_object}
        COMMAND ${SPMM_1D_CCEC} ${common_options}
                --cce-aicore-arch=dav-c220-cube
                ${SPMM_1D_KERNEL_SOURCE} -o ${aic_object}
        DEPENDS
            ${SPMM_1D_KERNEL_SOURCE}
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_kernel_utils.h
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_fp16_utils.h
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_fp32_utils.h
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_types.h
        VERBATIM
    )

    add_custom_command(
        OUTPUT ${aiv_object}
        COMMAND ${SPMM_1D_CCEC} ${common_options}
                --cce-aicore-arch=dav-c220-vec
                ${SPMM_1D_KERNEL_SOURCE} -o ${aiv_object}
        DEPENDS
            ${SPMM_1D_KERNEL_SOURCE}
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_kernel_utils.h
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_fp16_utils.h
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_fp32_utils.h
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_types.h
        VERBATIM
    )

    add_custom_command(
        OUTPUT ${kernel_binary}
        COMMAND ${SPMM_1D_LLD} -m aicorelinux -Ttext=0 -z separate-code
                ${aic_object} ${aiv_object}
                --allow-multiple-definition -static -o ${kernel_binary}
        DEPENDS ${aic_object} ${aiv_object}
        VERBATIM
    )

    set(SPMM_1D_KERNEL_BINARIES
        ${SPMM_1D_KERNEL_BINARIES} ${kernel_binary}
        PARENT_SCOPE
    )
endfunction()

# Optimized small-row variants.
add_spmm_1d_kernel_variant(spmm_1d_kernel_aic16_ktile128_bpack512 16 128 32)
add_spmm_1d_kernel_variant(spmm_1d_kernel_aic16_ktile128_bpack1024 16 128 64)
add_spmm_1d_kernel_variant(spmm_1d_kernel_aic8_ktile256_bpack512 8 256 32)

# Baseline/fallback variants.
add_spmm_1d_kernel_variant(spmm_1d_kernel_aic8_ktile256 8 256 64)
add_spmm_1d_kernel_variant(spmm_1d_kernel_aic4_ktile512 4 512 64)
add_spmm_1d_kernel_variant(spmm_1d_kernel_aic2_ktile1024 2 1024 64)
add_spmm_1d_kernel_variant(spmm_1d_kernel_aic1_ktile2048 1 2048 64)

add_custom_target(spmm_1d_kernels ALL DEPENDS ${SPMM_1D_KERNEL_BINARIES})

install(FILES ${SPMM_1D_KERNEL_BINARIES}
    DESTINATION lib64/spmm_1d_kernels
)
