# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

if(NOT SPMM_1D_SUPPORTED_SOC)
    message(FATAL_ERROR "spmm_1d/arch22 test supports Ascend 910B/910_93 only; SOC_VERSION=${SOC_VERSION}")
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(SPMM_1D_TEST_OUTPUT_DIR ${CMAKE_BINARY_DIR}/test/spmm_1d)
set(SPMM_1D_TEST_DATA_DIR ${SPMM_1D_TEST_OUTPUT_DIR}/data)
set(SPMM_1D_TEST_DATA_STAMP ${SPMM_1D_TEST_DATA_DIR}/.generated)

add_custom_command(
    OUTPUT ${SPMM_1D_TEST_DATA_STAMP}
    COMMAND ${CMAKE_COMMAND} -E rm -rf ${SPMM_1D_TEST_DATA_DIR}
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_ci_data.py
            --output ${SPMM_1D_TEST_DATA_DIR}
    COMMAND ${CMAKE_COMMAND} -E touch ${SPMM_1D_TEST_DATA_STAMP}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_ci_data.py
    COMMENT "Generating deterministic vector-CSR data for spmm_1d_test"
    VERBATIM
)
add_custom_target(spmm_1d_test_data DEPENDS ${SPMM_1D_TEST_DATA_STAMP})

add_executable(spmm_1d_test
    ${CMAKE_CURRENT_SOURCE_DIR}/spmm_1d_test.cpp
)
set_target_properties(spmm_1d_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${SPMM_1D_TEST_OUTPUT_DIR}
)
add_dependencies(spmm_1d_test spmm_1d_test_data spmm_1d_kernels)

target_compile_features(spmm_1d_test PRIVATE cxx_std_17)
target_compile_definitions(spmm_1d_test PRIVATE
    SPMM_TEST_DATA_DIR="${SPMM_1D_TEST_DATA_DIR}"
    ASCEND910B3
    SPMM_ENABLE_DEBUG=${SPMM_1D_ENABLE_DEBUG_VALUE}
)
target_include_directories(spmm_1d_test PRIVATE
    ${ASCEND_ACL_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/sparse/spmm_1d/arch22
    ${CMAKE_SOURCE_DIR}/sparse/spmm_1d/arch22/internal
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/utils
    ${ASCEND_CANN_PACKAGE_PATH}/include
)
target_link_directories(spmm_1d_test PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
)
target_link_libraries(spmm_1d_test PRIVATE
    ${OPS_SPARSE}
    ascendcl
    runtime
    pthread
)
