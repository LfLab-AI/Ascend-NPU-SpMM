if(NOT SPMM_1D_SUPPORTED_SOC)
    message(FATAL_ERROR "spmm_1d/arch22 test supports Ascend 910B/910_93 only; SOC_VERSION=${SOC_VERSION}")
endif()

option(
    SPMM_1D_GENERATE_TEST_DATA
    "Generate the default spmm_1d dataset during the build"
    OFF
)

set(SPMM_1D_TEST_OUTPUT_DIR ${CMAKE_BINARY_DIR}/test/spmm_1d)
set(SPMM_1D_TEST_DATA_DIR ${SPMM_1D_TEST_OUTPUT_DIR}/data)

# build.sh --run enables this option. A normal build never generates data.
if(SPMM_1D_GENERATE_TEST_DATA)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)

    set(SPMM_1D_TEST_DATA_STAMP ${SPMM_1D_TEST_DATA_DIR}/.generated)
    add_custom_command(
        OUTPUT ${SPMM_1D_TEST_DATA_STAMP}
        COMMAND ${CMAKE_COMMAND} -E rm -rf ${SPMM_1D_TEST_DATA_DIR}
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/spmm_1d_gen_data.py
                4096 4096 4096 98 16 fp16 ${SPMM_1D_TEST_DATA_DIR} 64
        COMMAND ${CMAKE_COMMAND} -E touch ${SPMM_1D_TEST_DATA_STAMP}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/spmm_1d_gen_data.py
        COMMENT "Generating default spmm_1d data: M=N=K=4096, sparsity=98%"
        VERBATIM
    )
    add_custom_target(spmm_1d_test_data DEPENDS ${SPMM_1D_TEST_DATA_STAMP})
endif()

add_executable(spmm_1d_test
    ${CMAKE_CURRENT_SOURCE_DIR}/spmm_1d_test.cpp
)
set_target_properties(spmm_1d_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${SPMM_1D_TEST_OUTPUT_DIR}
)
add_dependencies(spmm_1d_test spmm_1d_kernels)
if(SPMM_1D_GENERATE_TEST_DATA)
    add_dependencies(spmm_1d_test spmm_1d_test_data)
endif()

target_compile_features(spmm_1d_test PRIVATE cxx_std_17)
target_compile_definitions(spmm_1d_test PRIVATE
    SPMM_TEST_DATA_DIR="${SPMM_1D_TEST_DATA_DIR}"
    ASCEND910B3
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
