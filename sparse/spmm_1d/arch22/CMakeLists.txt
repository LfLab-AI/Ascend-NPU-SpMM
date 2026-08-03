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

function(add_spmm_1d_kernel_family kernel_name family_define)
    set(aic_object ${SPMM_1D_KERNEL_OUTPUT_DIR}/${kernel_name}_aic.o)
    set(aiv_object ${SPMM_1D_KERNEL_OUTPUT_DIR}/${kernel_name}_aiv.o)
    set(kernel_binary ${SPMM_1D_KERNEL_OUTPUT_DIR}/${kernel_name}.o)

    set(common_options
        -std=c++17
        -c
        -x cce
        -O2
        --cce-aicore-only
        -DASCEND910B3
        -DSPMM_KERNEL_NAME=${kernel_name}
        -D${family_define}=1
        ${SPMM_1D_CCE_INCLUDE_OPTIONS}
    )

    add_custom_command(
        OUTPUT ${aic_object}
        COMMAND ${SPMM_1D_CCEC} ${common_options}
                --cce-aicore-arch=dav-c220-cube
                ${SPMM_1D_KERNEL_SOURCE} -o ${aic_object}
        DEPENDS
            ${SPMM_1D_KERNEL_SOURCE}
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_kernel_variant.inc
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_tiling_keys.h
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_kernel_utils.h
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_fp16_utils.h
        VERBATIM
    )

    add_custom_command(
        OUTPUT ${aiv_object}
        COMMAND ${SPMM_1D_CCEC} ${common_options}
                --cce-aicore-arch=dav-c220-vec
                ${SPMM_1D_KERNEL_SOURCE} -o ${aiv_object}
        DEPENDS
            ${SPMM_1D_KERNEL_SOURCE}
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_kernel_variant.inc
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_tiling_keys.h
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_kernel_utils.h
            ${CMAKE_CURRENT_SOURCE_DIR}/internal/spmm_1d_fp16_utils.h
        VERBATIM
    )

    add_custom_command(
        OUTPUT ${kernel_binary}
        COMMAND ${SPMM_1D_LLD} -m aicorelinux -Ttext=0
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

# Build one workspace kernel family and one direct-gather kernel family. The
# tiling-key dispatch occurs once at kernel entry.
add_spmm_1d_kernel_family(
    spmm_1d_kernel_workspace_unified SPMM_KERNEL_FAMILY_WORKSPACE)
add_spmm_1d_kernel_family(
    spmm_1d_kernel_direct SPMM_KERNEL_FAMILY_DIRECT)

add_custom_target(spmm_1d_kernels ALL DEPENDS ${SPMM_1D_KERNEL_BINARIES})

install(FILES ${SPMM_1D_KERNEL_BINARIES}
    DESTINATION lib64/spmm_1d_kernels
)
