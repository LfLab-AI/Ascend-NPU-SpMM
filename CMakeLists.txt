cmake_minimum_required(VERSION 3.16.0)

project(ops_sparse VERSION 1.0.0)

if(NOT DEFINED SOC_VERSION OR SOC_VERSION STREQUAL "")
    set(SOC_VERSION ascend910b3)
endif()
string(TOLOWER "${SOC_VERSION}" SOC_VERSION_LOWER)
if(NOT SOC_VERSION_LOWER MATCHES "^ascend910b" AND
   NOT SOC_VERSION_LOWER MATCHES "^ascend910_93")
    message(FATAL_ERROR
        "Unsupported SOC_VERSION: ${SOC_VERSION}. Supported: ascend910b* and ascend910_93*")
endif()
set(NPU_ARCH "dav-2201")
set(SOC_ARCH_DIRS arch22)
set(SPMM_1D_SUPPORTED_SOC ON)
message(STATUS "SOC_VERSION=${SOC_VERSION}, NPU_ARCH=${NPU_ARCH}")

if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
endif()
find_path(ASCEND_ACL_INCLUDE_DIR
    NAMES acl/acl_base_rt.h
    HINTS
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include
)
if(NOT ASCEND_ACL_INCLUDE_DIR)
    message(FATAL_ERROR
        "Cannot find acl/acl_base_rt.h under ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH}")
endif()

set(RUN_MODE "npu" CACHE STRING "run mode: npu")
set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_LIST_DIR}/build_out" CACHE STRING "install path" FORCE)
option(ENABLE_PACKAGE "Enable build package" OFF)
option(BUILD_TEST "Build test programs" OFF)

find_package(ASC REQUIRED)
project(ops_sparse LANGUAGES ASC CXX)

set(ALL_SPARSE_SRC_FILES "")
set(SPMM_1D_HOST_SOURCES "")
set(OPS_SPARSE ops_sparse)
add_subdirectory(sparse)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type Release/Debug" FORCE)
endif()

add_library(${OPS_SPARSE} SHARED ${ALL_SPARSE_SRC_FILES})
target_compile_features(${OPS_SPARSE} PRIVATE cxx_std_17)
set_source_files_properties(${ALL_SPARSE_SRC_FILES} PROPERTIES LANGUAGE CXX)
set_source_files_properties(${SPMM_1D_HOST_SOURCES}
    PROPERTIES COMPILE_DEFINITIONS "ASCEND910B3;SPMM_1D_SUPPORTED_SOC=1")

target_include_directories(${OPS_SPARSE} PRIVATE
    ${ASCEND_ACL_INCLUDE_DIR}
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/op_common/
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/base/
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/
    ${ASCEND_CANN_PACKAGE_PATH}/include/op_common
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include/utils
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include
    ./include
    ./sparse/spmm_1d/arch22
    ./sparse/spmm_1d/arch22/internal
)

target_link_directories(${OPS_SPARSE} PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64
)
target_link_libraries(${OPS_SPARSE} PRIVATE
    tiling_api
    platform
    ascendcl
    runtime
    dl
    pthread
)

if(TARGET spmm_1d_kernels)
    add_dependencies(${OPS_SPARSE} spmm_1d_kernels)
endif()

install(TARGETS ${OPS_SPARSE} LIBRARY DESTINATION lib64)
install(FILES include/cann_ops_sparse.h DESTINATION include)

if(BUILD_TEST)
    add_subdirectory(test)
endif()

if(ENABLE_PACKAGE)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/package.cmake")
        message(FATAL_ERROR "ENABLE_PACKAGE requires cmake/package.cmake")
    endif()
    include(cmake/package.cmake)
    add_dependencies(${OPS_SPARSE} gen_ops_sparse_version_info)
    pack(${SOC_VERSION})
endif()
