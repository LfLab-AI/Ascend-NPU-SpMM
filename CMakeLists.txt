# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16.0)

project(ops_sparse VERSION 1.0.0)

# spmm_1d build controls. Release is the default; kernel and host must use
# identical debug instrumentation settings to keep the launch ABI contract clear.
option(SPMM_1D_ENABLE_DEBUG "Compile spmm_1d kernel debug instrumentation" OFF)
option(SPMM_1D_ENABLE_B_L1_LOOKAHEAD "Enable spmm_1d AIC B-L1 look-ahead prefetch" ON)
if(SPMM_1D_ENABLE_DEBUG)
  set(SPMM_1D_ENABLE_DEBUG_VALUE 1)
else()
  set(SPMM_1D_ENABLE_DEBUG_VALUE 0)
endif()
if(SPMM_1D_ENABLE_B_L1_LOOKAHEAD)
  set(SPMM_1D_ENABLE_B_L1_LOOKAHEAD_VALUE 1)
else()
  set(SPMM_1D_ENABLE_B_L1_LOOKAHEAD_VALUE 0)
endif()

# ========= 基本配置 =========
if(NOT DEFINED SOC_VERSION OR SOC_VERSION STREQUAL "")
  set(SOC_VERSION ascend910b3)
endif()
string(TOLOWER "${SOC_VERSION}" SOC_VERSION_LOWER)
# SOC_VERSION -> NPU_ARCH 映射（ascend910b->dav-2201, ascend950->dav-3101）
if(SOC_VERSION_LOWER MATCHES "^ascend910b")
  set(NPU_ARCH "dav-2201")
elseif(SOC_VERSION_LOWER MATCHES "^ascend910_93")
  set(NPU_ARCH "dav-2201")
elseif(SOC_VERSION_LOWER MATCHES "^ascend950")
  set(NPU_ARCH "dav-3510")
elseif(SOC_VERSION_LOWER MATCHES "^ascend310p")
  set(NPU_ARCH "dav-2002")
else()
  message(FATAL_ERROR "Unsupported SOC_VERSION: ${SOC_VERSION}. Supported: ascend910b*, ascend910_93*, ascend950*, ascend310p*")
endif()
message(STATUS "SOC_VERSION=${SOC_VERSION}, NPU_ARCH=${NPU_ARCH}")

# ========= SOC 架构目录配置 =========
# 根据 SOC 版本返回需要编译的架构目录列表
#
# 支持的映射关系：
#   - ascend910b*    -> arch22 (DAV-2201 架构)
#   - ascend910_93*  -> arch22 (DAV-2201 架构)
#   - ascend950*     -> arch35 (DAV-3510 架构)
#   - ascend310p*    -> arch20 (DAV-2002 架构)
#
# 函数参数：
#   soc_version: 输入的 SOC 版本字符串（如 ascend910b3, ascend950）
#   arch_dirs:   输出变量名，返回架构目录列表
# ============================================================================
function(get_soc_arch_dirs soc_version arch_dirs)
  string(TOLOWER "${soc_version}" soc_lower)
  set(dirs "")

  if(soc_lower MATCHES "^ascend910b")
    list(APPEND dirs "arch22")
    message(STATUS "  -> SOC [${soc_version}] matched arch22 (DAV-2201)")
  elseif(soc_lower MATCHES "^ascend910_93")
    list(APPEND dirs "arch22")
    message(STATUS "  -> SOC [${soc_version}] matched arch22 (DAV-2201)")
  elseif(soc_lower MATCHES "^ascend950")
    list(APPEND dirs "arch35")
    message(STATUS "  -> SOC [${soc_version}] matched arch35 (DAV-3510)")
  elseif(soc_lower MATCHES "^ascend310p")
    list(APPEND dirs "arch20")
    message(STATUS "  -> SOC [${soc_version}] matched arch20 (DAV-2002)")
  endif()

  set(${arch_dirs} ${dirs} PARENT_SCOPE)
endfunction()

# 获取当前 SOC 对应的架构目录
get_soc_arch_dirs(${SOC_VERSION} SOC_ARCH_DIRS)
message(STATUS "SOC_ARCH_DIRS=${SOC_ARCH_DIRS}")

# 架构特定目录列表（全局定义）
# 这些目录包含架构特定的优化实现，会从通用源文件中排除，再根据 SOC 选择性添加
set(ARCH_SPECIFIC_DIRS arch35 arch22 arch20 CACHE INTERNAL "Architecture specific directories")

set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})

# spmm_1d host code is compiled as ordinary C++, so the ACL public headers
# must be available through an explicit host include directory.
find_path(ASCEND_ACL_INCLUDE_DIR
    NAMES acl/acl_base_rt.h
    HINTS
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include
)
if(NOT ASCEND_ACL_INCLUDE_DIR)
    message(FATAL_ERROR "Cannot find acl/acl_base_rt.h under ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH}")
endif()

set(SPMM_1D_SUPPORTED_SOC OFF)
if("arch22" IN_LIST SOC_ARCH_DIRS)
    set(SPMM_1D_SUPPORTED_SOC ON)
endif()

set(RUN_MODE "npu" CACHE STRING "run mode: npu")
set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_LIST_DIR}/build_out" CACHE STRING "install path" FORCE)

# 外部传参
option(ENABLE_PACKAGE "Enable build package" OFF)

# ========= 构建动态库 =========
find_package(ASC REQUIRED)

# sparseLt is optional in the standalone spmm_1d delivery. In the full
# repository it is still built first, preserving the original integration.
set(ALL_SPARSELT_SRC_FILES "")
set(OPS_SPARSELT ops_sparseLt)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/sparseLt/CMakeLists.txt")
    add_subdirectory(sparseLt)
else()
    message(STATUS "sparseLt source tree is absent; building the sparse operator library only")
endif()

if(ALL_SPARSELT_SRC_FILES)
    project(${OPS_SPARSELT} LANGUAGES ASC CXX)
    add_library(${OPS_SPARSELT} SHARED ${ALL_SPARSELT_SRC_FILES})
    set_source_files_properties(
        ${ALL_SPARSELT_KERNEL_SRC_FILES}
        PROPERTIES LANGUAGE ASC
    )
    set_source_files_properties(
        ${ALL_SPARSELT_HOST_SRC_FILES}
        PROPERTIES LANGUAGE CXX
    )
    target_include_directories(${OPS_SPARSELT} PRIVATE
        ./include
        ./sparseLt
        ./sparseLt/common
        ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/op_common/
        ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/base/
        ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/
        ${ASCEND_CANN_PACKAGE_PATH}/include/op_common
        ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include
        ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/utils
        ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include
    )
    target_compile_options(${OPS_SPARSELT} PRIVATE
        $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${NPU_ARCH}>
    )
    target_link_directories(${OPS_SPARSELT} PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64
    )
    target_link_libraries(${OPS_SPARSELT} PRIVATE
        tiling_api
        platform
        ascendcl
    )
endif()

# sparse operators
set(ALL_SPARSE_SRC_FILES "")
set(OPS_SPARSE ops_sparse)

add_subdirectory(sparse)

project(${OPS_SPARSE} LANGUAGES ASC CXX)

# Default Debug when unspecified; FORCE only here so an empty cache entry is corrected,
# while -DCMAKE_BUILD_TYPE=Release from the command line is still honored (#26).
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "Build type Release/Debug" FORCE)
endif()

add_library(${OPS_SPARSE} SHARED ${ALL_SPARSE_SRC_FILES})
target_compile_features(${OPS_SPARSE} PRIVATE cxx_std_17)

set_source_files_properties(
    ${ALL_SPARSE_SRC_FILES}
    PROPERTIES LANGUAGE ASC
)

# Files under sparse/common implement host-side descriptors, handles and
# logging. They do not contain Ascend C kernels and must be compiled by the
# ordinary C++ compiler. Compiling them as ASC causes Bisheng to emit ASC host
# registration/profiling references into libops_sparse.so.
file(GLOB SPARSE_COMMON_HOST_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/sparse/common/*.cpp"
)
if(SPARSE_COMMON_HOST_SOURCES)
    set_source_files_properties(${SPARSE_COMMON_HOST_SOURCES}
        PROPERTIES LANGUAGE CXX
    )
endif()

# The CCE Intrinsic kernels are built by custom commands. Only the host launcher
# is part of libops_sparse, and it must stay on the ordinary C++ compiler path.
if(SPMM_1D_HOST_SOURCES)
    set_source_files_properties(${SPMM_1D_HOST_SOURCES}
        PROPERTIES
            LANGUAGE CXX
            COMPILE_DEFINITIONS "ASCEND910B3;SPMM_1D_SUPPORTED_SOC=1;SPMM_ENABLE_DEBUG=${SPMM_1D_ENABLE_DEBUG_VALUE}"
    )
endif()

target_include_directories(${OPS_SPARSE} PRIVATE
    ${ASCEND_ACL_INCLUDE_DIR}
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/op_common/
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/base/
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/
    ${ASCEND_CANN_PACKAGE_PATH}/include/op_common
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include/utils
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include
    ./include
    ./sparse/common
    ./sparse/spmm_1d/arch22
    ./sparse/spmm_1d/arch22/internal
)

target_compile_options(${OPS_SPARSE} PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${NPU_ARCH}>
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

# ========= 安装规则（CPack 打包时放入 lib64 和 include） =========
install(TARGETS ${OPS_SPARSE}
    LIBRARY DESTINATION lib64
)
if(TARGET ${OPS_SPARSELT})
    install(TARGETS ${OPS_SPARSELT}
        LIBRARY DESTINATION lib64
    )
endif()
install(FILES include/cann_ops_sparse.h DESTINATION include)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/cann_ops_sparseLt.h")
    install(FILES include/cann_ops_sparseLt.h DESTINATION include)
endif()

# ========= 构建测试程序 =========
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/test.cmake")
    include(cmake/test.cmake)
endif()
option(BUILD_TEST "Build test programs" OFF)
if(BUILD_TEST)
    add_subdirectory(test)
endif()

if(ENABLE_PACKAGE)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/package.cmake")
        message(FATAL_ERROR "ENABLE_PACKAGE requires cmake/package.cmake from the full repository")
    endif()
    include(cmake/package.cmake)
    add_dependencies(${OPS_SPARSE} gen_ops_sparse_version_info)
    pack(${SOC_VERSION})
endif()
