# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)

# ============================================================================
# 架构特定源文件收集逻辑（修复版）
# ============================================================================
# 原理：
#   1. 首先收集所有 .cpp 源文件作为基础源文件
#   2. 根据 ARCH_SPECIFIC_DIRS 过滤掉所有架构特定目录中的文件
#   3. 根据 SOC_ARCH_DIRS 重新添加当前 SOC 对应的架构特定源文件
#
# 修复说明：
#   原方案使用 file(GLOB_RECURSE ... **/*.cpp) 模式无法正确匹配嵌套目录
#   新方案使用路径字符串匹配来正确识别架构特定文件
# ============================================================================

# 收集基础源文件（所有 .cpp 文件）
file(GLOB_RECURSE BASE_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
message(STATUS "[sparse] Total source files before filtering: ${BASE_SRC_FILES}")

# -------------------------------------------------------------------------------------------------
# 步骤1：过滤掉所有架构特定目录中的文件
#   - ARCH_SPECIFIC_DIRS 在根 CMakeLists.txt 中定义（如 arch35, arch22, arch20）
#   - 使用路径匹配替代 GLOB 模式，确保正确识别嵌套目录中的架构特定文件
# -------------------------------------------------------------------------------------------------
foreach(arch_dir ${ARCH_SPECIFIC_DIRS})
  set(arch_dir_srcs "")
  foreach(src ${BASE_SRC_FILES})
    # 使用字符串匹配检查文件路径是否包含架构目录
    if(src MATCHES "/${arch_dir}/")
      list(APPEND arch_dir_srcs ${src})
    endif()
  endforeach()
  
  if(arch_dir_srcs)
    message(STATUS "[sparse] Filtering out ${arch_dir} sources: ${arch_dir_srcs}")
    foreach(arch_src ${arch_dir_srcs})
      list(REMOVE_ITEM BASE_SRC_FILES ${arch_src})
    endforeach()
  endif()
endforeach()

# -------------------------------------------------------------------------------------------------
# 步骤2：收集当前 SOC 对应的架构特定源文件
#   - SOC_ARCH_DIRS 根据 SOC_VERSION 在根 CMakeLists.txt 中通过 get_soc_arch_dirs() 确定
#   - BUILD_TEST=ON 且指定 TEST_NAMES 时，仅收集对应算子的架构源码
#   - 未指定 TEST_NAMES（例如构建完整库或安装包）时，保持原行为并收集全部算子
# -------------------------------------------------------------------------------------------------
set(SELECTED_SPARSE_OPS "")
if(BUILD_TEST AND TEST_NAMES)
  set(SELECTED_SPARSE_OPS ${TEST_NAMES})
  message(STATUS "[sparse] Selected operators: ${SELECTED_SPARSE_OPS}")
endif()

set(ARCH_SRC_FILES "")
if(SOC_ARCH_DIRS)
  message(STATUS "[sparse] SOC_ARCH_DIRS specified, collecting arch-specific sources: ${SOC_ARCH_DIRS}")
  foreach(arch_dir ${SOC_ARCH_DIRS})
    file(GLOB_RECURSE all_srcs ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
    set(arch_dir_srcs "")
    foreach(src ${all_srcs})
      if(NOT src MATCHES "/${arch_dir}/")
        continue()
      endif()

      # build.sh --ops=<name> sets TEST_NAMES. In this mode, compile only the
      # selected operator directories while keeping sparse/common as generic
      # sources. This avoids pulling unrelated ASC host stubs into the target.
      if(SELECTED_SPARSE_OPS)
        set(src_selected FALSE)
        foreach(op_name ${SELECTED_SPARSE_OPS})
          if(src MATCHES "/${op_name}/${arch_dir}/")
            set(src_selected TRUE)
            break()
          endif()
        endforeach()
        if(NOT src_selected)
          continue()
        endif()
      endif()

      list(APPEND arch_dir_srcs ${src})
    endforeach()

    if(arch_dir_srcs)
      message(STATUS "[sparse] Adding ${arch_dir} sources: ${arch_dir_srcs}")
      list(APPEND ARCH_SRC_FILES ${arch_dir_srcs})
    elseif(SELECTED_SPARSE_OPS)
      message(STATUS "[sparse] No selected operator sources found under ${arch_dir}")
    else()
      message(WARNING "[sparse] Arch directory '${arch_dir}' specified but no source files found")
    endif()
  endforeach()
else()
  message(STATUS "[sparse] No SOC_ARCH_DIRS specified, using generic implementation only")
endif()

# The full repository provides the public handle implementation under
# sparse/common. The standalone delivery does not, so retain the compatibility
# source only when the formal implementation is absent.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/common/aclsparse_auxiliary.cpp)
  list(REMOVE_ITEM ARCH_SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/spmm_1d/arch22/internal/spmm_1d_handle_compat.cpp
  )
endif()

# Configure the CCE Intrinsic kernel variants only when spmm_1d participates in
# the current build. Full-library/package builds have no TEST_NAMES and continue
# to include the operator by default.
set(SPMM_1D_HOST_SOURCES "")
set(BUILD_SPMM_1D ON)
if(SELECTED_SPARSE_OPS AND NOT "spmm_1d" IN_LIST SELECTED_SPARSE_OPS)
  set(BUILD_SPMM_1D OFF)
endif()
if(BUILD_SPMM_1D)
  add_subdirectory(spmm_1d)
endif()

# -------------------------------------------------------------------------------------------------
# 步骤3：合并源文件列表并输出到父作用域
# -------------------------------------------------------------------------------------------------
set(ALL_SPARSE_SRC_FILES "")
list(APPEND ALL_SPARSE_SRC_FILES ${BASE_SRC_FILES} ${ARCH_SRC_FILES})

# 去重（防止同一文件被多次添加）
if(ALL_SPARSE_SRC_FILES)
  list(REMOVE_DUPLICATES ALL_SPARSE_SRC_FILES)
endif()

# 输出统计信息
list(LENGTH BASE_SRC_FILES base_count)
list(LENGTH ARCH_SRC_FILES arch_count)
list(LENGTH ALL_SPARSE_SRC_FILES total_count)
message(STATUS "[sparse] Source file summary: ${base_count} generic + ${arch_count} arch-specific = ${total_count} total")

# 设置父作用域变量
set(ALL_SPARSE_SRC_FILES ${ALL_SPARSE_SRC_FILES} PARENT_SCOPE)
set(SPMM_1D_HOST_SOURCES ${SPMM_1D_HOST_SOURCES} PARENT_SCOPE)
