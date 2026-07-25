# Copyright (c) 2026 AscSpMM Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Build only the operator tests requested through -DTEST_NAMES=op1;op2.
if(NOT TEST_NAMES)
    message(STATUS "No TEST_NAMES supplied; no operator tests will be built")
    return()
endif()

foreach(test_name IN LISTS TEST_NAMES)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${test_name}/CMakeLists.txt)
        add_subdirectory(${test_name})
    else()
        message(WARNING "Requested test '${test_name}' does not exist")
    endif()
endforeach()
