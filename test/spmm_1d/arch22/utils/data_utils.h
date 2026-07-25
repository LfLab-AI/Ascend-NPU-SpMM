// Copyright (c) 2026 AscSpMM Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef ACLSPARSE_SPMM_1D_TEST_DATA_UTILS_H_
#define ACLSPARSE_SPMM_1D_TEST_DATA_UTILS_H_

#include <cstdio>
#include <iostream>

#include "acl/acl.h"

#define INFO_LOG(fmt, args...) std::fprintf(stdout, "[INFO] " fmt "\n", ##args)
#define WARN_LOG(fmt, args...) std::fprintf(stdout, "[WARN] " fmt "\n", ##args)
#define ERROR_LOG(fmt, args...) std::fprintf(stderr, "[ERROR] " fmt "\n", ##args)

#define CALL_RT(x) \
    do { \
        const aclError aclRet = (x); \
        if (aclRet != ACL_ERROR_NONE) { \
            std::cerr << "[ERROR] Failed to execute " << #x \
                      << ", result: " << aclRet << std::endl; \
            return -1; \
        } \
    } while (0)

#endif  // ACLSPARSE_SPMM_1D_TEST_DATA_UTILS_H_
