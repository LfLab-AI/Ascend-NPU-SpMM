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
