#ifndef ACLSPARSE_SPMM_1D_KERNEL_UTILS_H
#define ACLSPARSE_SPMM_1D_KERNEL_UTILS_H

/**
 * @brief Builds the AIC-AIV synchronization configuration.
 * @param mode Synchronization mode.
 * @param flagId Synchronization flag identifier.
 * @return The configuration passed as the second argument to ffts_cross_core_sync.
 */
__aicore__ inline int64_t GET_FFST_MSG(int64_t mode, int64_t flagId)
{
    return 1 | (mode << 4) | (flagId << 8);
}

__aicore__ inline int64_t ROUND(int64_t num, int64_t paddingNum)
{
    return (num + paddingNum - 1) / paddingNum * paddingNum;
}

#include "spmm_1d_fp16_utils.h"


#endif