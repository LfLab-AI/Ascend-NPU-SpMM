#ifndef ACLSPARSE_SPMM_1D_FP16_UTILS_H
#define ACLSPARSE_SPMM_1D_FP16_UTILS_H

namespace fp16 {
    // Minimum Cube tile: (M, N, K) = 16 x 16 x 16.
    constexpr int64_t NUM_ELE_PERBLOCK = 32 / sizeof(__fp16);
    constexpr int64_t CUBE_N0 = 16;
    constexpr int64_t CUBE_K0 = 32 / sizeof(__fp16);
    constexpr int64_t CUBE_MATRIX_SIZE = CUBE_K0 * CUBE_N0;
    constexpr int64_t UINT16_STRIDE_LIMIT = 65536;

    /**
     * @brief Converts a column-major ND matrix from GM to NZ format in L1.
     * @param [in] __cbuf__ __fp16 *dst: L1 destination address
     * @param [in] __gm__ __fp16 *src: GM source address
     * @param [in] int64_t CBUF_M0: Matrix rows in L1, aligned to at least 32 bytes
     * @param [in] int64_t CBUF_N0: Matrix columns in L1, aligned to at least 32 bytes
     * @param [in] int64_t m_actual: Matrix rows in GM; no alignment required
     * @param [in] int64_t n_actual: Matrix columns in GM; no alignment required
     * @param [in] int64_t stride: Distance between adjacent matrix columns in GM; no alignment required
     */
    __aicore__ __inline__ void spmm_matrix_gm2cbuf_ND2nZ(
        __cbuf__ __fp16 *dst, 
        __gm__ __fp16 * src,
        int64_t CBUF_M0,
        int64_t CBUF_N0, 
        int64_t m_actual, 
        int64_t n_actual, 
        size_t stride
    )
    {
        if(stride < UINT16_STRIDE_LIMIT) {
            copy_gm_to_cbuf_multi_nd2nz_b16(
                dst,
                src,
                static_cast<uint8_t>(0),
                static_cast<uint16_t>(1),
                static_cast<uint16_t>(n_actual),
                static_cast<uint16_t>(m_actual),
                static_cast<uint16_t>(0),
                static_cast<uint16_t>(stride),
                static_cast<uint16_t>(CBUF_N0),
                static_cast<uint16_t>(1),
                static_cast<uint16_t>(0)
            );
        } else {
            for(int i = 0; i < n_actual; i++) {
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    dst + i * CUBE_K0,
                    src + i * stride,
                    static_cast<uint8_t>(0),
                    static_cast<uint16_t>(1),
                    static_cast<uint16_t>(1),
                    static_cast<uint16_t>(m_actual),
                    static_cast<uint16_t>(0),
                    static_cast<uint16_t>(0),
                    static_cast<uint16_t>(CBUF_N0),
                    static_cast<uint16_t>(0),
                    static_cast<uint16_t>(0)
                );    
            }
        }
    }

    /**
     * @brief Copies a column-major ND matrix from GM to NN format in L1.
     * @param [in] __cbuf__ __fp16 *dst: L1 destination address
     * @param [in] __gm__ __fp16 *src: GM source address
     * @param [in] int64_t CBUF_M0: Matrix rows in L1, aligned to at least 32 bytes
     * @param [in] int64_t CBUF_N0: Matrix columns in L1, aligned to at least 32 bytes
     * @param [in] int64_t m_actual: Matrix rows in GM; no alignment required
     * @param [in] int64_t n_actual: Matrix columns in GM; no alignment required
     * @param [in] int64_t stride: Distance between adjacent matrix columns in GM; no alignment required
     */
    __aicore__ __inline__ void spmm_matrix_gm2cbuf_ND2nN(
        __cbuf__ __fp16 *dst, 
        __gm__ __fp16 * src,
        int64_t CBUF_M0, 
        int64_t CBUF_N0, 
        int64_t m_actual, 
        int64_t n_actual, 
        size_t stride
    )
    {
        int64_t srcNdStride = CUBE_N0 * stride;
        int64_t srcNStride = stride;
        if(srcNdStride < UINT16_STRIDE_LIMIT) {
            int ndNum = n_actual / CUBE_N0;
            int remains = n_actual % CUBE_N0;
            if(ndNum > 0) {
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    dst,
                    src,
                    static_cast<uint8_t>(0),            // sid
                    static_cast<uint16_t>(ndNum),       // ndNum
                    static_cast<uint16_t>(CUBE_N0),          // nValue
                    static_cast<uint16_t>(m_actual),   // dValue
                    static_cast<uint16_t>(srcNdStride), // srcNdMatrixStride
                    static_cast<uint16_t>(srcNStride),  // srcDValue
                    static_cast<uint16_t>(CUBE_N0),          // dstNzC0Stride
                    static_cast<uint16_t>(1),           // dstNzNStride
                    static_cast<uint16_t>(CUBE_N0 * CBUF_M0)      // dstNzMatrixStride
                );
            }
            if(remains > 0){
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    dst + ndNum * CUBE_N0 * CBUF_M0,
                    src + ndNum * CUBE_N0 * stride,
                    static_cast<uint8_t>(0),            // sid
                    static_cast<uint16_t>(1),           // ndNum
                    static_cast<uint16_t>(remains),     // nValue
                    static_cast<uint16_t>(m_actual),   // dValue
                    static_cast<uint16_t>(0),           // srcNdMatrixStride
                    static_cast<uint16_t>(srcNStride),  // srcDValue
                    static_cast<uint16_t>(CUBE_N0),          // dstNzC0Stride
                    static_cast<uint16_t>(1),           // dstNzNStride
                    static_cast<uint16_t>(0)           // dstNzMatrixStride
                );
            }
        } else if (srcNStride < UINT16_STRIDE_LIMIT) {
            int ndNum = n_actual / CUBE_N0;
            int remains = n_actual % CUBE_N0;
            for (int i = 0; i < ndNum; i++) {
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    dst + i * CUBE_N0 * CBUF_M0,
                    src + i * CUBE_N0 * stride,
                    static_cast<uint8_t>(0),            // sid
                    static_cast<uint16_t>(1),           // ndNum
                    static_cast<uint16_t>(CUBE_N0),          // nValue
                    static_cast<uint16_t>(m_actual),   // dValue
                    static_cast<uint16_t>(0),           // srcNdMatrixStride
                    static_cast<uint16_t>(srcNStride),  // srcDValue
                    static_cast<uint16_t>(CUBE_N0),          // dstNzC0Stride
                    static_cast<uint16_t>(1),           // dstNzNStride
                    static_cast<uint16_t>(0)           // dstNzMatrixStride
                );
            }
            if(remains > 0) {
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    dst + ndNum * CUBE_N0 * CBUF_M0,
                    src + ndNum * CUBE_N0 * stride,
                    static_cast<uint8_t>(0),            // sid
                    static_cast<uint16_t>(1),           // ndNum
                    static_cast<uint16_t>(remains),     // nValue
                    static_cast<uint16_t>(m_actual),   // dValue
                    static_cast<uint16_t>(0),           // srcNdMatrixStride
                    static_cast<uint16_t>(srcNStride),  // srcDValue
                    static_cast<uint16_t>(CUBE_N0),          // dstNzC0Stride
                    static_cast<uint16_t>(1),           // dstNzNStride
                    static_cast<uint16_t>(0)           // dstNzMatrixStride
                );
            }
        } else {
            for(int i = 0; i < n_actual; i++) {
                int idxR0 = i / CUBE_N0;
                int idxInR0 = i % CUBE_N0;
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    dst + idxR0 * CUBE_N0 * CBUF_M0 + idxInR0 * CUBE_K0,
                    src + i * stride,
                    static_cast<uint8_t>(0),            // sid
                    static_cast<uint16_t>(1),           // ndNum
                    static_cast<uint16_t>(1),           // nValue
                    static_cast<uint16_t>(m_actual),   // dValue
                    static_cast<uint16_t>(0),           // srcNdMatrixStride, unused
                    static_cast<uint16_t>(0),           // srcDValue, unused
                    static_cast<uint16_t>(CUBE_N0),          // dstNzC0Stride
                    static_cast<uint16_t>(0),           // dstNzNStride, unused
                    static_cast<uint16_t>(0)           // dstNzMatrixStride, unused
                );
            }
        }
    }
    /**
     * @brief Copies a column-major ND matrix from UB to GM.
     */
    __aicore__ __inline__ void spmm_matrix_ubuf2gm(
        __gm__ __fp16 *dst,
        __ubuf__ __fp16 *src,
        int64_t m_actual,
        int64_t n_actual,
        size_t srcStride,
        size_t dstStride)
    {
        int64_t m_round = ROUND(m_actual, NUM_ELE_PERBLOCK);
        if (m_actual % NUM_ELE_PERBLOCK == 0 &&
            dstStride % NUM_ELE_PERBLOCK == 0 &&
            dstStride < UINT16_STRIDE_LIMIT) {
            copy_ubuf_to_gm(
                dst, src, 0, n_actual, m_round / NUM_ELE_PERBLOCK,
                (srcStride - m_round) / NUM_ELE_PERBLOCK,
                (dstStride - m_round) / NUM_ELE_PERBLOCK);
        } else if (m_actual % NUM_ELE_PERBLOCK == 0 &&
                   dstStride * NUM_ELE_PERBLOCK < UINT16_STRIDE_LIMIT) {
            int c0Loops = n_actual / NUM_ELE_PERBLOCK;
            int c0Remain = n_actual % NUM_ELE_PERBLOCK;
            if (c0Loops > 0) {
                for (int i = 0; i < NUM_ELE_PERBLOCK; ++i) {
                    copy_ubuf_to_gm(
                        dst + i * dstStride,
                        src + i * srcStride,
                        0,
                        c0Loops,
                        m_actual / NUM_ELE_PERBLOCK,
                        (srcStride * NUM_ELE_PERBLOCK - m_actual) / NUM_ELE_PERBLOCK,
                        (dstStride * NUM_ELE_PERBLOCK - m_actual) / NUM_ELE_PERBLOCK);
                }
            }
            for (int i = 0; i < c0Remain; ++i) {
                copy_ubuf_to_gm(
                    dst + c0Loops * NUM_ELE_PERBLOCK * dstStride + i * dstStride,
                    src + c0Loops * NUM_ELE_PERBLOCK * srcStride + i * srcStride,
                    0,
                    1,
                    m_actual / NUM_ELE_PERBLOCK,
                    0,
                    0);
            }
        } else {
            for (int i = 0; i < n_actual; ++i) {
                copy_ubuf_to_gm_align_b16(
                    dst + i * dstStride,
                    src + i * srcStride,
                    0,
                    1,
                    m_actual * sizeof(__fp16),
                    0,
                    0,
                    0,
                    0);
            }
        }
    }

}

#endif  // ACLSPARSE_SPMM_1D_FP16_UTILS_H
