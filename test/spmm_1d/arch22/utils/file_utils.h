// Copyright (c) 2026 AscSpMM Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef FILE_UTILS_H
#define FILE_UTILS_H

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

/**
 * Current native data layout:
 *
 *   vector_csr/A_data.bin : IEEE-754 binary16 / fp16
 *   vector_csr/A_cols.bin : int32
 *   vector_csr/A_indptr.bin: int32
 *   B_dense.bin           : IEEE-754 binary16 / fp16, row-major
 *   C_dense.bin           : IEEE-754 float32, row-major reference
 *
 * A and B are read directly as __fp16. No float32 -> fp16 conversion is
 * performed by the host. C is read directly as float32 because the kernel
 * accumulates and writes its output in float32.
 */

inline size_t GetBinaryFileSize(const std::string &file_path)
{
    std::ifstream file(file_path, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        std::cerr << "Error: 无法打开二进制文件 " << file_path << std::endl;
        std::exit(1);
    }

    const std::streampos end_pos = file.tellg();
    if (end_pos < 0)
    {
        std::cerr << "Error: 无法获取二进制文件大小 " << file_path << std::endl;
        std::exit(1);
    }

    return static_cast<size_t>(end_pos);
}

inline size_t CheckedByteCount(size_t count, size_t element_size, const std::string &file_path)
{
    if (element_size != 0 &&
        count > std::numeric_limits<size_t>::max() / element_size)
    {
        std::cerr << "Error: 文件元素数量溢出: " << file_path
                  << ", count=" << count
                  << ", element_size=" << element_size
                  << std::endl;
        std::exit(1);
    }
    return count * element_size;
}

/**
 * @brief 精确读取原始二进制文件。
 *
 * 与旧实现不同，本函数要求文件大小必须与 count * sizeof(T) 完全一致。
 * 这样旧的 float32 A/B/C 文件不会被误当成 fp16 文件静默读取。
 */
template <typename T>
inline void ReadBinFile(const std::string &file_path, T *data, size_t count)
{
    const size_t expected_bytes = CheckedByteCount(count, sizeof(T), file_path);
    const size_t actual_bytes = GetBinaryFileSize(file_path);

    if (actual_bytes != expected_bytes)
    {
        std::cerr << "Error: 二进制文件大小不匹配: " << file_path << "\n"
                  << "  实际字节数: " << actual_bytes << "\n"
                  << "  期望字节数: " << expected_bytes << "\n"
                  << "  元素数量:   " << count << "\n"
                  << "  元素大小:   " << sizeof(T) << " bytes\n";

        if (actual_bytes == expected_bytes * 2 && sizeof(T) == 2)
        {
            std::cerr << "  提示: 文件大小恰好是期望 fp16 大小的 2 倍，"
                      << "该文件很可能仍是旧的 float32 数据。" << std::endl;
        }
        std::exit(1);
    }

    std::ifstream file(file_path, std::ios::binary);
    if (!file.is_open())
    {
        std::cerr << "Error: 无法打开二进制文件 " << file_path << std::endl;
        std::exit(1);
    }

    if (expected_bytes != 0)
    {
        file.read(reinterpret_cast<char *>(data),
                  static_cast<std::streamsize>(expected_bytes));
        if (!file || static_cast<size_t>(file.gcount()) != expected_bytes)
        {
            std::cerr << "Error: 读取文件 " << file_path
                      << " 失败，读取字节数: " << file.gcount()
                      << "，期望字节数: " << expected_bytes
                      << std::endl;
            std::exit(1);
        }
    }

    std::cout << "✅ 成功读取二进制文件: " << file_path
              << " (元素数: " << count
              << ", 字节数: " << expected_bytes << ")"
              << std::endl;
}

inline void PrintFp16Preview(const __fp16 *data, size_t count, const std::string &label)
{
    std::cout << ">>> " << label << " 前16个元素（fp16）:" << std::endl;
    for (size_t i = 0; i < 16 && i < count; ++i)
    {
        std::printf("%.4f ", static_cast<float>(data[i]));
        if ((i + 1) % 8 == 0)
        {
            std::printf("\n");
        }
    }
    std::printf("\n");
}

/**
 * @brief 原生读取 fp16 二进制矩阵，不执行任何数据类型转换。
 */
inline void ReadFp16(const std::string &file_path, __fp16 *data_fp16, size_t count)
{
    static_assert(sizeof(__fp16) == 2, "__fp16 must occupy exactly 2 bytes");
    ReadBinFile<__fp16>(file_path, data_fp16, count);
    PrintFp16Preview(data_fp16, count, file_path);
}

/**
 * @brief 原生读取 float32 参考结果。
 *
 * A/B 文件是 fp16，但 C_dense.bin 必须是 float32，与 kernel 的 float C
 * 输出保持一致。严格的文件大小检查会拦截旧的 fp16 C reference。
 */
inline void ReadFloat32(const std::string &file_path,
                        float *data_fp32,
                        size_t count)
{
    static_assert(sizeof(float) == 4, "float must occupy exactly 4 bytes");
    ReadBinFile<float>(file_path, data_fp32, count);

    std::cout << ">>> C参考结果前16个元素（fp32）:" << std::endl;
    for (size_t i = 0; i < 16 && i < count; ++i)
    {
        std::printf("%.6f ", data_fp32[i]);
        if ((i + 1) % 8 == 0)
        {
            std::printf("\n");
        }
    }
    std::printf("\n");
}

/**
 * @brief 读取文本元信息文件。
 */
inline int32_t ReadMetaValue(const std::string &file_path, const std::string &key)
{
    std::ifstream meta_file(file_path);
    if (!meta_file.is_open())
    {
        std::cerr << "Error: 无法打开元信息文件 " << file_path << std::endl;
        std::exit(1);
    }

    std::string line;
    while (std::getline(meta_file, line))
    {
        const size_t colon_pos = line.find(':');
        if (colon_pos == std::string::npos)
        {
            continue;
        }

        std::string line_key = line.substr(0, colon_pos);
        const size_t first = line_key.find_first_not_of(" \t");
        const size_t last = line_key.find_last_not_of(" \t");
        if (first == std::string::npos)
        {
            continue;
        }
        line_key = line_key.substr(first, last - first + 1);

        if (line_key == key)
        {
            std::string value_str = line.substr(colon_pos + 1);
            const size_t value_first = value_str.find_first_not_of(" \t");
            if (value_first == std::string::npos)
            {
                std::cerr << "Error: 元信息键 " << key
                          << " 的值为空: " << file_path << std::endl;
                std::exit(1);
            }

            value_str.erase(0, value_first);
            try
            {
                return std::stoi(value_str);
            }
            catch (const std::exception &exc)
            {
                std::cerr << "Error: 元信息键 " << key
                          << " 的值不是有效整数: " << value_str
                          << " (" << exc.what() << ")"
                          << std::endl;
                std::exit(1);
            }
        }
    }

    std::cerr << "Error: 在元信息文件中未找到键 "
              << key << ": " << file_path << std::endl;
    std::exit(1);
}

/**
 * @brief 原生读取 A 矩阵的 fp16 vector-CSR 格式。
 */
inline void ReadAMatrixVectorCSR(const std::string &data_dir,
                                 int32_t M,
                                 int32_t &d,
                                 std::vector<__fp16> &vec_csr_data,
                                 std::vector<int32_t> &vec_csr_cols,
                                 std::vector<int32_t> &vec_csr_indptr,
                                 int32_t &num_vectors)
{
    const std::filesystem::path root(data_dir);
    const std::string meta_path =
        (root / "vector_csr" / "A_vector_csr_meta.txt").string();

    num_vectors = ReadMetaValue(meta_path, "num_vector_blocks");
    d = ReadMetaValue(meta_path, "d");
    const int32_t row_blocks =
        ReadMetaValue(meta_path, "row_blocks_count");

    if (M <= 0 || d <= 0 || num_vectors < 0 || row_blocks <= 0)
    {
        std::cerr << "Error: 非法的vector-CSR元信息:"
                  << " M=" << M
                  << ", d=" << d
                  << ", num_vectors=" << num_vectors
                  << ", row_blocks=" << row_blocks
                  << std::endl;
        std::exit(1);
    }

    const int32_t expected_row_blocks = (M + d - 1) / d;
    if (row_blocks != expected_row_blocks)
    {
        std::cerr << "Error: row_blocks_count与M/d不一致:"
                  << " metadata=" << row_blocks
                  << ", expected=" << expected_row_blocks
                  << ", M=" << M
                  << ", d=" << d
                  << std::endl;
        std::exit(1);
    }

    if (static_cast<size_t>(num_vectors) >
        std::numeric_limits<size_t>::max() / static_cast<size_t>(d))
    {
        std::cerr << "Error: A vector element count overflow." << std::endl;
        std::exit(1);
    }
    const size_t vec_data_count =
        static_cast<size_t>(num_vectors) * static_cast<size_t>(d);

    // A_data.bin 已经是 fp16，直接读入最终 host vector。
    vec_csr_data.resize(vec_data_count);
    ReadFp16((root / "vector_csr" / "A_data.bin").string(),
             vec_csr_data.data(),
             vec_data_count);

    vec_csr_cols.resize(static_cast<size_t>(num_vectors));
    ReadBinFile<int32_t>((root / "vector_csr" / "A_cols.bin").string(),
                         vec_csr_cols.data(),
                         vec_csr_cols.size());

    vec_csr_indptr.resize(static_cast<size_t>(row_blocks) + 1);
    ReadBinFile<int32_t>((root / "vector_csr" / "A_indptr.bin").string(),
                         vec_csr_indptr.data(),
                         vec_csr_indptr.size());

    if (vec_csr_indptr.empty() || vec_csr_indptr.front() != 0)
    {
        std::cerr << "Error: A_indptr必须以0开始。" << std::endl;
        std::exit(1);
    }

    for (size_t i = 0; i + 1 < vec_csr_indptr.size(); ++i)
    {
        if (vec_csr_indptr[i + 1] < vec_csr_indptr[i])
        {
            std::cerr << "Error: A_indptr不是单调非递减，位置 "
                      << i << ": " << vec_csr_indptr[i]
                      << " -> " << vec_csr_indptr[i + 1]
                      << std::endl;
            std::exit(1);
        }
    }

    if (vec_csr_indptr.back() != num_vectors)
    {
        std::cerr << "Error: A_indptr末尾与向量块数量不一致:"
                  << " indptr.back()=" << vec_csr_indptr.back()
                  << ", num_vectors=" << num_vectors
                  << std::endl;
        std::exit(1);
    }

    std::cout << "\n>>> A矩阵原生fp16 vector-CSR格式信息:" << std::endl;
    std::cout << "向量块数量: " << num_vectors
              << "  向量维度d: " << d << std::endl;
    std::cout << "行块数: " << row_blocks
              << "  行指针长度: " << vec_csr_indptr.size()
              << std::endl;
}

#endif // FILE_UTILS_H
