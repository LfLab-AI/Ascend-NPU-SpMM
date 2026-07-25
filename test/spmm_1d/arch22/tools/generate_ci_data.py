#!/usr/bin/env python3
# Copyright (c) 2026 AscSpMM Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate the deterministic vector-CSR case used by the community CI test.

The script intentionally uses only the Python standard library. It materializes
exactly the files consumed by spmm_1d_test.cpp; no dataset is stored in the repo.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import List, Tuple


def fp16(value: float) -> float:
    return struct.unpack("<e", struct.pack("<e", float(value)))[0]


def fp32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def write_fp16(path: Path, values: List[float]) -> None:
    with path.open("wb") as handle:
        for value in values:
            handle.write(struct.pack("<e", fp16(value)))


def write_fp32(path: Path, values: List[float]) -> None:
    with path.open("wb") as handle:
        for value in values:
            handle.write(struct.pack("<f", fp32(value)))


def write_i32(path: Path, values: List[int]) -> None:
    with path.open("wb") as handle:
        handle.write(struct.pack(f"<{len(values)}i", *values))


def build_case(output: Path) -> None:
    m, n, k, d = 64, 70, 96, 16
    output.mkdir(parents=True, exist_ok=True)
    vector_dir = output / "vector_csr"
    vector_dir.mkdir(parents=True, exist_ok=True)

    columns_by_row = [
        [0, 3, 7, 11, 19, 31, 47, 63, 79, 91],
        [1, 5, 13, 17, 29, 37, 53, 67, 83, 95],
        [2, 9, 15, 23, 35, 43, 59, 71, 87, 93],
        [4, 6, 21, 27, 33, 49, 57, 69, 81, 89],
    ]

    row_offsets = [0]
    column_indices: List[int] = []
    a_values: List[float] = []
    sparse_blocks: List[Tuple[int, int, List[float]]] = []

    for row_block, columns in enumerate(columns_by_row):
        for block_index, column in enumerate(columns):
            vector = [
                fp16((((row_block + 1) * 17 + (block_index + 1) * 5 + lane * 3) % 23 - 11) / 16.0)
                for lane in range(d)
            ]
            column_indices.append(column)
            a_values.extend(vector)
            sparse_blocks.append((row_block, column, vector))
        row_offsets.append(len(column_indices))

    b_values = [
        fp16((((row * 13 + col * 7 + 3) % 29) - 14) / 16.0)
        for row in range(k)
        for col in range(n)
    ]

    c_values = [0.0] * (m * n)
    for row_block, column, vector in sparse_blocks:
        for lane, a_value in enumerate(vector):
            out_row = row_block * d + lane
            for out_col in range(n):
                index = out_row * n + out_col
                b_value = b_values[column * n + out_col]
                c_values[index] = fp32(c_values[index] + a_value * b_value)

    write_fp16(vector_dir / "A_data.bin", a_values)
    write_i32(vector_dir / "A_cols.bin", column_indices)
    write_i32(vector_dir / "A_indptr.bin", row_offsets)
    write_fp16(output / "B_dense.bin", b_values)
    write_fp32(output / "C_dense.bin", c_values)

    (vector_dir / "A_vector_csr_meta.txt").write_text(
        "\n".join([
            f"shape: {m} {k}",
            f"num_vector_blocks: {len(column_indices)}",
            f"d: {d}",
            f"row_blocks_count: {m // d}",
            "dtype: float16",
            "",
        ]),
        encoding="utf-8",
    )
    (output / "B_dense_meta.txt").write_text(
        f"shape: {k} {n}\ndtype: float16\n", encoding="utf-8"
    )
    (output / "C_dense_meta.txt").write_text(
        f"shape: {m} {n}\ndtype: float32\n", encoding="utf-8"
    )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "name": "ci_vector_csr_m64_n70_k96",
                "M": m,
                "N": n,
                "K": k,
                "d": d,
                "sparsity": 100.0 * (1.0 - len(a_values) / float(m * k)),
                "data_contract": "fp16_inputs_fp32_reference",
                "complete": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    required = [
        vector_dir / "A_data.bin",
        vector_dir / "A_cols.bin",
        vector_dir / "A_indptr.bin",
        vector_dir / "A_vector_csr_meta.txt",
        output / "B_dense.bin",
        output / "C_dense.bin",
        output / "manifest.json",
    ]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"failed to generate required file: {path}")

    print(f"Generated deterministic SpMM CI data in {output}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_case(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
