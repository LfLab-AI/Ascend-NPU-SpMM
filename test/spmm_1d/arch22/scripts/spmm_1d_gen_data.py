#!/usr/bin/env python3
"""Generate native SpMM test data without materializing dense A.

Data contract:
  vector_csr/A_data.bin     fp16 or fp32, d contiguous values per vector
  vector_csr/A_cols.bin     int32 column index per vector
  vector_csr/A_indptr.bin   int32 row-block pointer
  B_dense.bin               selected input dtype, K x N row-major
  C_dense.bin               fp32, M x N row-major reference

The requested sparsity is a percentage and may be fractional. The number of
stored vector blocks is the floor of the requested nonzero-element count
divided by d, so the realized sparsity is recorded in the metadata.
"""

from __future__ import annotations

import json
import math
import os
import sys
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path

import numpy as np


MIB = 1024 ** 2
NUMERIC_DTYPES = {
    "fp32": np.float32,
    "float32": np.float32,
    "fp16": np.float16,
    "float16": np.float16,
}


def normalize_numeric_dtype(dtype: str) -> tuple[str, type[np.floating]]:
    dtype_key = str(dtype).lower()
    if dtype_key not in NUMERIC_DTYPES:
        raise ValueError(f"dtype must be fp32 or fp16, got: {dtype}")
    return dtype_key, NUMERIC_DTYPES[dtype_key]


def normalize_sparsity(value: object) -> float:
    sparsity = float(value)
    if not math.isfinite(sparsity) or not 0.0 <= sparsity < 100.0:
        raise ValueError(f"sparsity must be finite and in [0, 100), got {value}")
    return sparsity


def num_vector_blocks(rows: int, cols: int, sparsity: float, d: int) -> int:
    max_blocks = (rows // d) * cols
    density = (Decimal("100") - Decimal(str(sparsity))) / Decimal("100")
    target = Decimal(rows) * Decimal(cols) * density / Decimal(d)
    blocks = int(target.to_integral_value(rounding=ROUND_FLOOR))
    return max(1, min(blocks, max_blocks))


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def generate_b(
    path: Path,
    rows: int,
    cols: int,
    numeric_dtype: type[np.floating],
    chunk_mib: int,
) -> np.memmap:
    matrix = np.memmap(path, dtype=numeric_dtype, mode="w+", shape=(rows, cols))
    max_temp_bytes = max(1, chunk_mib) * MIB
    # np.random.standard_normal creates float64 temporary values.
    rows_per_chunk = max(1, min(rows, max_temp_bytes // max(8 * cols, 1)))
    for start in range(0, rows, rows_per_chunk):
        end = min(rows, start + rows_per_chunk)
        matrix[start:end, :] = np.random.standard_normal((end - start, cols)).astype(
            numeric_dtype
        )
    matrix.flush()
    return matrix


def generate_spmm_data(
    M: int,
    N: int,
    K: int,
    sparsity: float,
    d: int,
    save_dir: str,
    dtype: str = "fp16",
    chunk_mib: int = 64,
) -> None:
    """Generate vector-CSR A, dense B, and an FP32 reference C."""
    if min(M, N, K, d) <= 0:
        raise ValueError("M, N, K, and d must be positive")
    if M % d != 0:
        raise ValueError(f"M ({M}) must be divisible by d ({d})")
    if chunk_mib <= 0:
        raise ValueError("chunk_mib must be positive")

    sparsity = normalize_sparsity(sparsity)
    dtype_key, numeric_dtype = normalize_numeric_dtype(dtype)
    root = Path(save_dir)
    vector_dir = root / "vector_csr"
    vector_dir.mkdir(parents=True, exist_ok=True)

    row_blocks = M // d
    max_blocks = row_blocks * K
    blocks = num_vector_blocks(M, K, sparsity, d)

    print("=" * 60)
    print("SPMM vector-CSR data generator")
    print(f"M={M}, N={N}, K={K}, sparsity={sparsity}%, d={d}")
    print(f"A/B dtype={dtype_key}, C dtype=float32")
    print(f"vector blocks={blocks}, maximum={max_blocks}")
    print(f"output={root}")

    # Uniformly choose unique (row block, column) positions. Passing an integer
    # population avoids allocating an array of all possible positions.
    positions = np.random.choice(max_blocks, size=blocks, replace=False)
    positions.sort()
    cols = (positions % K).astype(np.int32, copy=False)

    values = np.random.standard_normal((blocks, d)).astype(numeric_dtype)
    boundaries = np.arange(row_blocks + 1, dtype=np.int64) * K
    indptr64 = np.searchsorted(positions, boundaries, side="left")
    if int(indptr64[-1]) != blocks:
        raise RuntimeError("internal vector-CSR indptr generation error")
    if blocks > np.iinfo(np.int32).max:
        raise ValueError("vector block count exceeds int32 indptr capacity")
    indptr = indptr64.astype(np.int32)

    values.tofile(vector_dir / "A_data.bin")
    cols.tofile(vector_dir / "A_cols.bin")
    indptr.tofile(vector_dir / "A_indptr.bin")

    actual_nonzeros = blocks * d
    actual_sparsity = 100.0 * (1.0 - actual_nonzeros / float(M * K))
    write_text(
        vector_dir / "A_vector_csr_meta.txt",
        (
            f"shape: {M} {K}\n"
            f"d: {d}\n"
            f"num_vector_blocks: {blocks}\n"
            f"row_blocks_count: {row_blocks}\n"
            f"requested_sparsity_percent: {sparsity}\n"
            f"actual_sparsity_percent: {actual_sparsity:.12g}\n"
            f"dtype: {np.dtype(numeric_dtype).name}\n"
        ),
    )

    b = generate_b(root / "B_dense.bin", K, N, numeric_dtype, chunk_mib)
    write_text(
        root / "B_dense_meta.txt",
        f"shape: {K} {N}\ndtype: {np.dtype(numeric_dtype).name}\nlayout: row-major\n",
    )

    c = np.memmap(root / "C_dense.bin", dtype=np.float32, mode="w+", shape=(M, N))
    max_temp_bytes = max(1, chunk_mib) * MIB
    progress_step = max(1, row_blocks // 10)

    for row_block in range(row_blocks):
        start = int(indptr[row_block])
        end = int(indptr[row_block + 1])
        row_start = row_block * d
        row_end = row_start + d

        if start == end:
            c[row_start:row_end, :] = 0.0
        else:
            a_block = values[start:end, :].T.astype(np.float32)
            vectors = end - start
            cols_per_chunk = max(1, min(N, max_temp_bytes // max(4 * vectors, 1)))
            for n_start in range(0, N, cols_per_chunk):
                n_end = min(N, n_start + cols_per_chunk)
                b_selected = np.asarray(
                    b[cols[start:end], n_start:n_end], dtype=np.float32
                )
                c[row_start:row_end, n_start:n_end] = a_block @ b_selected

        if row_block == 0 or (row_block + 1) % progress_step == 0:
            print(f"reference progress: {row_block + 1}/{row_blocks}", flush=True)

    c.flush()
    del c
    del b

    write_text(
        root / "C_dense_meta.txt",
        (
            f"shape: {M} {N}\n"
            "dtype: float32\n"
            "layout: row-major\n"
            "reference: fp32(A_quantized) @ fp32(B_quantized)\n"
        ),
    )

    # build.sh --run reads this manifest to construct the test command. Keep it
    # beside the generated binary files so custom data directories work too.
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "M": M,
                "N": N,
                "K": K,
                "sparsity": sparsity,
                "actual_sparsity": actual_sparsity,
                "d": d,
                "dtype": np.dtype(numeric_dtype).name,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"actual sparsity: {actual_sparsity:.12g}%")
    print("data generation completed")


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        print(
            "Usage: python3 spmm_1d_gen_data.py <M> <N> <K> "
            "[sparsity] [d] [dtype] [output_dir] [chunk_mib]"
        )
        print("  sparsity may be fractional, for example 99.6724")
        return 1

    M = int(argv[1])
    N = int(argv[2])
    K = int(argv[3])
    sparsity = float(argv[4]) if len(argv) > 4 else 85.0
    d = int(argv[5]) if len(argv) > 5 else 16
    dtype = argv[6] if len(argv) > 6 else "fp16"
    output_dir = argv[7] if len(argv) > 7 else "../data"
    chunk_mib = int(argv[8]) if len(argv) > 8 else int(
        os.environ.get("SPMM_DATA_CHUNK_MIB", "64")
    )

    generate_spmm_data(M, N, K, sparsity, d, output_dir, dtype, chunk_mib)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
