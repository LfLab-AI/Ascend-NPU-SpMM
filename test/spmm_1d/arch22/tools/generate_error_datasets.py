#!/usr/bin/env python3
# Copyright (c) 2026 AscSpMM Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate three reproducible native-FP16 SpMM datasets for error testing.

Dataset contract:
  vector_csr/A_data.bin    fp16
  vector_csr/A_cols.bin    int32
  vector_csr/A_indptr.bin  int32
  B_dense.bin              fp16, K x N row-major
  C_dense.bin              fp32, M x N row-major reference

The reference uses the exact saved FP16 A/B values promoted to FP32:
  C_ref = fp32(A_fp16) @ fp32(B_fp16)

Only files required by the current host verification path are generated.
No A_dense.bin or backup CSR representation is stored.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


MIB = 1024 ** 2
GIB = 1024 ** 3


def load_cases(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    cases = payload["cases"] if isinstance(payload, dict) else payload
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"no cases found in {path}")
    return cases


def num_vector_blocks(case: dict) -> int:
    m = int(case["M"])
    k = int(case["K"])
    d = int(case["d"])
    sparsity = int(case["sparsity"])
    max_blocks = (m // d) * k
    blocks = (m * k * (100 - sparsity)) // (100 * d)
    return max(1, min(blocks, max_blocks))


def estimated_case_bytes(case: dict) -> int:
    m, n, k, d = (int(case[key]) for key in ("M", "N", "K", "d"))
    blocks = num_vector_blocks(case)
    return (
        blocks * d * 2              # A_data fp16
        + blocks * 4                # A_cols int32
        + (m // d + 1) * 4          # A_indptr int32
        + k * n * 2                 # B fp16
        + m * n * 4                 # C fp32
    )


def case_seed(base_seed: int, dataset_id: int, case_index: int) -> int:
    # Independent of generation order, so --only and resume remain reproducible.
    return int(base_seed + (dataset_id - 1) * 1_000_003 + case_index * 10_007)


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def validate_case(case: dict) -> None:
    for key in ("name", "M", "N", "K", "sparsity", "d"):
        if key not in case:
            raise ValueError(f"case is missing {key}: {case}")
    m, n, k, d = (int(case[key]) for key in ("M", "N", "K", "d"))
    sparsity = int(case["sparsity"])
    if min(m, n, k, d) <= 0:
        raise ValueError(f"dimensions must be positive: {case['name']}")
    if m % d != 0:
        raise ValueError(f"M must be divisible by d: {case['name']}")
    if not 0 <= sparsity < 100:
        raise ValueError(f"sparsity must be in [0, 100): {case['name']}")


def generate_b(
    path: Path,
    rng: np.random.Generator,
    k: int,
    n: int,
    chunk_mebibytes: int,
) -> np.memmap:
    b = np.memmap(path, dtype=np.float16, mode="w+", shape=(k, n))
    max_temp_bytes = max(1, chunk_mebibytes) * MIB
    rows_per_chunk = max(1, min(k, max_temp_bytes // max(4 * n, 1)))

    for start in range(0, k, rows_per_chunk):
        end = min(k, start + rows_per_chunk)
        values = rng.standard_normal((end - start, n), dtype=np.float32)
        b[start:end, :] = values.astype(np.float16)
    b.flush()
    return b


def generate_case(
    case: dict,
    case_index: int,
    dataset_id: int,
    base_seed: int,
    dataset_root: Path,
    force: bool,
    chunk_mebibytes: int,
) -> None:
    validate_case(case)
    name = str(case["name"])
    m, n, k, d = (int(case[key]) for key in ("M", "N", "K", "d"))
    sparsity = int(case["sparsity"])
    seed = case_seed(base_seed, dataset_id, case_index)

    final_dir = dataset_root / f"dataset{dataset_id}" / name
    manifest_path = final_dir / "manifest.json"

    if manifest_path.is_file() and not force:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("complete") is True
                and int(manifest.get("seed", -1)) == seed
                and manifest.get("data_contract") == "fp16_inputs_fp32_reference"
            ):
                print(f"[skip] dataset{dataset_id}/{name}")
                return
        except (OSError, ValueError, TypeError):
            pass

    if final_dir.exists():
        shutil.rmtree(final_dir)

    tmp_dir = final_dir.with_name(final_dir.name + f".tmp.{os.getpid()}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    (tmp_dir / "vector_csr").mkdir(parents=True)

    rng = np.random.default_rng(seed)
    row_blocks = m // d
    max_blocks = row_blocks * k
    blocks = num_vector_blocks(case)

    print(
        f"[gen] dataset{dataset_id}/{name}: "
        f"M={m} N={n} K={k} sparsity={sparsity} d={d} seed={seed}"
    )

    # Uniformly choose unique (row_block, column) vector positions.
    positions = rng.choice(max_blocks, size=blocks, replace=False)
    positions.sort()
    block_rows = positions // k
    cols = (positions % k).astype(np.int32, copy=False)

    # Each chosen vector contains d FP16 values, contiguous in A_data.bin.
    values_fp32 = rng.standard_normal((blocks, d), dtype=np.float32)
    values = values_fp32.astype(np.float16)
    del values_fp32

    boundaries = np.arange(row_blocks + 1, dtype=np.int64) * k
    indptr64 = np.searchsorted(positions, boundaries, side="left")
    if indptr64[-1] != blocks:
        raise RuntimeError("internal indptr generation error")
    indptr = indptr64.astype(np.int32)

    values.tofile(tmp_dir / "vector_csr" / "A_data.bin")
    cols.tofile(tmp_dir / "vector_csr" / "A_cols.bin")
    indptr.tofile(tmp_dir / "vector_csr" / "A_indptr.bin")

    write_text(
        tmp_dir / "vector_csr" / "A_vector_csr_meta.txt",
        (
            f"shape: {m} {k}\n"
            f"d: {d}\n"
            f"num_vector_blocks: {blocks}\n"
            f"row_blocks_count: {row_blocks}\n"
            "dtype: float16\n"
        ),
    )

    b = generate_b(
        tmp_dir / "B_dense.bin",
        rng,
        k,
        n,
        chunk_mebibytes,
    )
    write_text(
        tmp_dir / "B_dense_meta.txt",
        f"shape: {k} {n}\ndtype: float16\nlayout: row-major\n",
    )

    # Compute C one d-row block at a time. This avoids materializing dense A and
    # performs work proportional to A's actual nonzero vector count.
    c = np.memmap(
        tmp_dir / "C_dense.bin",
        dtype=np.float32,
        mode="w+",
        shape=(m, n),
    )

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
            b_selected = np.asarray(b[cols[start:end], :], dtype=np.float32)
            c[row_start:row_end, :] = a_block @ b_selected

        if row_block == 0 or (row_block + 1) % progress_step == 0:
            print(
                f"      reference progress: {row_block + 1}/{row_blocks}",
                flush=True,
            )

    c.flush()
    del c
    del b

    write_text(
        tmp_dir / "C_dense_meta.txt",
        (
            f"shape: {m} {n}\n"
            "dtype: float32\n"
            "layout: row-major\n"
            "reference: fp32(A_fp16) @ fp32(B_fp16)\n"
        ),
    )

    actual_nonzeros = blocks * d
    actual_sparsity = 100.0 * (1.0 - actual_nonzeros / float(m * k))
    manifest = {
        **case,
        "dataset_id": dataset_id,
        "seed": seed,
        "complete": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_contract": "fp16_inputs_fp32_reference",
        "actual_num_vector_blocks": blocks,
        "actual_nonzeros": actual_nonzeros,
        "actual_sparsity_percent": actual_sparsity,
        "layout": {
            "vector_csr/A_data.bin": "fp16, d contiguous values per vector",
            "vector_csr/A_cols.bin": "int32 column index per vector",
            "vector_csr/A_indptr.bin": "int32 row-block pointer",
            "B_dense.bin": "K x N row-major fp16",
            "C_dense.bin": "M x N row-major fp32 reference",
        },
        "files": sorted(
            str(path.relative_to(tmp_dir)).replace("\\", "/")
            for path in tmp_dir.rglob("*")
            if path.is_file()
        ),
    }
    write_text(
        tmp_dir / "manifest.json",
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
    )

    final_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.rename(final_dir)
    print(
        f"[ok]  dataset{dataset_id}/{name}: "
        f"{estimated_case_bytes(case) / MIB:.2f} MiB"
    )


def select_cases(cases: list[dict], names: list[str] | None) -> list[tuple[int, dict]]:
    indexed = list(enumerate(cases))
    if not names:
        return indexed
    wanted = set(names)
    selected = [(index, case) for index, case in indexed if case["name"] in wanted]
    found = {case["name"] for _, case in selected}
    missing = sorted(wanted - found)
    if missing:
        raise ValueError(f"unknown case name(s): {', '.join(missing)}")
    return selected


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        type=Path,
        default=script_dir / "spmm_1d_benchmark_cases.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=project_root / "datasets_error",
    )
    parser.add_argument("--replicas", type=int, default=3)
    parser.add_argument("--base-seed", type=int, default=20260714)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--chunk-mib",
        type=int,
        default=64,
        help="maximum temporary FP32 chunk size while generating B",
    )
    args = parser.parse_args()

    if args.replicas <= 0:
        parser.error("--replicas must be positive")
    if args.base_seed < 0:
        parser.error("--base-seed must be non-negative")
    if args.chunk_mib <= 0:
        parser.error("--chunk-mib must be positive")

    cases = load_cases(args.cases.resolve())
    selected = select_cases(cases, args.only)

    full_required = sum(
        estimated_case_bytes(case)
        for _ in range(args.replicas)
        for _, case in selected
    )

    missing_required = 0
    missing_count = 0
    out_resolved = args.out.resolve()
    for case_index, case in selected:
        for dataset_id in range(1, args.replicas + 1):
            final_dir = out_resolved / f"dataset{dataset_id}" / case["name"]
            manifest_path = final_dir / "manifest.json"
            complete = False
            if manifest_path.is_file() and not args.force:
                try:
                    manifest = json.loads(
                        manifest_path.read_text(encoding="utf-8")
                    )
                    complete = (
                        manifest.get("complete") is True
                        and int(manifest.get("seed", -1))
                        == case_seed(args.base_seed, dataset_id, case_index)
                        and manifest.get("data_contract")
                        == "fp16_inputs_fp32_reference"
                    )
                except (OSError, ValueError, TypeError):
                    complete = False
            if not complete:
                missing_count += 1
                missing_required += estimated_case_bytes(case)

    print(f"Cases:       {len(selected)}")
    print(f"Replicas:    {args.replicas}")
    print(f"Datasets:    {len(selected) * args.replicas}")
    print(f"Missing:     {missing_count}")
    print(f"Output:      {out_resolved}")
    print(f"Full size:   {full_required / GIB:.3f} GiB")
    print(f"To generate: {missing_required / GIB:.3f} GiB")
    print(f"Base seed:   {args.base_seed}")

    if args.dry_run:
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(args.out).free
    if free < int(missing_required * 1.05):
        raise RuntimeError(
            f"insufficient free space: need about "
            f"{missing_required / GIB:.3f} GiB for missing datasets, "
            f"free {free / GIB:.3f} GiB"
        )

    for _, case in selected:
        validate_case(case)

    # Case is outermost so dataset1/2/3 for a case are generated together.
    for case_index, case in selected:
        for dataset_id in range(1, args.replicas + 1):
            generate_case(
                case,
                case_index,
                dataset_id,
                args.base_seed,
                args.out.resolve(),
                args.force,
                args.chunk_mib,
            )

    print("\nAll requested datasets are complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
