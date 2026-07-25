#!/usr/bin/env python3
# Copyright (c) 2026 AscSpMM Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Version 2: calculate requested SpMM GM and parse measured msprof APP HBM peak.

Subcommands:
  input      Sum the four binary input files used by the profiling host path.
  requested  Reproduce the verifyLevel=0 aclrtMalloc request sizes in main.cpp.
  msprof     Read process-level APP HBM samples from msprof output.
  report     Combine all three results into one JSON document.

The two device-memory metrics have deliberately different meanings:
  requested_device_gm_MiB
      Static sum of the byte counts passed by the SpMM host code to aclrtMalloc.
  msprof_app_hbm_peak_MiB
      Maximum APP-level HBM sample observed by msprof during the real run.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

MIB = 1024.0 * 1024.0


class MemoryParseError(RuntimeError):
    pass


def _norm(value: object) -> str:
    return "".join(ch.lower() for ch in str(value).strip() if ch.isalnum())


def _to_float(value: object) -> Optional[float]:
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _unit_scale_to_bytes(column_name: str) -> float:
    name = column_name.lower().replace(" ", "")
    if "gib" in name or "(gb)" in name or name.endswith("gb"):
        return 1024.0 ** 3
    if "mib" in name or "(mb)" in name or name.endswith("mb"):
        return 1024.0 ** 2
    if "kib" in name or "(kb)" in name or name.endswith("kb"):
        return 1024.0
    # The SQLite NPU_MEM schema uses bytes. Legacy CSV normally spells hbm(KB).
    return 1.0


def _is_app_type(value: object) -> bool:
    normalized = _norm(value)
    return normalized in {
        "app",
        "application",
        "process",
        "processlevel",
        "applicationlevel",
    } or normalized.startswith("app")


def _device_matches(value: object, requested: Optional[int]) -> bool:
    if requested is None:
        return True
    number = _to_float(value)
    return number is not None and int(number) == requested


def ceil_div(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError("divisor must be positive")
    return (a + b - 1) // b


def align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return ceil_div(value, alignment) * alignment


def select_tiling(
    max_vectors_per_row: int,
    n_columns: int,
    mode: str,
) -> tuple[int, int, int, str, str]:
    """Keep thresholds synchronized with sparse/spmm_1d/arch22/spmm_1d.h."""
    normalized = (mode or "auto").strip().lower()
    aliases = {"off": "baseline", "0": "baseline", "512": "aic16_bpack512"}
    normalized = aliases.get(normalized, normalized)
    valid = {
        "auto", "baseline", "aic8_bpack512",
        "aic16_bpack512", "aic16_bpack1024",
    }
    if normalized not in valid:
        raise ValueError(
            "tiling_mode must be auto, baseline, aic8_bpack512, "
            "aic16_bpack512, or aic16_bpack1024"
        )
    prefix = "spmm_1d_kernel_"
    if normalized == "baseline":
        return 8, 256, 64, prefix + "aic8_ktile256", normalized
    if normalized == "aic8_bpack512":
        return 8, 256, 32, prefix + "aic8_ktile256_bpack512", normalized
    if normalized == "aic16_bpack512":
        return 16, 128, 32, prefix + "aic16_ktile128_bpack512", normalized
    if normalized == "aic16_bpack1024":
        return 16, 128, 64, prefix + "aic16_ktile128_bpack1024", normalized
    if max_vectors_per_row <= 160:
        if n_columns <= 1024:
            return 16, 128, 32, prefix + "aic16_ktile128_bpack512", normalized
        return 16, 128, 64, prefix + "aic16_ktile128_bpack1024", normalized
    if max_vectors_per_row <= 256:
        return 8, 256, 64, prefix + "aic8_ktile256", normalized
    if max_vectors_per_row <= 512:
        return 4, 512, 64, prefix + "aic4_ktile512", normalized
    if max_vectors_per_row <= 1024:
        return 2, 1024, 64, prefix + "aic2_ktile1024", normalized
    return 1, 2048, 64, prefix + "aic1_ktile2048", normalized


def _read_int32_file(path: Path) -> list[int]:
    raw = path.read_bytes()
    if not raw or len(raw) % 4 != 0:
        raise ValueError(f"invalid int32 file length: {path} has {len(raw)} bytes")
    values = array("i")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    return list(values)


def _required_input_files(dataset_dir: Path) -> dict[str, Path]:
    return {
        "A_data": dataset_dir / "vector_csr" / "A_data.bin",
        "A_cols": dataset_dir / "vector_csr" / "A_cols.bin",
        "A_indptr": dataset_dir / "vector_csr" / "A_indptr.bin",
        "B_dense": dataset_dir / "B_dense.bin",
    }


def _validate_files(files: dict[str, Path]) -> None:
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing input file(s): " + ", ".join(missing))


def input_binary_bytes(dataset_dir: Path) -> int:
    files = _required_input_files(dataset_dir)
    _validate_files(files)
    return sum(path.stat().st_size for path in files.values())


def requested_device_gm_report(
    dataset_dir: Path,
    M: int,
    N: int,
    K: int,
    d: int,
    vec_length: int,
    pipe_depth: int,
    core_num: int,
    tiling_mode: str,
) -> dict[str, Any]:
    """Reproduce main.cpp's verifyLevel=0 explicit device allocations.

    This does not estimate allocator pages or ACL runtime internals. It sums the
    exact byte-count expressions used for d_values, d_col_indices, d_row_offsets,
    the per-core d_b_pack_workspace ring, d_B, and d_C.
    """
    for name, value in {
        "M": M,
        "N": N,
        "K": K,
        "d": d,
        "vec_length": vec_length,
        "pipe_depth": pipe_depth,
        "core_num": core_num,
    }.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive")

    files = _required_input_files(dataset_dir)
    _validate_files(files)

    a_data_bytes = files["A_data"].stat().st_size
    a_cols_bytes = files["A_cols"].stat().st_size
    if a_data_bytes % 2 != 0:
        raise ValueError(f"A_data.bin size must be divisible by fp16 size: {a_data_bytes}")
    if a_cols_bytes % 4 != 0:
        raise ValueError(f"A_cols.bin size must be divisible by int32 size: {a_cols_bytes}")

    row_offsets = _read_int32_file(files["A_indptr"])
    num_values = a_data_bytes // 2
    num_vectors = a_cols_bytes // 4
    if num_values != num_vectors * d:
        raise ValueError(
            f"A_data.bin contains {num_values} fp16 values, expected "
            f"num_vectors*d={num_vectors * d}"
        )

    expected_b_bytes = K * N * 2
    actual_b_bytes = files["B_dense"].stat().st_size
    if actual_b_bytes != expected_b_bytes:
        hint = " (looks like old float32 B)" if actual_b_bytes == expected_b_bytes * 2 else ""
        raise ValueError(
            f"B_dense.bin size mismatch: actual={actual_b_bytes}, "
            f"expected fp16={expected_b_bytes}{hint}"
        )

    if row_offsets[0] != 0:
        raise ValueError(f"A_indptr must start at 0, got {row_offsets[0]}")
    if any(row_offsets[i + 1] < row_offsets[i] for i in range(len(row_offsets) - 1)):
        raise ValueError("A_indptr must be monotonically non-decreasing")
    if row_offsets[-1] != num_vectors:
        raise ValueError(
            f"A_indptr[-1]={row_offsets[-1]} but A_cols.bin contains {num_vectors} vectors"
        )

    # main.cpp currently uses its compile-time vec_length (16), not the JSON d,
    # for num_row_blocks and N alignment. All current benchmark cases use d=16.
    num_row_blocks = ceil_div(M, vec_length)
    if len(row_offsets) < num_row_blocks + 1:
        raise ValueError(
            f"A_indptr has {len(row_offsets)} entries; need at least {num_row_blocks + 1}"
        )

    row_counts = [row_offsets[i + 1] - row_offsets[i] for i in range(num_row_blocks)]
    max_vectors_per_row = max(row_counts) if row_counts else 0
    (aic_n_batch, sparse_k_tile, b_pack_n_batch, selected_kernel,
     effective_tiling_mode) = select_tiling(max_vectors_per_row, N, tiling_mode)

    n_alignment = aic_n_batch * vec_length
    n_kernel = align_up(N, n_alignment)
    b_pack_batch_cols = b_pack_n_batch * vec_length
    launched_core_num = min(num_row_blocks, core_num)
    max_row_k_round = max(
        (align_up(count, 16) for count in row_counts),
        default=0,
    )
    b_pack_slot_stride_elems = max_row_k_round * b_pack_batch_cols
    total_b_pack_elems = (
        launched_core_num * pipe_depth * b_pack_slot_stride_elems
    )

    components = {
        "runtime_A_values_fp16_bytes": a_data_bytes,
        "runtime_A_cols_bytes": num_vectors * 4,
        "runtime_A_indptr_bytes": len(row_offsets) * 4,
        "runtime_b_pack_workspace_bytes": max(
            512,
            align_up(total_b_pack_elems * 2, 512),
        ),
        "runtime_B_padded_fp16_bytes": K * n_kernel * 2,
        "runtime_C_output_fp32_bytes": M * n_kernel * 4,
    }
    total = sum(components.values())

    return {
        "requested_device_gm_bytes": total,
        "requested_device_gm_MiB": total / MIB,
        "components_bytes": components,
        "num_vector_blocks": num_vectors,
        "num_A_values": num_values,
        "num_row_blocks": num_row_blocks,
        "max_vectors_per_row": max_vectors_per_row,
        "selected_kernel": selected_kernel,
        "tiling_mode": effective_tiling_mode,
        "aic_n_batch": aic_n_batch,
        "sparse_k_tile": sparse_k_tile,
        "N_original": N,
        "N_kernel": n_kernel,
        "N_padding": n_kernel - N,
        "vec_length": vec_length,
        "B_PACK_N_BATCH": b_pack_n_batch,
        "B_PACK_PIPE_DEPTH": pipe_depth,
        "runtime_aicore_count": core_num,
        "launched_core_count": launched_core_num,
        "max_row_k_round": max_row_k_round,
        "b_pack_slot_stride_elems": b_pack_slot_stride_elems,
        "total_b_pack_elems": total_b_pack_elems,
        "debug_buffer_included": False,
    }


@dataclass
class HbmSamples:
    source: str
    values_bytes: list[float]

    @property
    def peak_bytes(self) -> float:
        if not self.values_bytes:
            raise MemoryParseError(f"no APP HBM samples in {self.source}")
        return max(self.values_bytes)


def _find_column(fieldnames: Iterable[str], aliases: set[str]) -> Optional[str]:
    for name in fieldnames:
        if _norm(name) in aliases:
            return name
    return None


def _find_event_column(fieldnames: Iterable[str]) -> Optional[str]:
    exact = _find_column(
        fieldnames,
        {"event", "type", "eventtype", "memorytype", "sampletype", "recordtype"},
    )
    if exact is not None:
        return exact
    for name in fieldnames:
        normalized = _norm(name)
        if "event" in normalized or normalized.endswith("type"):
            return name
    return None


def _find_hbm_usage_column(fieldnames: Iterable[str]) -> Optional[str]:
    exact = _find_column(
        fieldnames,
        {
            "hbm", "hbmkb", "hbmmb", "hbmgb", "hbmbytes",
            "hbmusage", "hbmusagekb", "hbmusagemb", "hbmused",
            "hbmusedkb", "hbmusedmb", "hbmmemory", "hbmmemorykb",
        },
    )
    if exact is not None:
        return exact
    for name in fieldnames:
        normalized = _norm(name)
        if "hbm" not in normalized:
            continue
        # Exclude traffic/rate columns. We need capacity usage, not bandwidth.
        if any(token in normalized for token in ("bandwidth", "throughput", "readbw", "writebw", "rate")):
            continue
        return name
    return None


def _read_npu_mem_csv(path: Path, device_id: Optional[int]) -> Optional[HbmSamples]:
    try:
        handle = path.open("r", encoding="utf-8-sig", newline="")
    except (OSError, UnicodeError):
        return None
    with handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return None

        fields = list(reader.fieldnames)
        event_col = _find_event_column(fields)
        device_col = _find_column(fields, {"deviceid", "device", "deviceindex"})
        hbm_col = _find_hbm_usage_column(fields)
        if event_col is None or hbm_col is None:
            return None

        scale = _unit_scale_to_bytes(hbm_col)
        samples: list[float] = []
        for row in reader:
            if not _is_app_type(row.get(event_col, "")):
                continue
            if device_col is not None and not _device_matches(row.get(device_col, ""), device_id):
                continue
            value = _to_float(row.get(hbm_col, ""))
            if value is None or value < 0:
                continue
            samples.append(value * scale)
    return HbmSamples(str(path), samples) if samples else None


def _table_name(conn: sqlite3.Connection, requested: str) -> Optional[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    for (name,) in rows:
        if str(name).lower() == requested.lower():
            return str(name)
    return None


def _column_map(conn: sqlite3.Connection, table: str) -> dict[str, str]:
    safe = table.replace('"', '""')
    return {_norm(row[1]): str(row[1]) for row in conn.execute(f'PRAGMA table_info("{safe}")')}


def _load_string_ids(conn: sqlite3.Connection) -> dict[int, str]:
    table = _table_name(conn, "STRING_IDS")
    if table is None:
        return {}
    columns = _column_map(conn, table)
    id_col = columns.get("id")
    value_col = columns.get("value")
    if not id_col or not value_col:
        return {}
    safe_t = table.replace('"', '""')
    safe_i = id_col.replace('"', '""')
    safe_v = value_col.replace('"', '""')
    result: dict[int, str] = {}
    for raw_id, raw_value in conn.execute(f'SELECT "{safe_i}", "{safe_v}" FROM "{safe_t}"'):
        try:
            result[int(raw_id)] = str(raw_value)
        except (TypeError, ValueError):
            continue
    return result


def _read_npu_mem_db(path: Path, device_id: Optional[int]) -> Optional[HbmSamples]:
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error:
        return None

    try:
        table = _table_name(conn, "NPU_MEM")
        if table is None:
            return None
        columns = _column_map(conn, table)
        type_col = columns.get("type") or columns.get("event")
        hbm_col = columns.get("hbm") or columns.get("hbmbytes")
        device_col = columns.get("deviceid") or columns.get("device")
        if type_col is None or hbm_col is None:
            return None

        selected = [type_col, hbm_col] + ([device_col] if device_col is not None else [])
        safe_table = table.replace('"', '""')
        safe_selected = ", ".join(f'"{c.replace(chr(34), chr(34) * 2)}"' for c in selected)
        rows = conn.execute(f'SELECT {safe_selected} FROM "{safe_table}"')
        string_ids = _load_string_ids(conn)

        samples: list[float] = []
        for row in rows:
            raw_type = row[0]
            resolved_type: object = raw_type
            try:
                resolved_type = string_ids.get(int(raw_type), raw_type)
            except (TypeError, ValueError):
                pass
            if not _is_app_type(resolved_type):
                continue
            raw_hbm = _to_float(row[1])
            if raw_hbm is None or raw_hbm < 0:
                continue
            if device_col is not None and not _device_matches(row[2], device_id):
                continue
            # Official NPU_MEM database hbm fields are bytes.
            samples.append(raw_hbm)
        return HbmSamples(str(path), samples) if samples else None
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def collect_msprof_hbm(prof_dir: Path, device_id: Optional[int]) -> HbmSamples:
    if not prof_dir.exists():
        raise MemoryParseError(f"profiling directory does not exist: {prof_dir}")

    csv_candidates = sorted(
        {
            *prof_dir.rglob("npu_mem_*.csv"),
            *prof_dir.rglob("*npu*mem*.csv"),
            *prof_dir.rglob("*.csv"),
        },
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    csv_results = [result for path in csv_candidates if (result := _read_npu_mem_csv(path, device_id))]
    if csv_results:
        return HbmSamples(
            ";".join(result.source for result in csv_results),
            [value for result in csv_results for value in result.values_bytes],
        )

    db_candidates = sorted(
        {*prof_dir.rglob("*.db"), *prof_dir.rglob("*.sqlite")},
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    db_results = [result for path in db_candidates if (result := _read_npu_mem_db(path, device_id))]
    if db_results:
        return HbmSamples(
            ";".join(result.source for result in db_results),
            [value for result in db_results for value in result.values_bytes],
        )

    discovered = sorted(str(path.relative_to(prof_dir)) for path in prof_dir.rglob("*") if path.is_file())
    preview = "\n  ".join(discovered[:80]) or "<no files>"
    raise MemoryParseError(
        "cannot find process-level APP HBM samples in msprof output. "
        "Expected npu_mem_*.csv or a database containing NPU_MEM.\n"
        f"Files seen under {prof_dir}:\n  {preview}"
    )


def msprof_hbm_report(prof_dir: Path, device_id: Optional[int], min_samples: int) -> dict[str, Any]:
    result = collect_msprof_hbm(prof_dir, device_id)
    sample_count = len(result.values_bytes)
    if sample_count < min_samples:
        raise MemoryParseError(
            f"only {sample_count} APP HBM sample(s) found; need at least {min_samples}. "
            "Increase SPMM_MEMORY_HOLD_MS or verify --sys-hardware-mem-freq."
        )
    return {
        "msprof_app_hbm_peak_bytes": int(round(result.peak_bytes)),
        "msprof_app_hbm_peak_MiB": result.peak_bytes / MIB,
        "app_hbm_sample_count": sample_count,
        "source": result.source,
    }


def _add_requested_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--K", type=int, required=True)
    parser.add_argument("--d", type=int, default=16)
    parser.add_argument("--vec-length", type=int, default=16)
    parser.add_argument("--pipe-depth", type=int, default=2)
    parser.add_argument("--tiling-mode", default="auto")
    parser.add_argument(
        "--core-num",
        type=int,
        required=True,
        help="runtime AI Core count; batch scripts query this from the executable",
    )


def _add_msprof_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prof-dir", type=Path, required=True)
    parser.add_argument("--device-id", type=int, default=None)
    parser.add_argument("--min-samples", type=int, default=3)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    input_parser = subparsers.add_parser("input", help="calculate input binary footprint")
    input_parser.add_argument("--dataset-dir", type=Path, required=True)
    input_parser.add_argument("--precision", type=int, default=6)
    input_parser.add_argument("--json", action="store_true", dest="as_json")

    requested_parser = subparsers.add_parser("requested", help="calculate explicit aclrtMalloc requests")
    _add_requested_args(requested_parser)
    requested_parser.add_argument("--precision", type=int, default=6)
    requested_parser.add_argument("--json", action="store_true", dest="as_json")

    prof_parser = subparsers.add_parser("msprof", help="extract peak APP HBM from msprof output")
    _add_msprof_args(prof_parser)
    prof_parser.add_argument("--precision", type=int, default=6)
    prof_parser.add_argument("--json", action="store_true", dest="as_json")

    report_parser = subparsers.add_parser("report", help="combine input, requested, and measured results")
    _add_requested_args(report_parser)
    _add_msprof_args(report_parser)
    report_parser.add_argument("--case-name", default="")
    report_parser.add_argument("--sparsity", default="")
    report_parser.add_argument("--precision", type=int, default=6)

    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.command == "input":
        total = input_binary_bytes(args.dataset_dir)
        payload = {"input_binary_bytes": total, "input_binary_MiB": total / MIB}
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"{payload['input_binary_MiB']:.{args.precision}f}")
        return 0

    if args.command == "requested":
        payload = requested_device_gm_report(
            args.dataset_dir, args.M, args.N, args.K, args.d,
            args.vec_length, args.pipe_depth, args.core_num,
            args.tiling_mode,
        )
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"{payload['requested_device_gm_MiB']:.{args.precision}f}")
        return 0

    if args.command == "msprof":
        payload = msprof_hbm_report(args.prof_dir, args.device_id, args.min_samples)
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"{payload['msprof_app_hbm_peak_MiB']:.{args.precision}f}")
        return 0

    input_bytes = input_binary_bytes(args.dataset_dir)
    requested = requested_device_gm_report(
        args.dataset_dir, args.M, args.N, args.K, args.d,
        args.vec_length, args.pipe_depth, args.core_num,
        args.tiling_mode,
    )
    measured = msprof_hbm_report(args.prof_dir, args.device_id, args.min_samples)
    payload = {
        "case_name": args.case_name,
        "M": args.M,
        "N": args.N,
        "K": args.K,
        "sparsity": args.sparsity,
        "input_binary_bytes": input_bytes,
        "input_binary_MiB": input_bytes / MIB,
        **requested,
        **measured,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[spmm_1d_msprof_memory.py] Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
