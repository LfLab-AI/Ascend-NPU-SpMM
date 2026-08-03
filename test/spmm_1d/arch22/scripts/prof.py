#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parse msprof task_time_*.csv and print an AscSpMM timing summary.

Default output remains backward-compatible::

    M N K sparsity avg_ms effective_tflops dense_equiv_tflops

With ``--mix-details`` three diagnostic fields are appended::

    mix_aic_ms mix_aiv_max_ms mix_aiv_tasks_per_launch

``mix_aiv_max_ms`` is the average, over measured launches, of the longest
MIX_AIV task in each launch.  A mixed kernel normally emits one MIX_AIC row per
launch and one or more MIX_AIV rows per launch.  Taking the per-launch maximum
approximates the vector-side critical path without summing concurrently running
vector tasks.
"""

import argparse
import csv
import glob
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


def _to_float(value: object, default: float = 0.0) -> float:
    try:
        return float(str(value).strip().replace("\t", ""))
    except Exception:
        return default


def _to_int(value: object, default: int = 0) -> int:
    try:
        return int(str(value).strip())
    except Exception:
        return default


def find_latest_task_time_csv(prof_dir: str) -> str:
    patterns = [
        os.path.join(prof_dir, "PROF_*", "mindstudio_profiler_output", "task_time_*.csv"),
        os.path.join(prof_dir, "**", "task_time_*.csv"),
    ]

    candidates: List[str] = []
    for pattern in patterns:
        candidates.extend(glob.glob(pattern, recursive=True))

    candidates = sorted(set(candidates))
    if not candidates:
        raise FileNotFoundError(
            f"Cannot find task_time_*.csv under prof_dir={prof_dir!r}"
        )

    return max(candidates, key=lambda p: os.path.getmtime(p))


def kernel_name_matches(actual: str, requested: str, exact: bool) -> bool:
    if exact:
        return actual == requested
    if actual == requested:
        return True
    # Runtime dispatch launches either the unified workspace kernel or the
    # direct kernel. Let the default base name match both families.
    return requested == "spmm_1d_kernel" and actual.startswith("spmm_1d_kernel_")


def read_matching_rows(
    csv_path: str,
    kernel_name: str,
    exact_kernel_name: bool,
) -> List[Dict[str, object]]:
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows: List[Dict[str, object]] = []
        for row in reader:
            actual_name = str(row.get("kernel_name", "")).strip()
            if not kernel_name_matches(actual_name, kernel_name, exact_kernel_name):
                continue

            task_time_us = _to_float(row.get("task_time(us)", "0"))
            if task_time_us <= 0.0:
                continue

            enriched: Dict[str, object] = dict(row)
            enriched["_task_time_us"] = task_time_us
            enriched["_task_start_us"] = _to_float(row.get("task_start(us)", "0"))
            enriched["_task_id_int"] = _to_int(row.get("task_id", "0"))
            enriched["_kernel_name"] = actual_name
            enriched["_kernel_type"] = str(row.get("kernel_type", "")).strip()
            rows.append(enriched)

    if not rows:
        raise RuntimeError(
            f"No valid kernel rows found in {csv_path!r} for kernel_name={kernel_name!r}"
        )

    rows.sort(
        key=lambda row: (
            float(row.get("_task_start_us", 0.0)),
            int(row.get("_task_id_int", 0)),
        )
    )
    return rows


def rows_for_type(
    rows: Sequence[Dict[str, object]],
    kernel_type: str,
) -> List[Dict[str, object]]:
    selected = [row for row in rows if row.get("_kernel_type") == kernel_type]
    selected.sort(
        key=lambda row: (
            float(row.get("_task_start_us", 0.0)),
            int(row.get("_task_id_int", 0)),
        )
    )
    return selected


def select_measured_rows(
    rows: Sequence[Dict[str, object]],
    warmup: int,
    expected_runs: int,
    strict: bool,
    label: str,
) -> List[Dict[str, object]]:
    required = warmup + expected_runs
    if len(rows) <= warmup:
        raise RuntimeError(
            f"Only {len(rows)} {label} rows found, cannot skip warmup={warmup}"
        )

    if len(rows) < required:
        message = (
            f"Warning: expected at least {required} {label} rows "
            f"({warmup} warmup + {expected_runs} measured), got {len(rows)}. "
            "Averaging all rows after warmup."
        )
        if strict:
            raise RuntimeError(message)
        print(message, file=sys.stderr)
        return list(rows[warmup:])
    return list(rows[warmup:required])


def average_task_ms(rows: Sequence[Dict[str, object]]) -> float:
    if not rows:
        return math.nan
    avg_us = sum(float(row["_task_time_us"]) for row in rows) / float(len(rows))
    return avg_us / 1000.0


def compute_primary_average_ms(
    rows: Sequence[Dict[str, object]],
    preferred_kernel_type: str,
    warmup: int,
    expected_runs: int,
    strict: bool,
) -> Tuple[float, List[Dict[str, object]]]:
    preferred = rows_for_type(rows, preferred_kernel_type)
    selected = preferred if preferred else list(rows)
    measured = select_measured_rows(
        selected,
        warmup,
        expected_runs,
        strict,
        preferred_kernel_type if preferred else "kernel",
    )
    return average_task_ms(measured), selected


def compute_mix_aiv_critical_ms(
    aiv_rows: Sequence[Dict[str, object]],
    launch_reference_count: int,
    warmup: int,
    expected_runs: int,
    strict: bool,
) -> Tuple[float, int]:
    """Estimate per-launch vector critical-path duration.

    ``launch_reference_count`` should normally be the number of MIX_AIC rows.
    The AIV/AIC row-count ratio determines how many concurrent AIV task rows
    belong to one launch.  Rows are ordered by task start and grouped by that
    ratio; the maximum duration in each group is retained.
    """
    if not aiv_rows or launch_reference_count <= 0:
        return math.nan, 0

    ratio = float(len(aiv_rows)) / float(launch_reference_count)
    tasks_per_launch = max(1, int(round(ratio)))
    expected_aiv_rows = launch_reference_count * tasks_per_launch
    tolerance = max(1, tasks_per_launch // 2)
    if abs(len(aiv_rows) - expected_aiv_rows) > tolerance:
        message = (
            "Warning: MIX_AIV row count is not consistent with MIX_AIC launches: "
            f"aiv_rows={len(aiv_rows)}, aic_launches={launch_reference_count}, "
            f"inferred_tasks_per_launch={tasks_per_launch}."
        )
        if strict:
            raise RuntimeError(message)
        print(message, file=sys.stderr)

    ordered = sorted(
        aiv_rows,
        key=lambda row: (
            float(row.get("_task_start_us", 0.0)),
            int(row.get("_task_id_int", 0)),
        ),
    )
    launch_max_rows: List[Dict[str, object]] = []
    for start in range(0, len(ordered), tasks_per_launch):
        group = ordered[start:start + tasks_per_launch]
        if len(group) < tasks_per_launch:
            message = (
                f"Warning: ignoring incomplete MIX_AIV launch group with {len(group)} "
                f"of {tasks_per_launch} task rows."
            )
            if strict:
                raise RuntimeError(message)
            print(message, file=sys.stderr)
            break
        launch_max_rows.append(max(group, key=lambda row: float(row["_task_time_us"])))

    measured = select_measured_rows(
        launch_max_rows,
        warmup,
        expected_runs,
        strict,
        "MIX_AIV launch",
    )
    return average_task_ms(measured), tasks_per_launch


def _read_meta_dtype(meta_path: str) -> Optional[str]:
    try:
        with open(meta_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip().lower().startswith("dtype:"):
                    return line.split(":", 1)[1].strip().lower()
    except OSError:
        return None
    return None


def infer_actual_nnz_from_vector_csr(
    path: str,
    meta_path: Optional[str] = None,
) -> Optional[int]:
    """Infer the real A nonzero-value count from vector-CSR storage."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    if size <= 0:
        return None

    if meta_path is None:
        meta_path = os.path.join(os.path.dirname(path), "A_vector_csr_meta.txt")
    dtype = _read_meta_dtype(meta_path)

    if dtype in {"float16", "fp16", "half"}:
        element_bytes = 2
    elif dtype in {"float32", "fp32", "float"}:
        element_bytes = 4
    else:
        element_bytes = 2

    if size % element_bytes != 0:
        return None
    return size // element_bytes


def format_float(value: float, precision: int) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.{precision}f}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Print SPMM profiling summary: M N K sparsity avg_ms "
            "effective_tflops dense_equiv_tflops [MIX diagnostics]"
        )
    )
    parser.add_argument("M", type=int)
    parser.add_argument("N", type=int)
    parser.add_argument("K", type=int)
    parser.add_argument("sparsity", type=float)
    parser.add_argument("--prof-dir", default="prof")
    parser.add_argument("--csv", default=None, help="Optional explicit task_time_*.csv path")
    parser.add_argument("--kernel-name", default="spmm_1d_kernel")
    parser.add_argument("--exact-kernel-name", action="store_true")
    parser.add_argument("--preferred-kernel-type", default="MIX_AIC")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--header", action="store_true", help="Print a header before the data line")
    parser.add_argument("--mix-details", action="store_true", help="Append MIX_AIC/MIX_AIV timing fields")
    parser.add_argument("--precision", type=int, default=6)
    default_a_data = (
        Path(__file__).resolve().parent.parent / "data" / "vector_csr" / "A_data.bin"
    )
    parser.add_argument(
        "--a-data",
        default=str(default_a_data),
        help="vector_csr/A_data.bin path used to infer actual nnz(A)",
    )
    parser.add_argument(
        "--a-meta",
        default=None,
        help="optional A_vector_csr_meta.txt path used to identify FP16/FP32",
    )
    args = parser.parse_args()

    if args.warmup < 0 or args.runs <= 0:
        raise ValueError("--warmup must be >= 0 and --runs must be > 0")

    csv_path = args.csv if args.csv else find_latest_task_time_csv(args.prof_dir)
    rows = read_matching_rows(csv_path, args.kernel_name, args.exact_kernel_name)
    avg_ms, primary_rows = compute_primary_average_ms(
        rows,
        args.preferred_kernel_type,
        args.warmup,
        args.runs,
        args.strict,
    )

    dense_ops = 2.0 * float(args.M) * float(args.N) * float(args.K)
    dense_equiv_tflops = dense_ops / (avg_ms * 1.0e9)

    actual_nnz = infer_actual_nnz_from_vector_csr(args.a_data, args.a_meta)
    if actual_nnz is None:
        actual_nnz = int(
            round(float(args.M) * float(args.K) * (1.0 - args.sparsity / 100.0))
        )
    effective_ops = 2.0 * float(actual_nnz) * float(args.N)
    effective_tflops = effective_ops / (avg_ms * 1.0e9)

    aic_rows = rows_for_type(rows, "MIX_AIC")
    mix_aic_ms = math.nan
    if aic_rows:
        mix_aic_measured = select_measured_rows(
            aic_rows,
            args.warmup,
            args.runs,
            args.strict,
            "MIX_AIC",
        )
        mix_aic_ms = average_task_ms(mix_aic_measured)

    aiv_rows = rows_for_type(rows, "MIX_AIV")
    launch_reference_count = len(aic_rows) if aic_rows else len(primary_rows)
    mix_aiv_max_ms, mix_aiv_tasks = compute_mix_aiv_critical_ms(
        aiv_rows,
        launch_reference_count,
        args.warmup,
        args.runs,
        args.strict,
    )

    if args.header:
        header = "M N K sparsity avg_ms effective_tflops dense_equiv_tflops"
        if args.mix_details:
            header += " mix_aic_ms mix_aiv_max_ms mix_aiv_tasks_per_launch"
        print(header)

    sparsity_text = (
        str(int(args.sparsity)) if float(args.sparsity).is_integer() else str(args.sparsity)
    )
    fields = [
        str(args.M),
        str(args.N),
        str(args.K),
        sparsity_text,
        format_float(avg_ms, args.precision),
        format_float(effective_tflops, args.precision),
        format_float(dense_equiv_tflops, args.precision),
    ]
    if args.mix_details:
        fields.extend([
            format_float(mix_aic_ms, args.precision),
            format_float(mix_aiv_max_ms, args.precision),
            str(mix_aiv_tasks),
        ])
    print(" ".join(fields))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[prof.py] Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
