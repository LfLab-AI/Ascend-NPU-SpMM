#!/usr/bin/env python3
# Copyright (c) 2026 AscSpMM Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run all SpMM error datasets and collect machine-readable metrics.

The program temporarily makes <project>/data a symlink to one generated case,
runs the executable produced by the repository root build.sh in verify mode, parses the stable
SPMM_VERIFY_METRICS line, and appends one CSV row per dataset execution.

The CSV is resumable and is never rewritten unless --restart is explicitly used.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


METRIC_PREFIX = "SPMM_VERIFY_METRICS,"
CSV_FIELDS = [
    "case_name",
    "M",
    "N",
    "K",
    "sparsity",
    "d",
    "dataset_id",
    "seed",
    "max_upper_relative_error",
    "max_lower_relative_error",
    "mean_relative_error",
    "upper_count",
    "lower_count",
    "equal_count",
    "relative_denominator_floor",
    "non_finite_count",
    "mismatch_count",
    "process_exit_code",
    "verification_status",
]


def path_exists(path: Path) -> bool:
    return os.path.lexists(path)


def load_cases(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload["cases"] if isinstance(payload, dict) else payload


def select_cases(cases: list[dict], names: Optional[list[str]]) -> list[dict]:
    if not names:
        return cases
    wanted = set(names)
    selected = [case for case in cases if case["name"] in wanted]
    found = {case["name"] for case in selected}
    missing = sorted(wanted - found)
    if missing:
        raise ValueError(f"unknown case name(s): {', '.join(missing)}")
    return selected


def read_completed(csv_path: Path) -> set[tuple[str, int]]:
    if not csv_path.exists():
        return set()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != CSV_FIELDS:
            raise ValueError(
                f"CSV header mismatch in {csv_path}: {reader.fieldnames}"
            )
        completed = set()
        for row in reader:
            completed.add((row["case_name"], int(row["dataset_id"])))
        return completed


def append_row(csv_path: Path, row: dict[str, object]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def parse_metric_line(log_text: str) -> dict[str, str]:
    lines = [line.strip() for line in log_text.splitlines()
             if line.startswith(METRIC_PREFIX)]
    if len(lines) != 1:
        raise RuntimeError(
            f"expected exactly one {METRIC_PREFIX!r} line, found {len(lines)}"
        )

    fields = lines[0].split(",")
    if len(fields) != 13:
        raise RuntimeError(
            f"unexpected metric field count {len(fields)}: {lines[0]}"
        )

    return {
        "M": fields[1],
        "N": fields[2],
        "K": fields[3],
        "max_upper_relative_error": fields[4],
        "max_lower_relative_error": fields[5],
        "mean_relative_error": fields[6],
        "upper_count": fields[7],
        "lower_count": fields[8],
        "equal_count": fields[9],
        "relative_denominator_floor": fields[10],
        "non_finite_count": fields[11],
        "mismatch_count": fields[12],
    }


def validate_dataset(case: dict, dataset_id: int, case_dir: Path) -> dict:
    manifest_path = case_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise ValueError(f"incomplete dataset: {case_dir}")
    if manifest.get("data_contract") != "fp16_inputs_fp32_reference":
        raise ValueError(f"wrong data contract: {case_dir}")
    if int(manifest.get("dataset_id", -1)) != dataset_id:
        raise ValueError(f"dataset_id mismatch: {case_dir}")

    for key in ("M", "N", "K", "sparsity", "d"):
        if int(manifest.get(key, -1)) != int(case[key]):
            raise ValueError(f"{key} mismatch in {manifest_path}")

    required = [
        "vector_csr/A_data.bin",
        "vector_csr/A_cols.bin",
        "vector_csr/A_indptr.bin",
        "vector_csr/A_vector_csr_meta.txt",
        "B_dense.bin",
        "C_dense.bin",
    ]
    missing = [name for name in required if not (case_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing dataset files in {case_dir}: {missing}")
    return manifest


class DataPathSwitcher:
    def __init__(self, project_root: Path, datasets_root: Path):
        self.project_root = project_root
        self.datasets_root = datasets_root.resolve()
        self.active = project_root / "data"
        self.backup = project_root / f".data_before_error_test_{os.getpid()}"
        self.had_original = False

    def recover_stale(self) -> None:
        backups = sorted(self.project_root.glob(".data_before_error_test_*"))
        if not backups:
            return

        if len(backups) != 1:
            raise RuntimeError(
                "multiple stale data backups found; inspect manually: "
                + ", ".join(str(path) for path in backups)
            )

        backup = backups[0]
        active_is_managed_link = False
        if self.active.is_symlink():
            try:
                target = self.active.resolve()
                active_is_managed_link = (
                    target == self.datasets_root
                    or self.datasets_root in target.parents
                )
            except OSError:
                active_is_managed_link = True

        if not path_exists(self.active) or active_is_managed_link:
            if path_exists(self.active):
                self.active.unlink()
            backup.rename(self.active)
            print(f"Recovered stale original data directory from {backup}")
            return

        raise RuntimeError(
            f"stale backup {backup} exists while {self.active} is also present; "
            "inspect both paths before continuing"
        )

    def __enter__(self) -> "DataPathSwitcher":
        self.recover_stale()
        if path_exists(self.backup):
            raise RuntimeError(f"backup path already exists: {self.backup}")
        if path_exists(self.active):
            self.active.rename(self.backup)
            self.had_original = True
        return self

    def activate(self, source: Path) -> None:
        if path_exists(self.active):
            if self.active.is_symlink():
                self.active.unlink()
            else:
                raise RuntimeError(f"unexpected non-symlink active data: {self.active}")
        os.symlink(source.resolve(), self.active, target_is_directory=True)

    def restore(self) -> None:
        if path_exists(self.active):
            if self.active.is_symlink():
                self.active.unlink()
            else:
                raise RuntimeError(
                    f"refusing to remove unexpected real directory: {self.active}"
                )
        if self.had_original and self.backup.exists():
            self.backup.rename(self.active)

    def __exit__(self, exc_type, exc, tb) -> None:
        self.restore()


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    scripts_dir = project_root / "scripts"
    repo_root = project_root.parents[2]

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        type=Path,
        default=script_dir / "spmm_1d_benchmark_cases.json",
    )
    parser.add_argument(
        "--datasets",
        type=Path,
        default=project_root / "datasets_error",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=scripts_dir / "error_test_results",
    )
    parser.add_argument(
        "--executable",
        type=Path,
        default=repo_root / "build" / "test" / "spmm_1d" / "spmm_1d_test",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dataset-ids", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--denominator-floor", type=float, default=0.1)
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()

    if args.device < 0:
        parser.error("--device must be non-negative")
    if any(dataset_id <= 0 for dataset_id in args.dataset_ids):
        parser.error("--dataset-ids must be positive")
    if not args.denominator_floor > 0:
        parser.error("--denominator-floor must be positive")

    cases = select_cases(load_cases(args.cases.resolve()), args.only)
    executable = args.executable.resolve()
    datasets_root = args.datasets.resolve()
    output_root = args.output.resolve()
    csv_path = output_root / "spmm_1d_error_metrics.csv"

    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise FileNotFoundError(
            f"compiled executable not found or not executable: {executable}\n"
            "Compile once before running this script."
        )

    output_root.mkdir(parents=True, exist_ok=True)
    if args.restart and csv_path.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_csv = csv_path.with_name(f"{csv_path.stem}.before_{stamp}.csv")
        csv_path.rename(backup_csv)
        print(f"Previous CSV moved to {backup_csv}")

    completed = read_completed(csv_path)
    expected = len(cases) * len(args.dataset_ids)

    print("=" * 64)
    print("SPMM error batch test")
    print(f"Cases:              {len(cases)}")
    print(f"Datasets per case:  {args.dataset_ids}")
    print(f"Expected executions:{expected}")
    print(f"Executable:         {executable}")
    print(f"Dataset root:       {datasets_root}")
    print(f"Denominator floor:  {args.denominator_floor}")
    print(f"Output CSV:         {csv_path}")
    print("Compilation:        provided by the repository root build.sh")
    print("=" * 64)

    executed = 0
    skipped = 0

    with DataPathSwitcher(project_root, datasets_root) as switcher:
        for case in cases:
            name = str(case["name"])
            for dataset_id in args.dataset_ids:
                key = (name, dataset_id)
                if key in completed:
                    print(f"[skip] dataset{dataset_id}/{name}: already in CSV")
                    skipped += 1
                    continue

                case_dir = datasets_root / f"dataset{dataset_id}" / name
                manifest = validate_dataset(case, dataset_id, case_dir)
                switcher.activate(case_dir)

                log_dir = output_root / f"dataset{dataset_id}" / name
                log_dir.mkdir(parents=True, exist_ok=True)
                log_path = log_dir / "verify.log"

                env = os.environ.copy()
                env["SPMM_VERIFY_REL_DENOM_FLOOR"] = str(args.denominator_floor)
                env.pop("SPMM_VERIFY_METRICS_FILE", None)
                env.pop("SPMM_MEMORY_HOLD_MS", None)

                command = [
                    str(executable),
                    str(case["M"]),
                    str(case["N"]),
                    str(case["K"]),
                    "1",
                    str(args.device),
                    str(switcher.active),
                ]

                print(
                    f"[run] dataset{dataset_id}/{name} "
                    f"(seed={manifest['seed']})"
                )
                with log_path.open("w", encoding="utf-8") as log_handle:
                    completed_process = subprocess.run(
                        command,
                        cwd=executable.parent,
                        env=env,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )

                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                try:
                    metrics = parse_metric_line(log_text)
                except Exception as exc:
                    print(f"ERROR: metrics missing for {name}, dataset{dataset_id}")
                    print(f"Log: {log_path}")
                    raise RuntimeError(str(exc)) from exc

                for dim in ("M", "N", "K"):
                    if int(metrics[dim]) != int(case[dim]):
                        raise RuntimeError(
                            f"{dim} mismatch in metric output for {name}: "
                            f"{metrics[dim]} vs {case[dim]}"
                        )

                mismatch_count = int(metrics["mismatch_count"])
                non_finite_count = int(metrics["non_finite_count"])
                status = (
                    "PASS"
                    if completed_process.returncode == 0
                    and mismatch_count == 0
                    and non_finite_count == 0
                    else "FAIL"
                )

                row = {
                    "case_name": name,
                    "M": case["M"],
                    "N": case["N"],
                    "K": case["K"],
                    "sparsity": case["sparsity"],
                    "d": case["d"],
                    "dataset_id": dataset_id,
                    "seed": manifest["seed"],
                    **metrics,
                    "process_exit_code": completed_process.returncode,
                    "verification_status": status,
                }
                append_row(csv_path, row)
                completed.add(key)
                executed += 1

                print(
                    f"      upper={metrics['max_upper_relative_error']} "
                    f"lower={metrics['max_lower_relative_error']} "
                    f"mean={metrics['mean_relative_error']} "
                    f"status={status}"
                )
                if completed_process.returncode != 0:
                    print(
                        "      note: non-zero exit was retained in CSV; "
                        "the batch continues because metrics were produced"
                    )

    final_completed = read_completed(csv_path)
    selected_keys = {
        (str(case["name"]), dataset_id)
        for case in cases
        for dataset_id in args.dataset_ids
    }
    final_count = len(final_completed & selected_keys)

    print("=" * 64)
    print(f"New executions: {executed}")
    print(f"Skipped:        {skipped}")
    print(f"Completed:      {final_count}/{expected}")
    print(f"CSV:            {csv_path}")
    print("=" * 64)

    if final_count != expected:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
