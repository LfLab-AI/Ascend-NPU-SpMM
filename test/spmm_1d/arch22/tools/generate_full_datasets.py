#!/usr/bin/env python3
"""Generate reusable SpMM datasets for time and memory batch tests.

Published data contract:
  vector_csr/A_data.bin    fp16
  vector_csr/A_cols.bin    int32
  vector_csr/A_indptr.bin  int32
  B_dense.bin              fp16, K x N row-major
  C_dense.bin              fp32, M x N row-major reference

The script deliberately calls scripts/spmm_1d_gen_data.py with dtype="fp16" instead
of relying on that module's default. The generator quantizes A/B to FP16,
computes the host reference from those exact quantized values in FP32, and
stores C as FP32.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import zlib
from datetime import datetime, timezone
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path
from typing import Optional


TOOL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOL_DIR.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
DEFAULT_CASES = TOOL_DIR / "spmm_1d_benchmark_cases.json"
DEFAULT_OUT = PROJECT_ROOT / "datasets"
CASE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
DATA_CONTRACT = "fp16_inputs_fp32_reference"
GENERATOR_VERSION = 3


def normalize_sparsity(value: object) -> float:
    sparsity = float(value)
    if not math.isfinite(sparsity) or not 0.0 <= sparsity < 100.0:
        raise ValueError(f"sparsity must be finite and in [0, 100), got {value}")
    return sparsity


def num_vector_blocks(case: dict) -> int:
    m, k, d = (int(case[key]) for key in ("M", "K", "d"))
    sparsity = normalize_sparsity(case["sparsity"])
    density = (Decimal("100") - Decimal(str(sparsity))) / Decimal("100")
    target = Decimal(m) * Decimal(k) * density / Decimal(d)
    blocks = int(target.to_integral_value(rounding=ROUND_FLOOR))
    return max(1, min(blocks, (m // d) * k))


def load_cases(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    cases = payload["cases"] if isinstance(payload, dict) else payload
    if not isinstance(cases, list):
        raise ValueError("cases JSON must contain a list")
    return cases


def build_custom_case(args: argparse.Namespace) -> Optional[dict]:
    values = {
        "name": args.name,
        "M": args.m,
        "N": args.n,
        "K": args.k,
        "sparsity": args.sparsity,
        "d": args.d,
    }
    provided = {key for key, value in values.items() if value is not None}
    if not provided:
        return None

    missing = [key for key, value in values.items() if value is None]
    if missing:
        raise ValueError(
            "custom case requires all of --name, --m, --n, --k, "
            "--sparsity, and --d; missing: "
            + ", ".join("--" + key.lower() for key in missing)
        )

    name = str(args.name)
    if not CASE_NAME_RE.match(name):
        raise ValueError(
            "--name may only contain letters, digits, underscore, dot, and "
            "dash, and must start with a letter or digit"
        )

    for key in ("m", "n", "k", "d"):
        if getattr(args, key) <= 0:
            raise ValueError(f"--{key} must be a positive integer")
    if args.sparsity < 0 or args.sparsity >= 100:
        raise ValueError("--sparsity must be in [0, 100)")
    if args.m % args.d != 0:
        raise ValueError("--m must be divisible by --d")

    return {
        "name": name,
        "M": args.m,
        "N": args.n,
        "K": args.k,
        "sparsity": args.sparsity,
        "d": args.d,
        "source_hint": args.source_hint or "custom full dataset",
    }


def validate_case(case: dict) -> None:
    for key in ("name", "M", "N", "K", "sparsity", "d"):
        if key not in case:
            raise ValueError(f"case is missing {key}: {case}")
    m, n, k, d = (int(case[key]) for key in ("M", "N", "K", "d"))
    sparsity = normalize_sparsity(case["sparsity"])
    if min(m, n, k, d) <= 0:
        raise ValueError(f"dimensions must be positive: {case['name']}")
    if m % d != 0:
        raise ValueError(f"M must be divisible by d: {case['name']}")


def case_seed(base_seed: int, case: dict) -> int:
    # Stable across Python versions and independent of case ordering.
    suffix = zlib.crc32(str(case["name"]).encode("utf-8")) & 0xFFFFFFFF
    return (base_seed + suffix) % (2**32)


def storage_estimate(case: dict) -> dict[str, int]:
    m, n, k, d = (int(case[key]) for key in ("M", "N", "K", "d"))
    blocks = num_vector_blocks(case)
    vector_csr_bytes = blocks * d * 2 + blocks * 4 + (m // d + 1) * 4
    b_bytes = k * n * 2
    c_bytes = m * n * 4
    return {
        "vector_csr_bytes": vector_csr_bytes,
        "B_dense_fp16_bytes": b_bytes,
        "C_dense_fp32_bytes": c_bytes,
        "dataset_bytes": vector_csr_bytes + b_bytes + c_bytes,
    }


def read_meta_dtype(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().lower().startswith("dtype:"):
            return line.split(":", 1)[1].strip().lower()
    raise ValueError(f"dtype is missing from {path}")


def validate_generated_files(case_dir: Path, case: dict) -> dict[str, int]:
    m, n, k, d = (int(case[key]) for key in ("M", "N", "K", "d"))
    required = {
        "A_data": case_dir / "vector_csr" / "A_data.bin",
        "A_cols": case_dir / "vector_csr" / "A_cols.bin",
        "A_indptr": case_dir / "vector_csr" / "A_indptr.bin",
        "A_meta": case_dir / "vector_csr" / "A_vector_csr_meta.txt",
        "B": case_dir / "B_dense.bin",
        "B_meta": case_dir / "B_dense_meta.txt",
        "C": case_dir / "C_dense.bin",
        "C_meta": case_dir / "C_dense_meta.txt",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise ValueError("generated dataset is incomplete: " + ", ".join(missing))

    if read_meta_dtype(required["A_meta"]) not in {"float16", "fp16"}:
        raise ValueError("A vector-CSR metadata is not FP16")
    if read_meta_dtype(required["B_meta"]) not in {"float16", "fp16"}:
        raise ValueError("B metadata is not FP16")
    if read_meta_dtype(required["C_meta"]) not in {"float32", "fp32"}:
        raise ValueError("C metadata is not FP32")

    cols_bytes = required["A_cols"].stat().st_size
    if cols_bytes % 4:
        raise ValueError("A_cols.bin size is not int32-aligned")
    num_vectors = cols_bytes // 4

    expected = {
        required["A_data"]: num_vectors * d * 2,
        required["A_indptr"]: (m // d + 1) * 4,
        required["B"]: k * n * 2,
        required["C"]: m * n * 4,
    }
    for path, expected_bytes in expected.items():
        actual = path.stat().st_size
        if actual != expected_bytes:
            raise ValueError(
                f"size mismatch for {path}: actual={actual}, "
                f"expected={expected_bytes}"
            )

    return {
        "num_vector_blocks": num_vectors,
        "A_data_bytes": required["A_data"].stat().st_size,
        "A_cols_bytes": cols_bytes,
        "A_indptr_bytes": required["A_indptr"].stat().st_size,
        "B_dense_bytes": required["B"].stat().st_size,
        "C_dense_bytes": required["C"].stat().st_size,
    }


def current_manifest(case_dir: Path, case: dict, seed: int) -> bool:
    manifest_path = case_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("data_contract") != DATA_CONTRACT:
            return False
        if int(manifest.get("generator_version", -1)) != GENERATOR_VERSION:
            return False
        if int(manifest.get("seed", -1)) != seed:
            return False
        for key in ("M", "N", "K", "d"):
            if int(manifest.get(key, -1)) != int(case[key]):
                return False
        if not math.isclose(
            float(manifest.get("sparsity", -1.0)),
            normalize_sparsity(case["sparsity"]),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            return False
        return str(manifest.get("name")) == str(case["name"])
    except (OSError, ValueError, TypeError):
        return False


def write_manifest(case_dir: Path, case: dict, seed: int) -> None:
    sizes = validate_generated_files(case_dir, case)
    manifest = {
        **case,
        "mode": "full",
        "data_contract": DATA_CONTRACT,
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "storage_estimate": storage_estimate(case),
        "actual_sizes": sizes,
        "layout": {
            "B_dense.bin": "K x N row-major fp16",
            "C_dense.bin": (
                "M x N row-major fp32 reference computed from the exact "
                "quantized fp16 A/B values"
            ),
            "vector_csr/A_data.bin": (
                "vector blocks, fp16, d contiguous values per vector"
            ),
            "vector_csr/A_cols.bin": "int32 column index per vector block",
            "vector_csr/A_indptr.bin": (
                "int32 row-block pointer, length M/d + 1"
            ),
        },
        "files": sorted(
            str(path.relative_to(case_dir)).replace("\\", "/")
            for path in case_dir.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        ),
    }
    (case_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def generate_case(
    case: dict,
    out_root: Path,
    force: bool,
    base_seed: int,
    chunk_mib: int,
) -> None:
    validate_case(case)
    sys.path.insert(0, str(SCRIPTS_DIR))
    try:
        import numpy as np
        import spmm_1d_gen_data
    finally:
        if sys.path and sys.path[0] == str(SCRIPTS_DIR):
            sys.path.pop(0)

    case_dir = out_root / str(case["name"])
    seed = case_seed(base_seed, case)

    if case_dir.exists() and current_manifest(case_dir, case, seed) and not force:
        validate_generated_files(case_dir, case)
        print(f"[skip] {case['name']}: current FP16/FP32 dataset already exists")
        return

    if case_dir.exists() and not force:
        raise RuntimeError(
            f"stale or unrecognized dataset exists: {case_dir}. "
            "Use --force to regenerate it with the FP16-input/FP32-reference contract."
        )

    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[gen] {case['name']}: M={case['M']} N={case['N']} K={case['K']} "
        f"sparsity={case['sparsity']} d={case['d']} seed={seed}"
    )
    print(
        "      dataset estimate: "
        f"{storage_estimate(case)['dataset_bytes'] / (1024 ** 3):.3f} GiB"
    )

    np.random.seed(seed)
    try:
        spmm_1d_gen_data.generate_spmm_data(
            int(case["M"]),
            int(case["N"]),
            int(case["K"]),
            normalize_sparsity(case["sparsity"]),
            int(case["d"]),
            str(case_dir),
            dtype="fp16",
            chunk_mib=chunk_mib,
        )
        write_manifest(case_dir, case, seed)
    except Exception:
        shutil.rmtree(case_dir, ignore_errors=True)
        raise

    print(f"[ok]  {case['name']}: {case_dir / 'manifest.json'}")


def select_cases(cases: list[dict], only: Optional[list[str]]) -> list[dict]:
    if not only:
        return cases
    wanted = set(only)
    selected = [case for case in cases if str(case["name"]) in wanted]
    found = {str(case["name"]) for case in selected}
    missing = sorted(wanted - found)
    if missing:
        raise ValueError("unknown case name(s): " + ", ".join(missing))
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate reusable FP16-input/FP32-reference SpMM datasets for "
            "test_time.sh and test_memory.sh."
        )
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--base-seed", type=int, default=20260714)
    parser.add_argument("--name")
    parser.add_argument("--m", type=int)
    parser.add_argument("--n", type=int)
    parser.add_argument("--k", type=int)
    parser.add_argument("--sparsity", type=float)
    parser.add_argument("--d", type=int)
    parser.add_argument("--source-hint")
    parser.add_argument(
        "--chunk-mib",
        type=int,
        default=64,
        help="maximum temporary memory used by the scalable generator",
    )
    args = parser.parse_args()

    if args.base_seed < 0:
        parser.error("--base-seed must be non-negative")
    if args.chunk_mib <= 0:
        parser.error("--chunk-mib must be positive")
    try:
        custom_case = build_custom_case(args)
        if custom_case is not None and args.only:
            parser.error("--only cannot be combined with custom-case arguments")
        cases = [custom_case] if custom_case is not None else select_cases(
            load_cases(args.cases.resolve()), args.only
        )
        args.out.mkdir(parents=True, exist_ok=True)
        for case in cases:
            generate_case(
                case, args.out.resolve(), args.force, args.base_seed, args.chunk_mib
            )
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())