#!/usr/bin/env bash
# Copyright (c) 2026 AscSpMM Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Shared helpers for test_time.sh, test_memory.sh, and test_error.sh.
# Scripts never compile the operator. Build once from the repository root with:
#   bash build.sh --ops=spmm_1d --soc=ascend910b3

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "batch_common.sh must be sourced by a batch test script." >&2
    exit 2
fi

BATCH_SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BATCH_ARCH_ROOT="$(cd "${BATCH_SCRIPTS_DIR}/.." && pwd)"
BATCH_OPERATOR_ROOT="$(cd "${BATCH_ARCH_ROOT}/.." && pwd)"
BATCH_REPO_ROOT="$(cd "${BATCH_ARCH_ROOT}/../../.." && pwd)"
BATCH_TOOLS_DIR="${BATCH_ARCH_ROOT}/tools"
BATCH_SPARSE_DIR="${BATCH_REPO_ROOT}/sparse/spmm_1d/arch22"
BATCH_INCLUDE_DIR="${BATCH_REPO_ROOT}/include"
BATCH_DATA_DIR="${BATCH_ARCH_ROOT}/data"
BATCH_EXECUTABLE="${BATCH_REPO_ROOT}/build/test/spmm_1d/spmm_1d_test"
BATCH_KERNEL_DIR="${BATCH_REPO_ROOT}/build_out/lib64/spmm_1d_kernels"
BATCH_LIBRARY_DIR="${BATCH_REPO_ROOT}/build_out/lib64"
BATCH_MAIN_SRC="${BATCH_ARCH_ROOT}/spmm_1d_test.cpp"
BATCH_KERNEL_SRC="${BATCH_SPARSE_DIR}/spmm_1d_kernel.cce"

export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
export LD_LIBRARY_PATH="${BATCH_LIBRARY_DIR}:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
export ACLSPARSE_SPMM_1D_KERNEL_DIR="${ACLSPARSE_SPMM_1D_KERNEL_DIR:-${BATCH_KERNEL_DIR}}"

batch_die() {
    echo "Error: $*" >&2
    exit 1
}

batch_abs_path() {
    python3 - "$1" <<'PY'
from pathlib import Path
import sys
print(Path(sys.argv[1]).resolve())
PY
}

batch_usage() {
    local script_name="$1"
    local purpose="$2"
    cat <<EOF_USAGE
Usage: ${script_name} <cases_json> [device_id] [case_name ...]

${purpose}

Arguments:
  cases_json    JSON file containing a top-level cases array (or a raw array).
  device_id     Ascend device ID. Default: 0.
  case_name     Optional exact case-name filters. Omit to run every JSON case.

Prerequisite:
  bash build.sh --ops=spmm_1d --soc=ascend910b3
EOF_USAGE
}

batch_parse_args() {
    local purpose="$1"
    shift

    if [ "$#" -lt 1 ]; then
        batch_usage "$0" "${purpose}"
        exit 1
    fi

    BATCH_CASES_JSON="$1"
    shift || true

    BATCH_DEVICE_ID="0"
    if [ "$#" -gt 0 ] && [[ "$1" =~ ^[0-9]+$ ]]; then
        BATCH_DEVICE_ID="$1"
        shift || true
    fi
    BATCH_CASE_FILTERS=("$@")

    [[ "${BATCH_DEVICE_ID}" =~ ^[0-9]+$ ]] \
        || batch_die "device_id must be a non-negative integer, got ${BATCH_DEVICE_ID}"
    [ -f "${BATCH_CASES_JSON}" ] \
        || batch_die "cases JSON not found: ${BATCH_CASES_JSON}"

    command -v python3 >/dev/null 2>&1 || batch_die "python3 is not available"
    BATCH_CASES_JSON_ABS="$(batch_abs_path "${BATCH_CASES_JSON}")"
}

batch_load_cases() {
    python3 - "${BATCH_CASES_JSON_ABS}" "${BATCH_CASE_FILTERS[@]}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
filters = set(sys.argv[2:])
with path.open("r", encoding="utf-8") as handle:
    payload = json.load(handle)
cases = payload["cases"] if isinstance(payload, dict) else payload
if not isinstance(cases, list):
    raise SystemExit("cases JSON must contain a list")

known = {str(case["name"]) for case in cases}
missing = sorted(filters - known)
if missing:
    raise SystemExit("unknown case name(s): " + ", ".join(missing))

for case in cases:
    name = str(case["name"])
    if filters and name not in filters:
        continue
    print("\t".join([
        name,
        str(case["M"]),
        str(case["N"]),
        str(case["K"]),
        str(case["sparsity"]),
        str(case.get("d", 16)),
    ]))
PY
}

batch_case_count() {
    batch_load_cases | wc -l | tr -d ' '
}

batch_require_build() {
    [ -x "${BATCH_EXECUTABLE}" ] || batch_die \
        "test executable missing: ${BATCH_EXECUTABLE}. Run 'bash build.sh --ops=spmm_1d --soc=ascend910b3' from ${BATCH_REPO_ROOT} first"
    [ -d "${BATCH_KERNEL_DIR}" ] || batch_die \
        "installed kernel directory missing: ${BATCH_KERNEL_DIR}. Rebuild the operator with the root build.sh"
    compgen -G "${BATCH_KERNEL_DIR}/spmm_1d_kernel_*.o" >/dev/null || batch_die \
        "no spmm_1d kernel binary found under ${BATCH_KERNEL_DIR}"
    [ -f "${BATCH_LIBRARY_DIR}/libops_sparse.so" ] || batch_die \
        "shared library missing: ${BATCH_LIBRARY_DIR}/libops_sparse.so"
}
batch_validate_full_dataset() {
    local dataset_dir="$1"
    local case_name="$2"
    local M="$3"
    local N="$4"
    local K="$5"
    local sparsity="$6"
    local d="$7"

    python3 - \
        "${dataset_dir}" "${case_name}" "${M}" "${N}" "${K}" "${sparsity}" "${d}" <<'PY'
import json
import struct
import sys
from pathlib import Path

root = Path(sys.argv[1])
name = sys.argv[2]
M, N, K, sparsity, d = map(int, sys.argv[3:])
manifest_path = root / "manifest.json"
if not manifest_path.is_file():
    raise SystemExit(f"missing manifest: {manifest_path}")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
if manifest.get("data_contract") != "fp16_inputs_fp32_reference":
    raise SystemExit(
        f"stale/incompatible dataset contract in {manifest_path}: "
        f"{manifest.get('data_contract')!r}"
    )
for key, expected in {
    "name": name,
    "M": M,
    "N": N,
    "K": K,
    "sparsity": sparsity,
    "d": d,
}.items():
    actual = manifest.get(key)
    if key == "name":
        ok = str(actual) == str(expected)
    else:
        try:
            ok = int(actual) == int(expected)
        except (TypeError, ValueError):
            ok = False
    if not ok:
        raise SystemExit(
            f"manifest mismatch for {key}: expected {expected}, got {actual}"
        )

paths = {
    "A_data": root / "vector_csr" / "A_data.bin",
    "A_cols": root / "vector_csr" / "A_cols.bin",
    "A_indptr": root / "vector_csr" / "A_indptr.bin",
    "A_meta": root / "vector_csr" / "A_vector_csr_meta.txt",
    "B": root / "B_dense.bin",
    "B_meta": root / "B_dense_meta.txt",
    "C": root / "C_dense.bin",
    "C_meta": root / "C_dense_meta.txt",
}
missing = [str(path) for path in paths.values() if not path.is_file()]
if missing:
    raise SystemExit("missing dataset files: " + ", ".join(missing))

cols_bytes = paths["A_cols"].stat().st_size
if cols_bytes % 4:
    raise SystemExit("A_cols.bin is not int32-aligned")
num_vectors = cols_bytes // 4
expected_sizes = {
    paths["A_data"]: num_vectors * d * 2,
    paths["A_indptr"]: (M // d + 1) * 4,
    paths["B"]: K * N * 2,
    paths["C"]: M * N * 4,
}
for path, expected in expected_sizes.items():
    actual = path.stat().st_size
    if actual != expected:
        hint = " (looks like old float32 input)" if actual == expected * 2 and path.name != "C_dense.bin" else ""
        raise SystemExit(
            f"size mismatch: {path}: actual={actual}, expected={expected}{hint}"
        )

raw = paths["A_indptr"].read_bytes()
values = list(struct.unpack("<" + "i" * (len(raw) // 4), raw))
if not values or values[0] != 0 or values[-1] != num_vectors:
    raise SystemExit("A_indptr endpoints do not match A_cols")
if any(b < a for a, b in zip(values, values[1:])):
    raise SystemExit("A_indptr is not monotonically non-decreasing")
PY
}

batch_ensure_full_dataset() {
    local dataset_root="$1"
    local generator="$2"
    local generate_missing="$3"
    local case_name="$4"
    local M="$5"
    local N="$6"
    local K="$7"
    local sparsity="$8"
    local d="$9"
    local dataset_dir="${dataset_root}/${case_name}"

    if [ -d "${dataset_dir}" ]; then
        if batch_validate_full_dataset \
            "${dataset_dir}" "${case_name}" "${M}" "${N}" "${K}" "${sparsity}" "${d}"; then
            return 0
        fi
        if [ "${generate_missing}" != "1" ]; then
            batch_die "dataset exists but is stale/incompatible: ${dataset_dir}. Regenerate with generate_full_datasets.py --force"
        fi
        echo "  Regenerating stale dataset: ${case_name}"
        python3 "${generator}" \
            --cases "${BATCH_CASES_JSON_ABS}" \
            --out "${dataset_root}" \
            --only "${case_name}" \
            --force
    else
        if [ "${generate_missing}" != "1" ]; then
            batch_die "dataset missing: ${dataset_dir}. Generate it first or enable the mode-specific GEN_MISSING setting"
        fi
        echo "  Generating missing dataset: ${case_name}"
        python3 "${generator}" \
            --cases "${BATCH_CASES_JSON_ABS}" \
            --out "${dataset_root}" \
            --only "${case_name}"
    fi

    batch_validate_full_dataset \
        "${dataset_dir}" "${case_name}" "${M}" "${N}" "${K}" "${sparsity}" "${d}"
}

batch_materialize_full_dataset() {
    local dataset_root="$1"
    local case_name="$2"
    local log_file="$3"
    local use_script="${BATCH_TOOLS_DIR}/use_full_dataset.py"
    [ -f "${use_script}" ] || batch_die "dataset switch script not found: ${use_script}"
    python3 "${use_script}" "${case_name}" \
        --datasets "${dataset_root}" \
        --target "${BATCH_DATA_DIR}" \
        >"${log_file}" 2>&1
}
