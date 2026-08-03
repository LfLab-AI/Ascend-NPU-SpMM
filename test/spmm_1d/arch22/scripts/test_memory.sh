#!/usr/bin/env bash
# Usage: ./test_memory.sh <cases_json> [device_id] [case_name ...]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch_common.sh
source "${SCRIPT_DIR}/batch_common.sh"

batch_parse_args "Report explicit device allocations and optionally run each case." "$@"
batch_require_build

DATASET_ROOT="${SPMM_MEMORY_DATASET_ROOT:-${BATCH_ARCH_ROOT}/datasets}"
RESULT_ROOT="${SPMM_MEMORY_RESULT_ROOT:-${SCRIPT_DIR}/memory_results}"
SUMMARY_TSV="${RESULT_ROOT}/memory_summary.tsv"
RUN_CASES="${SPMM_MEMORY_RUN:-1}"
[ "${RUN_CASES}" = 0 ] || [ "${RUN_CASES}" = 1 ] || batch_die "SPMM_MEMORY_RUN must be 0 or 1"

RUNTIME_CORE_NUM="$(
    "${BATCH_EXECUTABLE}" --query-core-count "${BATCH_DEVICE_ID}" \
        | sed -n 's/^SPMM_RUNTIME_AI_CORE_COUNT=//p' | tail -n 1
)"
[[ "${RUNTIME_CORE_NUM}" =~ ^[1-9][0-9]*$ ]] || batch_die "failed to query AI Core count"

rm -rf "${RESULT_ROOT}"
mkdir -p "${RESULT_ROOT}"
printf 'case_name\tstatus\tinput_bytes\treference_bytes\trequested_device_bytes\trequested_device_MiB\tworkspace_bytes\tpadded_N\tmax_vectors_per_row\tvariant_name\truntime_kernel_name\tlog\n' > "${SUMMARY_TSV}"

failures=0
count=0
while IFS=$'\t' read -r case_name M N K sparsity d; do
    count=$((count + 1))
    echo
    echo "[case] ${case_name}: M=${M} N=${N} K=${K} sparsity=${sparsity}"
    batch_prepare_case_data "${DATASET_ROOT}" "${case_name}" "${M}" "${N}" "${K}" "${sparsity}" "${d}"
    eval "$(batch_select_tiling_report "${N}")"

    report="$(python3 - \
        "${BATCH_ACTIVE_DATASET_DIR}" "${M}" "${N}" "${K}" "${d}" \
        "${RUNTIME_CORE_NUM}" "${SPMM_SELECTED_AIC_N_BATCH}" \
        "${SPMM_SELECTED_B_PACK_COLS}" "${SPMM_SELECTED_MAX_VECTORS}" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
M, N, K, d, cores, aic_n_batch, bpack_cols, maxv = map(int, sys.argv[2:])

def align(v, a):
    return ((v + a - 1) // a) * a

files = [
    root / "vector_csr" / "A_data.bin",
    root / "vector_csr" / "A_cols.bin",
    root / "vector_csr" / "A_indptr.bin",
    root / "B_dense.bin",
]
input_bytes = sum(p.stat().st_size for p in files)
reference_bytes = (root / "C_dense.bin").stat().st_size
padded_n = align(N, aic_n_batch * 16)
row_blocks = M // d
group_dim = min(row_blocks, cores)
workspace = group_dim * 2 * align(maxv, 16) * bpack_cols * 2
workspace = max(512, align(workspace, 512))
requested = (
    (root / "vector_csr" / "A_data.bin").stat().st_size
    + (root / "vector_csr" / "A_cols.bin").stat().st_size
    + (root / "vector_csr" / "A_indptr.bin").stat().st_size
    + K * padded_n * 2
    + M * padded_n * 4
    + workspace
)
print("\t".join(map(str, [input_bytes, reference_bytes, requested, requested / (1024**2), workspace, padded_n])))
PY
)"
    IFS=$'\t' read -r input_bytes reference_bytes requested_bytes requested_mib workspace_bytes padded_n <<< "${report}"

    case_dir="${RESULT_ROOT}/${case_name}"
    mkdir -p "${case_dir}"
    log_file="${case_dir}/run.log"
    status=NOT_RUN
    if [ "${RUN_CASES}" = 1 ]; then
        if SPMM_MEMORY_HOLD_MS="${SPMM_MEMORY_HOLD_MS:-0}" \
            "${BATCH_EXECUTABLE}" "${M}" "${N}" "${K}" 0 \
            "${BATCH_DEVICE_ID}" "${BATCH_DATA_DIR}" >"${log_file}" 2>&1; then
            status=PASS
        else
            status=FAIL
            failures=$((failures + 1))
        fi
    else
        : > "${log_file}"
    fi

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${case_name}" "${status}" "${input_bytes}" "${reference_bytes}" \
        "${requested_bytes}" "${requested_mib}" "${workspace_bytes}" "${padded_n}" \
        "${SPMM_SELECTED_MAX_VECTORS}" "${SPMM_SELECTED_VARIANT_NAME}" \
        "${SPMM_SELECTED_RUNTIME_KERNEL_NAME}" "${log_file}" >> "${SUMMARY_TSV}"
    echo "[${status}] requested_device_MiB=${requested_mib}, workspace_bytes=${workspace_bytes}"
done < <(batch_load_cases)

echo
echo "Processed ${count} case(s); failures=${failures}"
echo "Summary: ${SUMMARY_TSV}"
[ "${failures}" -eq 0 ]
