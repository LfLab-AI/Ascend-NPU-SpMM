#!/usr/bin/env bash
# Usage: ./test_error.sh <cases_json> [device_id] [case_name ...]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch_common.sh
source "${SCRIPT_DIR}/batch_common.sh"

batch_parse_args "Run batch numerical-error tests." "$@"
batch_require_build

DATASET_ROOT="${SPMM_ERROR_DATASET_ROOT:-${BATCH_ARCH_ROOT}/datasets}"
RESULT_ROOT="${SPMM_ERROR_RESULT_ROOT:-${SCRIPT_DIR}/error_results}"
SUMMARY_TSV="${RESULT_ROOT}/error_summary.tsv"
VERIFY_LEVEL="${SPMM_ERROR_VERIFY_LEVEL:-2}"
[[ "${VERIFY_LEVEL}" =~ ^[1-9][0-9]*$ ]] || batch_die "SPMM_ERROR_VERIFY_LEVEL must be positive"

rm -rf "${RESULT_ROOT}"
mkdir -p "${RESULT_ROOT}"
printf 'case_name\tstatus\tmax_upper_relative_error\tmax_lower_relative_error\tmean_relative_error\tnon_finite_count\tmismatch_count\tlog\n' > "${SUMMARY_TSV}"

failures=0
count=0
while IFS=$'\t' read -r case_name M N K sparsity d; do
    count=$((count + 1))
    echo
    echo "[case] ${case_name}: M=${M} N=${N} K=${K} sparsity=${sparsity}"
    batch_prepare_case_data "${DATASET_ROOT}" "${case_name}" "${M}" "${N}" "${K}" "${sparsity}" "${d}"
    case_dir="${RESULT_ROOT}/${case_name}"
    mkdir -p "${case_dir}"
    log_file="${case_dir}/error.log"
    if "${BATCH_EXECUTABLE}" "${M}" "${N}" "${K}" "${VERIFY_LEVEL}" \
        "${BATCH_DEVICE_ID}" "${BATCH_DATA_DIR}" >"${log_file}" 2>&1; then
        run_status=0
    else
        run_status=$?
    fi

    metrics="$(python3 - "${log_file}" <<'PY'
import sys
from pathlib import Path
line = ""
for item in Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace").splitlines():
    if item.startswith("SPMM_VERIFY_METRICS,"):
        line = item
if not line:
    print("nan\tnan\tnan\t-1\t-1")
    raise SystemExit
parts = line.split(",")
# marker,M,N,K,max_upper,max_lower,mean,upper,lower,equal,floor,non_finite,mismatch
print("\t".join([parts[4], parts[5], parts[6], parts[11], parts[12]]))
PY
)"
    IFS=$'\t' read -r max_upper max_lower mean_rel non_finite mismatches <<< "${metrics}"
    status=PASS
    if [ "${run_status}" -ne 0 ] || [ "${mismatches}" != "0" ] || [ "${non_finite}" != "0" ]; then
        status=FAIL
        failures=$((failures + 1))
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${case_name}" "${status}" "${max_upper}" "${max_lower}" "${mean_rel}" \
        "${non_finite}" "${mismatches}" "${log_file}" >> "${SUMMARY_TSV}"
    echo "[${status}] ${case_name}: mean_rel=${mean_rel}, mismatches=${mismatches}"
done < <(batch_load_cases)

echo
echo "Tested ${count} case(s); failures=${failures}"
echo "Summary: ${SUMMARY_TSV}"
[ "${failures}" -eq 0 ]
