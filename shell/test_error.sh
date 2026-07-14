#!/usr/bin/env bash
################################################################################
# Batch SpMM error testing over dataset1/dataset2/dataset3.
#
# Usage:
#   ./test_error.sh <cases_json> [device_id] [rebuild] [case_name ...]
#
# Output:
#   shell/error_test_results/spmm_error_metrics.csv
#
# Environment:
#   SPMM_REBUILD=1
#   SPMM_ERROR_DATASET_ROOT=/path/to/datasets_error
#   SPMM_ERROR_OUTPUT_ROOT=/path/to/error_test_results
#   SPMM_ERROR_DATASET_IDS="1 2 3"
#   SPMM_ERROR_DENOM_FLOOR=0.1
#   SPMM_ERROR_RESTART=1
################################################################################

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch_common.sh
source "${SCRIPT_DIR}/batch_common.sh"

batch_parse_args "Run direction-aware relative-error verification for selected SpMM cases." "$@"

RUNNER="${BATCH_TOOLS_DIR}/run_error_tests.py"
DATASET_ROOT="${SPMM_ERROR_DATASET_ROOT:-${BATCH_PROJECT_ROOT}/datasets_error}"
OUTPUT_ROOT="${SPMM_ERROR_OUTPUT_ROOT:-${BATCH_SHELL_DIR}/error_test_results}"
DENOM_FLOOR="${SPMM_ERROR_DENOM_FLOOR:-0.1}"
DATASET_IDS_TEXT="${SPMM_ERROR_DATASET_IDS:-1 2 3}"

[ -f "${RUNNER}" ] || batch_die "error runner not found: ${RUNNER}"
python3 - "${DENOM_FLOOR}" <<'PY' || batch_die "SPMM_ERROR_DENOM_FLOOR must be positive"
import math
import sys
value = float(sys.argv[1])
raise SystemExit(0 if math.isfinite(value) and value > 0 else 1)
PY

read -r -a DATASET_IDS <<<"${DATASET_IDS_TEXT}"
[ "${#DATASET_IDS[@]}" -gt 0 ] || batch_die "SPMM_ERROR_DATASET_IDS is empty"
for dataset_id in "${DATASET_IDS[@]}"; do
    [[ "${dataset_id}" =~ ^[1-9][0-9]*$ ]] \
        || batch_die "invalid dataset ID: ${dataset_id}"
done

mkdir -p "${OUTPUT_ROOT}" "${BATCH_BUILD_DIR}"
CASE_COUNT="$(batch_case_count)"
[ "${CASE_COUNT}" -gt 0 ] || batch_die "no cases selected"

echo "========================================================"
echo "SPMM Batch Error Test"
echo "  Cases JSON:        ${BATCH_CASES_JSON_ABS}"
echo "  Selected cases:    ${CASE_COUNT}"
echo "  Device:            ${BATCH_DEVICE_ID}"
echo "  Rebuild:           ${BATCH_REBUILD} (once before batch)"
echo "  Dataset root:      ${DATASET_ROOT}"
echo "  Dataset IDs:       ${DATASET_IDS[*]}"
echo "  Denominator floor: ${DENOM_FLOOR}"
echo "  Output root:       ${OUTPUT_ROOT}"
echo "========================================================"

batch_compile_once "${OUTPUT_ROOT}/compile.log"

runner_args=(
    --cases "${BATCH_CASES_JSON_ABS}"
    --datasets "${DATASET_ROOT}"
    --output "${OUTPUT_ROOT}"
    --executable "${BATCH_EXECUTABLE}"
    --device "${BATCH_DEVICE_ID}"
    --denominator-floor "${DENOM_FLOOR}"
    --dataset-ids "${DATASET_IDS[@]}"
)
if [ "${#BATCH_CASE_FILTERS[@]}" -gt 0 ]; then
    runner_args+=(--only "${BATCH_CASE_FILTERS[@]}")
fi
if [ "${SPMM_ERROR_RESTART:-0}" = "1" ]; then
    runner_args+=(--restart)
elif [ "${SPMM_ERROR_RESTART:-0}" != "0" ]; then
    batch_die "SPMM_ERROR_RESTART must be 0 or 1"
fi

exec python3 "${RUNNER}" "${runner_args[@]}"
