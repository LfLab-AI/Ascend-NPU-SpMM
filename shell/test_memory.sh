#!/usr/bin/env bash
################################################################################
# Batch SpMM memory profiling: input binary footprint, explicit requested GM,
# and msprof APP-level HBM peak.
#
# Usage:
#   ./test_memory.sh <cases_json> [device_id] [rebuild] [case_name ...]
#
# Output:
#   shell/prof_memory_cases/memory_summary.csv
#
# Environment:
#   SPMM_REBUILD=1
#   SPMM_MEMORY_DATASET_ROOT=/path/to/datasets_full
#   SPMM_MEMORY_PROF_ROOT=/path/to/prof_memory_cases
#   SPMM_MEMORY_KEEP_OLD=1
#   SPMM_MEMORY_GEN_MISSING=1
#   SPMM_MEMORY_HOLD_MS=300
#   SPMM_MEMORY_FREQ=100
#   SPMM_MEMORY_MIN_SAMPLES=3
################################################################################

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch_common.sh
source "${SCRIPT_DIR}/batch_common.sh"

batch_parse_args "Profile memory use for selected SpMM cases." "$@"
command -v msprof >/dev/null 2>&1 || batch_die "msprof is not available"

DATASET_ROOT="${SPMM_MEMORY_DATASET_ROOT:-${BATCH_PROJECT_ROOT}/datasets_full}"
PROF_ROOT="${SPMM_MEMORY_PROF_ROOT:-${BATCH_SHELL_DIR}/prof_memory_cases}"
RESULTS_CSV="${PROF_ROOT}/memory_summary.csv"
RUN_LOG="${PROF_ROOT}/test_memory.log"
GENERATOR="${BATCH_TOOLS_DIR}/generate_full_datasets.py"
MEMORY_PARSER="${BATCH_TOOLS_DIR}/spmm_msprof_memory.py"
GEN_MISSING="${SPMM_MEMORY_GEN_MISSING:-0}"

MEMORY_HOLD_MS="${SPMM_MEMORY_HOLD_MS:-300}"
MEMORY_FREQ="${SPMM_MEMORY_FREQ:-100}"
MIN_SAMPLES="${SPMM_MEMORY_MIN_SAMPLES:-3}"
VEC_LENGTH="${SPMM_MEMORY_VEC_LENGTH:-16}"
B_PACK_N_BATCH="${SPMM_MEMORY_B_PACK_N_BATCH:-64}"
PIPE_DEPTH="${SPMM_MEMORY_PIPE_DEPTH:-2}"

[ -f "${GENERATOR}" ] || batch_die "dataset generator not found: ${GENERATOR}"
[ -f "${MEMORY_PARSER}" ] || batch_die "memory parser not found: ${MEMORY_PARSER}"
[[ "${MEMORY_HOLD_MS}" =~ ^[0-9]+$ ]] && [ "${MEMORY_HOLD_MS}" -le 60000 ] \
    || batch_die "SPMM_MEMORY_HOLD_MS must be in [0, 60000]"
[[ "${MEMORY_FREQ}" =~ ^[1-9][0-9]*$ ]] && [ "${MEMORY_FREQ}" -le 100 ] \
    || batch_die "SPMM_MEMORY_FREQ must be in [1, 100]"
[[ "${MIN_SAMPLES}" =~ ^[1-9][0-9]*$ ]] \
    || batch_die "SPMM_MEMORY_MIN_SAMPLES must be positive"

ensure_memory_hold_instrumentation() {
    grep -q 'SPMM_MEMORY_HOLD_MS' "${BATCH_MAIN_SRC}" \
        || batch_die "${BATCH_MAIN_SRC} lacks SPMM_MEMORY_HOLD_MS instrumentation"
    if [ "${BATCH_REBUILD}" = "0" ]; then
        grep -a -q 'SPMM_MEMORY_HOLD_MS' "${BATCH_EXECUTABLE}" \
            || batch_die "existing binary lacks memory-hold instrumentation; rerun with rebuild=1"
    fi
}

run_one_case() {
    local case_name="$1" M="$2" N="$3" K="$4" sparsity="$5" d="$6"
    local dataset_dir="${DATASET_ROOT}/${case_name}"
    local case_prof_dir="${PROF_ROOT}/${case_name}"
    local raw_prof_dir="${case_prof_dir}/msprof_raw"

    echo
    echo "[case] ${case_name}: M=${M} N=${N} K=${K} sparsity=${sparsity} d=${d}"
    batch_ensure_full_dataset \
        "${DATASET_ROOT}" "${GENERATOR}" "${GEN_MISSING}" \
        "${case_name}" "${M}" "${N}" "${K}" "${sparsity}" "${d}"

    rm -rf "${case_prof_dir}"
    mkdir -p "${raw_prof_dir}"
    batch_materialize_full_dataset \
        "${DATASET_ROOT}" "${case_name}" "${case_prof_dir}/use_dataset.log"

    local input_mib requested_mib measured_mib
    input_mib="$(python3 "${MEMORY_PARSER}" input --dataset-dir "${dataset_dir}")"
    requested_mib="$(python3 "${MEMORY_PARSER}" requested \
        --dataset-dir "${dataset_dir}" \
        --M "${M}" --N "${N}" --K "${K}" --d "${d}" \
        --vec-length "${VEC_LENGTH}" \
        --b-pack-n-batch "${B_PACK_N_BATCH}" \
        --pipe-depth "${PIPE_DEPTH}")"

    python3 "${MEMORY_PARSER}" requested \
        --dataset-dir "${dataset_dir}" \
        --M "${M}" --N "${N}" --K "${K}" --d "${d}" \
        --vec-length "${VEC_LENGTH}" \
        --b-pack-n-batch "${B_PACK_N_BATCH}" \
        --pipe-depth "${PIPE_DEPTH}" \
        --json >"${case_prof_dir}/requested_memory.json"

    echo "  input_binary_MiB=${input_mib}"
    echo "  requested_device_gm_MiB=${requested_mib}"
    echo "  APP-HBM sampling=${MEMORY_FREQ} Hz, hold=${MEMORY_HOLD_MS} ms"

    if ! (
        cd "${BATCH_BUILD_DIR}"
        SPMM_MEMORY_HOLD_MS="${MEMORY_HOLD_MS}" \
        msprof \
            --application="./spmm ${M} ${N} ${K} 0 ${BATCH_DEVICE_ID}" \
            --output="${raw_prof_dir}" \
            --sys-hardware-mem=on \
            --sys-hardware-mem-freq="${MEMORY_FREQ}"
    ) >"${case_prof_dir}/msprof.log" 2>&1; then
        echo "msprof failed for ${case_name}; log: ${case_prof_dir}/msprof.log" >&2
        tail -n 180 "${case_prof_dir}/msprof.log" >&2 || true
        exit 1
    fi

    measured_mib="$(python3 "${MEMORY_PARSER}" msprof \
        --prof-dir "${raw_prof_dir}" \
        --device-id "${BATCH_DEVICE_ID}" \
        --min-samples "${MIN_SAMPLES}")" \
        || batch_die "could not extract APP HBM peak for ${case_name}"

    python3 "${MEMORY_PARSER}" report \
        --case-name "${case_name}" \
        --sparsity "${sparsity}" \
        --dataset-dir "${dataset_dir}" \
        --prof-dir "${raw_prof_dir}" \
        --device-id "${BATCH_DEVICE_ID}" \
        --min-samples "${MIN_SAMPLES}" \
        --M "${M}" --N "${N}" --K "${K}" --d "${d}" \
        --vec-length "${VEC_LENGTH}" \
        --b-pack-n-batch "${B_PACK_N_BATCH}" \
        --pipe-depth "${PIPE_DEPTH}" \
        >"${case_prof_dir}/memory_report.json"

    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "${case_name}" "${M}" "${N}" "${K}" "${sparsity}" \
        "${input_mib}" "${requested_mib}" "${measured_mib}" \
        >>"${RESULTS_CSV}"
    echo "  msprof_app_hbm_peak_MiB=${measured_mib}"
}

if [ "${SPMM_MEMORY_KEEP_OLD:-0}" != "1" ]; then
    rm -rf "${PROF_ROOT}"
fi
mkdir -p "${PROF_ROOT}" "${BATCH_BUILD_DIR}"
: >"${RUN_LOG}"
exec > >(tee -a "${RUN_LOG}") 2>&1
printf 'case_name,M,N,K,sparsity,input_binary_MiB,requested_device_gm_MiB,msprof_app_hbm_peak_MiB\n' >"${RESULTS_CSV}"

CASE_COUNT="$(batch_case_count)"
[ "${CASE_COUNT}" -gt 0 ] || batch_die "no cases selected"

echo "========================================================"
echo "SPMM Batch Memory Profiling"
echo "  Cases JSON:       ${BATCH_CASES_JSON_ABS}"
echo "  Selected cases:   ${CASE_COUNT}"
echo "  Device:           ${BATCH_DEVICE_ID}"
echo "  Rebuild:          ${BATCH_REBUILD} (once before batch)"
echo "  Dataset root:     ${DATASET_ROOT}"
echo "  HBM sample rate:  ${MEMORY_FREQ} Hz"
echo "  Allocation hold:  ${MEMORY_HOLD_MS} ms"
echo "  Summary CSV:      ${RESULTS_CSV}"
echo "========================================================"

ensure_memory_hold_instrumentation
batch_compile_once "${PROF_ROOT}/compile.log"
ensure_memory_hold_instrumentation

while IFS=$'\t' read -r case_name M N K sparsity d; do
    run_one_case "${case_name}" "${M}" "${N}" "${K}" "${sparsity}" "${d}"
done < <(batch_load_cases)

echo
echo "Completed ${CASE_COUNT} memory case(s)."
echo "CSV: ${RESULTS_CSV}"
