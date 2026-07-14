#!/usr/bin/env bash
################################################################################
# Batch SpMM time profiling. This is the published replacement for old test.sh.
#
# Usage:
#   ./test_time.sh <cases_json> [device_id] [rebuild] [case_name ...]
#
# Output:
#   shell/prof_time_cases/time_summary.tsv
#
# Environment:
#   SPMM_REBUILD=1
#   SPMM_TIME_DATASET_ROOT=/path/to/datasets_full
#   SPMM_TIME_PROF_ROOT=/path/to/prof_time_cases
#   SPMM_TIME_KEEP_OLD=1
#   SPMM_TIME_GEN_MISSING=1
#   SPMM_TIME_WARMUP=<prof.py warmup override>
#   SPMM_TIME_RUNS=<prof.py runs override>
################################################################################

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch_common.sh
source "${SCRIPT_DIR}/batch_common.sh"

batch_parse_args "Profile kernel execution time for selected SpMM cases." "$@"
command -v msprof >/dev/null 2>&1 || batch_die "msprof is not available"

DATASET_ROOT="${SPMM_TIME_DATASET_ROOT:-${BATCH_PROJECT_ROOT}/datasets_full}"
PROF_ROOT="${SPMM_TIME_PROF_ROOT:-${BATCH_SHELL_DIR}/prof_time_cases}"
RESULTS_TSV="${PROF_ROOT}/time_summary.tsv"
GENERATOR="${BATCH_TOOLS_DIR}/generate_full_datasets.py"
PROF_PARSER="${BATCH_SHELL_DIR}/prof.py"
GEN_MISSING="${SPMM_TIME_GEN_MISSING:-0}"

[ -f "${GENERATOR}" ] || batch_die "dataset generator not found: ${GENERATOR}"
[ -f "${PROF_PARSER}" ] || batch_die "time parser not found: ${PROF_PARSER}"

select_case_tiling_for_report() {
    local indptr_file="${BATCH_DATA_DIR}/vector_csr/A_indptr.bin"
    local selector_output
    [ -f "${indptr_file}" ] || batch_die "missing ${indptr_file}"
    selector_output="$(python3 - "${indptr_file}" <<'PY'
from array import array
from pathlib import Path
import sys
path = Path(sys.argv[1])
raw = path.read_bytes()
if len(raw) < 8 or len(raw) % 4:
    raise SystemExit(f"invalid int32 indptr file: {path}")
offsets = array("i")
offsets.frombytes(raw)
if sys.byteorder != "little":
    offsets.byteswap()
if offsets[0] != 0:
    raise SystemExit("indptr must start at zero")
max_vectors = 0
for previous, current in zip(offsets, offsets[1:]):
    if current < previous:
        raise SystemExit("indptr must be monotonic")
    max_vectors = max(max_vectors, current - previous)
if max_vectors <= 256:
    aic_n_batch, sparse_k_tile = 8, 256
elif max_vectors <= 512:
    aic_n_batch, sparse_k_tile = 4, 512
elif max_vectors <= 1024:
    aic_n_batch, sparse_k_tile = 2, 1024
else:
    aic_n_batch, sparse_k_tile = 1, 2048
print(f"SPMM_AUTO_MAX_VECTORS={max_vectors}")
print(f"SPMM_AUTO_AIC_N_BATCH={aic_n_batch}")
print(f"SPMM_AUTO_SPARSE_K_TILE={sparse_k_tile}")
PY
)"
    eval "${selector_output}"
}

run_one_case() {
    local case_name="$1" M="$2" N="$3" K="$4" sparsity="$5" d="$6"
    local case_prof_dir="${PROF_ROOT}/${case_name}"

    echo
    echo "[case] ${case_name}: M=${M} N=${N} K=${K} sparsity=${sparsity} d=${d}"
    batch_ensure_full_dataset \
        "${DATASET_ROOT}" "${GENERATOR}" "${GEN_MISSING}" \
        "${case_name}" "${M}" "${N}" "${K}" "${sparsity}" "${d}"

    rm -rf "${case_prof_dir}"
    mkdir -p "${case_prof_dir}"
    batch_materialize_full_dataset \
        "${DATASET_ROOT}" "${case_name}" "${case_prof_dir}/use_dataset.log"
    select_case_tiling_for_report

    echo "  max_vectors_per_row=${SPMM_AUTO_MAX_VECTORS}"
    echo "  dispatch=AIC_N_BATCH=${SPMM_AUTO_AIC_N_BATCH}, SPARSE_K_TILE=${SPMM_AUTO_SPARSE_K_TILE}"
    echo "  Profiling with msprof..."
    if ! (
        cd "${BATCH_BUILD_DIR}"
        msprof \
            --application="./spmm ${M} ${N} ${K} 0 ${BATCH_DEVICE_ID}" \
            --output="${case_prof_dir}" \
            --task-time=on \
            --aicpu=on \
            --l2=on
    ) >"${case_prof_dir}/msprof.log" 2>&1; then
        echo "msprof failed for ${case_name}; log: ${case_prof_dir}/msprof.log" >&2
        tail -n 120 "${case_prof_dir}/msprof.log" >&2 || true
        exit 1
    fi

    local prof_args=(
        "${M}" "${N}" "${K}" "${sparsity}"
        --prof-dir "${case_prof_dir}"
        --a-data "${BATCH_DATA_DIR}/vector_csr/A_data.bin"
        --a-meta "${BATCH_DATA_DIR}/vector_csr/A_vector_csr_meta.txt"
    )
    [ -z "${SPMM_TIME_WARMUP:-}" ] || prof_args+=(--warmup "${SPMM_TIME_WARMUP}")
    [ -z "${SPMM_TIME_RUNS:-}" ] || prof_args+=(--runs "${SPMM_TIME_RUNS}")

    local prof_line
    prof_line="$(python3 "${PROF_PARSER}" "${prof_args[@]}" | tail -n 1)" \
        || batch_die "prof.py failed for ${case_name}"

    local out_M out_N out_K out_sparsity avg_ms effective_tflops dense_equiv_tflops
    read -r out_M out_N out_K out_sparsity avg_ms effective_tflops dense_equiv_tflops <<<"${prof_line}"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${case_name}" "${out_M}" "${out_N}" "${out_K}" "${out_sparsity}" \
        "${avg_ms}" "${effective_tflops}" "${dense_equiv_tflops}" \
        "${SPMM_AUTO_MAX_VECTORS}" "${SPMM_AUTO_AIC_N_BATCH}" "${SPMM_AUTO_SPARSE_K_TILE}" \
        >>"${RESULTS_TSV}"
    echo "  avg_ms=${avg_ms}, effective_tflops=${effective_tflops}, dense_equiv_tflops=${dense_equiv_tflops}"
}

if [ "${SPMM_TIME_KEEP_OLD:-0}" != "1" ]; then
    rm -rf "${PROF_ROOT}"
fi
mkdir -p "${PROF_ROOT}" "${BATCH_BUILD_DIR}"
printf 'case_name\tM\tN\tK\tsparsity\tavg_ms\teffective_tflops\tdense_equiv_tflops\tmax_vectors_per_row\tAIC_N_BATCH\tSPARSE_K_TILE\n' >"${RESULTS_TSV}"

CASE_COUNT="$(batch_case_count)"
[ "${CASE_COUNT}" -gt 0 ] || batch_die "no cases selected"

echo "========================================================"
echo "SPMM Batch Time Profiling"
echo "  Cases JSON:      ${BATCH_CASES_JSON_ABS}"
echo "  Selected cases:  ${CASE_COUNT}"
echo "  Device:          ${BATCH_DEVICE_ID}"
echo "  Rebuild:         ${BATCH_REBUILD} (once before batch)"
echo "  Dataset root:    ${DATASET_ROOT}"
echo "  Output:          ${RESULTS_TSV}"
echo "========================================================"

batch_compile_once "${PROF_ROOT}/compile.log"
while IFS=$'\t' read -r case_name M N K sparsity d; do
    run_one_case "${case_name}" "${M}" "${N}" "${K}" "${sparsity}" "${d}"
done < <(batch_load_cases)

echo
echo "Completed ${CASE_COUNT} time case(s)."
echo "TSV: ${RESULTS_TSV}"
