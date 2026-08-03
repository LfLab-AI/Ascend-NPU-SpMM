#!/usr/bin/env bash
# Usage: ./test_time.sh <cases_json> [device_id] [case_name ...]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=batch_common.sh
source "${SCRIPT_DIR}/batch_common.sh"

batch_parse_args "Profile execution time for selected cases." "$@"
batch_require_build
command -v msprof >/dev/null 2>&1 || batch_die "msprof is not available"

DATASET_ROOT="${SPMM_TIME_DATASET_ROOT:-${BATCH_ARCH_ROOT}/datasets}"
RESULT_ROOT="${SPMM_TIME_RESULT_ROOT:-${SCRIPT_DIR}/time_results}"
SUMMARY_TSV="${RESULT_ROOT}/time_summary.tsv"
PROF_PARSER="${SCRIPT_DIR}/prof.py"
[ -f "${PROF_PARSER}" ] || batch_die "prof.py is missing"

RUNTIME_CORE_NUM="$(
    "${BATCH_EXECUTABLE}" --query-core-count "${BATCH_DEVICE_ID}" \
        | sed -n 's/^SPMM_RUNTIME_AI_CORE_COUNT=//p' | tail -n 1
)"
[[ "${RUNTIME_CORE_NUM}" =~ ^[1-9][0-9]*$ ]] || batch_die "failed to query AI Core count"

if [ "${SPMM_TIME_KEEP_OLD:-0}" != 1 ]; then
    rm -rf "${RESULT_ROOT}"
fi
mkdir -p "${RESULT_ROOT}"
printf 'case_name\tM\tN\tK\tsparsity\tavg_ms\teffective_tflops\tdense_equiv_tflops\tmax_vectors_per_row\tAIC_N_BATCH\tSPARSE_K_TILE\tB_PACK_COLS\tvariant_name\truntime_kernel_name\ttiling_mode\truntime_ai_core_count\tblock_dim\tmix_aic_ms\tmix_aiv_max_ms\tmix_aiv_tasks_per_launch\taiv_over_aic\n' > "${SUMMARY_TSV}"

count=0
while IFS=$'\t' read -r case_name M N K sparsity d; do
    count=$((count + 1))
    echo
    echo "[case] ${case_name}: M=${M} N=${N} K=${K} sparsity=${sparsity}"
    batch_prepare_case_data "${DATASET_ROOT}" "${case_name}" "${M}" "${N}" "${K}" "${sparsity}" "${d}"
    eval "$(batch_select_tiling_report "${N}")"

    case_dir="${RESULT_ROOT}/${case_name}"
    rm -rf "${case_dir}"
    mkdir -p "${case_dir}"
    if ! msprof \
        --application="${BATCH_EXECUTABLE} ${M} ${N} ${K} 0 ${BATCH_DEVICE_ID} ${BATCH_DATA_DIR}" \
        --output="${case_dir}" --task-time=on --aicpu=on --l2=on \
        >"${case_dir}/msprof.log" 2>&1; then
        tail -n 120 "${case_dir}/msprof.log" >&2 || true
        batch_die "msprof failed for ${case_name}"
    fi

    prof_args=(
        "${M}" "${N}" "${K}" "${sparsity}"
        --prof-dir "${case_dir}"
        --a-data "${BATCH_DATA_DIR}/vector_csr/A_data.bin"
        --a-meta "${BATCH_DATA_DIR}/vector_csr/A_vector_csr_meta.txt"
        --mix-details
    )
    [ -z "${SPMM_TIME_WARMUP:-}" ] || prof_args+=(--warmup "${SPMM_TIME_WARMUP}")
    [ -z "${SPMM_TIME_RUNS:-}" ] || prof_args+=(--runs "${SPMM_TIME_RUNS}")
    prof_line="$(python3 "${PROF_PARSER}" "${prof_args[@]}" | tail -n 1)" \
        || batch_die "prof.py failed for ${case_name}"

    read -r out_M out_N out_K out_sparsity avg_ms effective_tflops dense_equiv_tflops \
        mix_aic_ms mix_aiv_max_ms mix_aiv_tasks_per_launch <<< "${prof_line}"
    aiv_over_aic="$(python3 - "${mix_aiv_max_ms}" "${mix_aic_ms}" <<'PY'
import math, sys
try:
    aiv, aic = map(float, sys.argv[1:])
    print("nan" if not math.isfinite(aiv) or not math.isfinite(aic) or aic <= 0 else f"{aiv/aic:.6f}")
except ValueError:
    print("nan")
PY
)"
    block_dim=$(( (M + 15) / 16 ))
    [ "${block_dim}" -le "${RUNTIME_CORE_NUM}" ] || block_dim="${RUNTIME_CORE_NUM}"

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tcurrent\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${case_name}" "${out_M}" "${out_N}" "${out_K}" "${out_sparsity}" \
        "${avg_ms}" "${effective_tflops}" "${dense_equiv_tflops}" \
        "${SPMM_SELECTED_MAX_VECTORS}" "${SPMM_SELECTED_AIC_N_BATCH}" \
        "${SPMM_SELECTED_SPARSE_K_TILE}" "${SPMM_SELECTED_B_PACK_COLS}" \
        "${SPMM_SELECTED_VARIANT_NAME}" "${SPMM_SELECTED_RUNTIME_KERNEL_NAME}" \
        "${RUNTIME_CORE_NUM}" "${block_dim}" "${mix_aic_ms}" "${mix_aiv_max_ms}" \
        "${mix_aiv_tasks_per_launch}" "${aiv_over_aic}" >> "${SUMMARY_TSV}"
    echo "  ${SPMM_SELECTED_VARIANT_NAME}: avg_ms=${avg_ms}"
done < <(batch_load_cases)

echo
echo "Profiled ${count} case(s)"
echo "Summary: ${SUMMARY_TSV}"
