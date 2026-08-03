#!/usr/bin/env bash
# Usage: ./run.sh <M> <N> <K> [sparsity] [d] [gen|verify|prof] [device_id]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCH_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${ARCH_ROOT}/../../.." && pwd)"
DATA_DIR="${ARCH_ROOT}/data"
EXECUTABLE="${REPO_ROOT}/build/test/spmm_1d/spmm_1d_test"
KERNEL_DIR="${REPO_ROOT}/build_out/lib64/spmm_1d_kernels"
LIBRARY_DIR="${REPO_ROOT}/build_out/lib64"
GENERATOR="${SCRIPT_DIR}/spmm_1d_gen_data.py"
PROF_DIR="${SCRIPT_DIR}/prof_single"

export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
export LD_LIBRARY_PATH="${LIBRARY_DIR}:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
export ACLSPARSE_SPMM_1D_KERNEL_DIR="${ACLSPARSE_SPMM_1D_KERNEL_DIR:-${KERNEL_DIR}}"

usage() {
    cat <<EOF_USAGE
Usage: $0 <M> <N> <K> [sparsity] [d] [gen|verify|prof] [device_id]

Examples:
  $0 512 512 512 99 16 gen
  $0 4096 4096 4096 99 16 verify 0
  $0 8192 8192 8192 99.5 16 prof 0
EOF_USAGE
}

[ "$#" -ge 3 ] || { usage; exit 1; }
M="$1"; N="$2"; K="$3"
SPARSITY="${4:-90}"
D="${5:-16}"
MODE="${6:-verify}"
DEVICE_ID="${7:-0}"

for name in M N K D DEVICE_ID; do
    value="${!name}"
    [[ "${value}" =~ ^[0-9]+$ ]] || { echo "${name} must be an integer" >&2; exit 1; }
done
[ "${M}" -gt 0 ] && [ "${N}" -gt 0 ] && [ "${K}" -gt 0 ] && [ "${D}" -gt 0 ] \
    || { echo "M, N, K and d must be positive" >&2; exit 1; }
[ $((M % D)) -eq 0 ] || { echo "M must be divisible by d" >&2; exit 1; }
case "${MODE}" in gen|verify|prof) ;; *) echo "mode must be gen, verify or prof" >&2; exit 1 ;; esac
python3 - "${SPARSITY}" <<'PY' || { echo "sparsity must be in [0, 100)" >&2; exit 1; }
import math, sys
v=float(sys.argv[1])
raise SystemExit(0 if math.isfinite(v) and 0 <= v < 100 else 1)
PY

META_FILE="${DATA_DIR}/.case"
EXPECTED="${M}:${N}:${K}:${SPARSITY}:${D}"
if [ "${SPMM_FORCE_REGEN:-0}" = "1" ] || [ ! -f "${META_FILE}" ] || [ "$(cat "${META_FILE}" 2>/dev/null || true)" != "${EXPECTED}" ]; then
    rm -rf "${DATA_DIR}"
    mkdir -p "${DATA_DIR}"
    python3 "${GENERATOR}" "${M}" "${N}" "${K}" "${SPARSITY}" "${D}" fp16 "${DATA_DIR}"
    printf '%s\n' "${EXPECTED}" > "${META_FILE}"
else
    echo "Reusing ${DATA_DIR}"
fi

[ "${MODE}" = gen ] && { echo "Data generated under ${DATA_DIR}"; exit 0; }
[ -x "${EXECUTABLE}" ] || { echo "Build the project first: bash build.sh --ops=spmm_1d --soc=ascend910b3" >&2; exit 1; }
[ -f "${LIBRARY_DIR}/libops_sparse.so" ] || { echo "libops_sparse.so is missing" >&2; exit 1; }

if [ "${MODE}" = verify ]; then
    exec "${EXECUTABLE}" "${M}" "${N}" "${K}" "${SPMM_VERIFY_LEVEL:-1}" "${DEVICE_ID}" "${DATA_DIR}"
fi

command -v msprof >/dev/null 2>&1 || { echo "msprof is not available" >&2; exit 1; }
rm -rf "${PROF_DIR}"
mkdir -p "${PROF_DIR}"
msprof \
    --application="${EXECUTABLE} ${M} ${N} ${K} 0 ${DEVICE_ID} ${DATA_DIR}" \
    --output="${PROF_DIR}" --task-time=on --aicpu=on --l2=on
python3 "${SCRIPT_DIR}/prof.py" "${M}" "${N}" "${K}" "${SPARSITY}" --prof-dir "${PROF_DIR}" --mix-details
