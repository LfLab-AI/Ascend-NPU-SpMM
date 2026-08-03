#!/usr/bin/env bash
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "batch_common.sh must be sourced by another script." >&2
    exit 2
fi

BATCH_SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BATCH_ARCH_ROOT="$(cd "${BATCH_SCRIPTS_DIR}/.." && pwd)"
BATCH_REPO_ROOT="$(cd "${BATCH_ARCH_ROOT}/../../.." && pwd)"
BATCH_DATA_DIR="${BATCH_ARCH_ROOT}/data"
BATCH_EXECUTABLE="${BATCH_REPO_ROOT}/build/test/spmm_1d/spmm_1d_test"
BATCH_KERNEL_DIR="${BATCH_REPO_ROOT}/build_out/lib64/spmm_1d_kernels"
BATCH_LIBRARY_DIR="${BATCH_REPO_ROOT}/build_out/lib64"
BATCH_GENERATOR="${BATCH_SCRIPTS_DIR}/spmm_1d_gen_data.py"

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
  cases_json    JSON file containing a top-level "cases" array.
  device_id     Ascend device ID. Default: 0.
  case_name     Optional exact case-name filters.

Prerequisite:
  bash build.sh --ops=spmm_1d --soc=ascend910b3
EOF_USAGE
}

batch_parse_args() {
    local purpose="$1"
    shift
    [ "$#" -ge 1 ] || { batch_usage "$0" "${purpose}"; exit 1; }

    BATCH_CASES_JSON="$1"
    shift || true
    BATCH_DEVICE_ID=0
    if [ "$#" -gt 0 ] && [[ "$1" =~ ^[0-9]+$ ]]; then
        BATCH_DEVICE_ID="$1"
        shift || true
    fi
    BATCH_CASE_FILTERS=("$@")

    [ -f "${BATCH_CASES_JSON}" ] || batch_die "cases JSON not found: ${BATCH_CASES_JSON}"
    [[ "${BATCH_DEVICE_ID}" =~ ^[0-9]+$ ]] || batch_die "invalid device ID: ${BATCH_DEVICE_ID}"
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
payload = json.loads(path.read_text(encoding="utf-8"))
cases = payload.get("cases") if isinstance(payload, dict) else payload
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
        "test executable missing: ${BATCH_EXECUTABLE}"
    [ -f "${BATCH_LIBRARY_DIR}/libops_sparse.so" ] || batch_die \
        "shared library missing: ${BATCH_LIBRARY_DIR}/libops_sparse.so"
    compgen -G "${BATCH_KERNEL_DIR}/spmm_1d_kernel_*.o" >/dev/null || batch_die \
        "kernel binaries missing under ${BATCH_KERNEL_DIR}"
}

batch_validate_dataset() {
    local dataset_dir="$1" M="$2" N="$3" K="$4" d="$5"
    python3 - "${dataset_dir}" "${M}" "${N}" "${K}" "${d}" <<'PY'
import struct
import sys
from pathlib import Path

root = Path(sys.argv[1])
M, N, K, d = map(int, sys.argv[2:])
paths = {
    "values": root / "vector_csr" / "A_data.bin",
    "cols": root / "vector_csr" / "A_cols.bin",
    "indptr": root / "vector_csr" / "A_indptr.bin",
    "b": root / "B_dense.bin",
    "c": root / "C_dense.bin",
}
missing = [str(p) for p in paths.values() if not p.is_file()]
if missing:
    raise SystemExit("missing dataset files: " + ", ".join(missing))
if M <= 0 or N <= 0 or K <= 0 or d <= 0 or M % d:
    raise SystemExit("invalid shape")
cols_bytes = paths["cols"].stat().st_size
if cols_bytes % 4:
    raise SystemExit("A_cols.bin is not int32 aligned")
num_vectors = cols_bytes // 4
expected = {
    paths["values"]: num_vectors * d * 2,
    paths["indptr"]: (M // d + 1) * 4,
    paths["b"]: K * N * 2,
    paths["c"]: M * N * 4,
}
for path, size in expected.items():
    if path.stat().st_size != size:
        raise SystemExit(f"size mismatch: {path}: {path.stat().st_size} != {size}")
raw = paths["indptr"].read_bytes()
offsets = struct.unpack("<" + "i" * (len(raw) // 4), raw)
if offsets[0] != 0 or offsets[-1] != num_vectors:
    raise SystemExit("invalid A_indptr endpoints")
if any(b < a for a, b in zip(offsets, offsets[1:])):
    raise SystemExit("A_indptr is not monotonic")
PY
}

batch_generate_dataset() {
    local dataset_dir="$1" M="$2" N="$3" K="$4" sparsity="$5" d="$6"
    local tmp_dir="${dataset_dir}.tmp.$$"
    rm -rf "${tmp_dir}"
    mkdir -p "$(dirname "${dataset_dir}")"
    python3 "${BATCH_GENERATOR}" \
        "${M}" "${N}" "${K}" "${sparsity}" "${d}" fp16 "${tmp_dir}"
    rm -rf "${dataset_dir}"
    mv "${tmp_dir}" "${dataset_dir}"
}

batch_materialize_dataset() {
    local dataset_dir="$1"
    rm -rf "${BATCH_DATA_DIR}"
    mkdir -p "${BATCH_DATA_DIR}"
    local item
    for item in vector_csr B_dense.bin B_dense_meta.txt C_dense.bin C_dense_meta.txt; do
        [ -e "${dataset_dir}/${item}" ] || continue
        ln -s "$(batch_abs_path "${dataset_dir}/${item}")" "${BATCH_DATA_DIR}/${item}"
    done
}

batch_prepare_case_data() {
    local dataset_root="$1" case_name="$2" M="$3" N="$4" K="$5" sparsity="$6" d="$7"
    local dataset_dir="${dataset_root}/${case_name}"
    local auto_generate="${SPMM_AUTO_GENERATE_DATA:-1}"

    if ! batch_validate_dataset "${dataset_dir}" "${M}" "${N}" "${K}" "${d}" >/dev/null 2>&1; then
        [ "${auto_generate}" = "1" ] || batch_die \
            "dataset missing or invalid: ${dataset_dir}; set SPMM_AUTO_GENERATE_DATA=1"
        echo "  generating dataset: ${case_name}"
        batch_generate_dataset "${dataset_dir}" "${M}" "${N}" "${K}" "${sparsity}" "${d}"
    fi
    batch_validate_dataset "${dataset_dir}" "${M}" "${N}" "${K}" "${d}" || batch_die \
        "dataset validation failed: ${dataset_dir}"
    batch_materialize_dataset "${dataset_dir}"
    BATCH_ACTIVE_DATASET_DIR="${dataset_dir}"
}

batch_select_tiling_report() {
    local n_columns="$1"
    local indptr_file="${BATCH_DATA_DIR}/vector_csr/A_indptr.bin"
    [ -f "${indptr_file}" ] || batch_die "missing ${indptr_file}"
    python3 - "${indptr_file}" "${n_columns}" <<'PY'
from array import array
from pathlib import Path
import sys

path = Path(sys.argv[1])
n = int(sys.argv[2])
raw = path.read_bytes()
if len(raw) < 8 or len(raw) % 4:
    raise SystemExit("invalid A_indptr.bin")
offsets = array("i")
offsets.frombytes(raw)
if sys.byteorder != "little":
    offsets.byteswap()
if offsets[0] != 0 or any(b < a for a, b in zip(offsets, offsets[1:])):
    raise SystemExit("invalid A_indptr.bin")
maxv = max((b - a for a, b in zip(offsets, offsets[1:])), default=0)
p512 = (n + 511) // 512 if n > 0 else 0
p1024 = (n + 1023) // 1024 if n > 0 else 0
workspace = "spmm_1d_kernel_workspace_unified"
direct = "spmm_1d_kernel_direct"

def ws(aic, ktile, bcols, name):
    return aic, ktile, bcols, name, workspace

def dr(aic, ktile, bcols, name):
    return aic, ktile, bcols, name, direct

cfg = None
if p512 == 1 and n > 256:
    if maxv <= 16:
        cfg = ws(32, 64, 512, "aic32_ktile64_bpack512_aivpp_l0cpp_p32")
    elif maxv <= 32:
        cfg = ws(32, 64, 512, "aic32_ktile64_bpack512_aivpp_l0cpp")
    elif maxv <= 64:
        cfg = ws(16, 128, 512, "aic16_ktile128_bpack512_aivpp")
    elif maxv <= 128:
        cfg = ws(16, 128, 512, "aic16_ktile128_bpack512_aivpp_l0cpp_p32")
    elif maxv <= 256 or maxv > 1024:
        cfg = ws(32, 64, 512, "aic32_ktile64_bpack512_aivpp_l0cpp_p32")

if cfg is None and p1024 == 2 and maxv <= 40:
    cfg = dr(64, 32, 1024, "aic64_ktile32_direct")
if cfg is None and n >= 1024 and 1 <= p1024 <= 4 and maxv <= 32:
    cfg = dr(64, 32, 1024, "aic64_ktile32_direct")
if cfg is None and p1024 == 1 and p512 == 2 and 32 < maxv <= 128:
    cfg = ws(32, 64, 512, "aic32_ktile64_bpack512_aivpp_l0cpp_p32")
if cfg is None and p1024 == 2 and 40 < maxv <= 64:
    cfg = ws(32, 64, 1024, "aic32_ktile64_bpack1024_l0cpp")
if cfg is None and p1024 == 2 and 64 < maxv <= 256:
    cfg = ws(16, 128, 1024, "aic16_ktile128_bpack1024_aivpp_l0cpp_p32")
if cfg is None and 4 <= p1024 <= 8 and 160 < maxv <= 1024:
    cfg = ws(16, 128, 1024, "aic16_ktile128_bpack1024_aivpp_l0cpp_p32")
if cfg is None and 4 <= p1024 <= 8 and 32 < maxv <= 160:
    cfg = ws(16, 128, 1024, "aic16_ktile128_bpack1024_aivpp_l0cpp")
if cfg is None and 5 <= p1024 <= 8 and maxv <= 32:
    cfg = ws(32, 64, 1024, "aic32_ktile64_bpack1024_l0cpp")
if cfg is None and p1024 >= 16 and 256 < maxv <= 512:
    cfg = ws(8, 256, 1024, "aic8_ktile256_bpack1024_aivpp")
if cfg is None and p1024 >= 16 and 512 < maxv <= 2048:
    cfg = ws(16, 128, 1024, "aic16_ktile128_bpack1024_aivpp")
if cfg is None and p1024 >= 16 and 32 < maxv <= 256:
    cfg = ws(16, 128, 2048, "aic16_ktile128_bpack2048_aivpp")
if cfg is None and p1024 >= 8 and 96 <= maxv <= 160:
    cfg = ws(16, 128, 1024, "aic16_ktile128_bpack1024_aivpp")
if cfg is None and p1024 >= 8 and 160 < maxv <= 256:
    cfg = ws(8, 256, 1024, "aic8_ktile256_bpack1024_aivpp")
if cfg is None and maxv <= 160:
    cfg = ws(16, 128, 512 if p1024 <= 1 else 1024,
             "aic16_ktile128_bpack512" if p1024 <= 1 else "aic16_ktile128_bpack1024")
if cfg is None and maxv <= 256:
    cfg = ws(8, 256, 1024, "aic8_ktile256")
if cfg is None and maxv <= 512:
    cfg = ws(4, 512, 1024, "aic4_ktile512")
if cfg is None and maxv <= 1024:
    cfg = ws(2, 1024, 1024, "aic2_ktile1024")
if cfg is None:
    cfg = ws(1, 2048, 1024, "aic1_ktile2048")

aic, ktile, bcols, variant, kernel = cfg
print(f"SPMM_SELECTED_MAX_VECTORS={maxv}")
print(f"SPMM_SELECTED_AIC_N_BATCH={aic}")
print(f"SPMM_SELECTED_SPARSE_K_TILE={ktile}")
print(f"SPMM_SELECTED_B_PACK_COLS={bcols}")
print(f"SPMM_SELECTED_VARIANT_NAME={variant}")
print(f"SPMM_SELECTED_RUNTIME_KERNEL_NAME={kernel}")
PY
}
