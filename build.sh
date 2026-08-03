set -e

BUILD_DIR=build
BUILD_OPS=""
RUN_TEST=OFF
ENABLE_PACKAGE=FALSE

export BASE_PATH=$(
  cd "$(dirname $0)"
  pwd
)
export BUILD_PATH="${BASE_PATH}/build"
export BUILD_OUT_PATH="${BASE_PATH}/build_out"
CANN_3RD_LIB_PATH="${BUILD_PATH}/third_party"

ARCH_INFO=$(uname -m)

# Formatting and error-reporting helpers.
dotted_line="----------------------------------------------------------------"
print_error() {
  echo
  echo $dotted_line
  local msg="$1"
  echo -e "\033[31m[ERROR] ${msg}\033[0m"
  echo $dotted_line
  echo
}

# Supported SoC versions.
# Keep longer names first to avoid incorrect prefix matches.
SUPPORT_COMPUTE_UNIT_SHORT=("ascend910_93" "ascend910b")
SUPPORT_COMPUTE_UNIT_SHORT=($(printf '%s\n' "${SUPPORT_COMPUTE_UNIT_SHORT[@]}" | awk '{print length($0) " " $0}' | sort -rn | cut -d ' ' -f2-))

# ==========================
# Validate the Ascend CANN environment.
# ==========================
ASCEND_HOME="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME}}"
if [ -z "${ASCEND_HOME}" ]; then
    echo "Error: Ascend/CANN environment is not configured."
    echo "Please source the Ascend environment script first, e.g.:"
    echo "  source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh"
    echo "  or source \${HOME}/Ascend/ascend-toolkit/latest/set_env.sh"
    exit 1
fi
# Ensure ASCEND_HOME_PATH is available to subsequent commands.
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-${ASCEND_HOME}}"
# Test options.
export LINUX_INCLUDE_PATH="${ASCEND_HOME_PATH}/${ARCH_INFO}-linux/include"
export EAGER_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64"

# ==========================
# Parse command-line arguments.
# ==========================
for arg in "$@"; do
    case $arg in
        --ops=*)
            BUILD_OPS="${arg#*=}"
            ;;
        --run)
            RUN_TEST=ON
            ;;
        --soc=*)
            SOC_VERSION="${arg#*=}"
            ;;
        --pkg)
            ENABLE_PACKAGE=TRUE
            ;;
        *)
            echo "Unknown option: $arg"
            echo "Usage:"
            echo "  bash build.sh                                # Build the library only"
            echo "  bash build.sh --ops=spmm_1d                    # Build AscSpMM"
            echo "  bash build.sh --ops=spmm_1d --run              # Build and run the AscSpMM test"
            echo "  bash build.sh --run                            # Build and run all available tests"
            echo "  bash build.sh --soc=ascend910_93               # Build for Ascend 910_93"
            echo "  bash build.sh --pkg                            # Build and package"
            echo "  bash build.sh --pkg --soc=ascend910b3          # Package for Ascend 910B3"
            exit 1
            ;;
    esac
done

# --run and --pkg are mutually exclusive.
if [ "${RUN_TEST}" == "ON" ] && [ "${ENABLE_PACKAGE}" == "TRUE" ]; then
  print_error "--run cannot be used with --pkg"
  exit 1
fi

# With --run and no --ops, select all test subdirectories containing CMakeLists.txt.
if [ "${RUN_TEST}" == "ON" ] && [ -z "${BUILD_OPS}" ]; then
    TEST_OP_LIST=()
    shopt -s nullglob
    for d in "${BASE_PATH}/test"/*/; do
        [ -d "$d" ] || continue
        name=$(basename "$d")
        if [ -f "${d}/CMakeLists.txt" ]; then
            TEST_OP_LIST+=("$name")
        fi
    done
    shopt -u nullglob
    if [ ${#TEST_OP_LIST[@]} -eq 0 ]; then
        print_error "No tests found under test/ (expected test/<op>/CMakeLists.txt)"
        exit 1
    fi
    BUILD_OPS=$(printf '%s\n' "${TEST_OP_LIST[@]}" | sort | paste -sd, -)
fi

echo "BUILD_OPS=${BUILD_OPS}, RUN_TEST=${RUN_TEST}, ENABLE_PACKAGE=${ENABLE_PACKAGE}"

# ==========================
# Build.
# ==========================
rm -rf ${BUILD_DIR}
mkdir -p ${BUILD_DIR}

# Set the default SoC and use the environment-provided CANN path.
if [ -z "${SOC_VERSION}" ]; then
    SOC_VERSION="ascend910b3"
fi

# Validate the SoC using prefix matching.
soc_lower=$(echo "${SOC_VERSION}" | tr '[:upper:]' '[:lower:]')
matched=""
for support_unit in "${SUPPORT_COMPUTE_UNIT_SHORT[@]}"; do
    if [[ "${soc_lower}" == "${support_unit}"* ]]; then
        matched="${support_unit}"
        break
    fi
done
if [ -z "${matched}" ]; then
    echo "Error: The soc [${SOC_VERSION}] is not supported."
    echo "Supported SOC: ${SUPPORT_COMPUTE_UNIT_SHORT[*]}"
    exit 1
fi

CMAKE_OPTIONS="-DSOC_VERSION=${SOC_VERSION} -DASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME}"

# Help find_package(ASC) locate ASCConfig.cmake.
if [ -z "${ASC_DIR}" ]; then
    for p in "${ASCEND_HOME}/lib64/cmake" "${ASCEND_HOME}/compiler/latest/lib64/cmake" \
             "${ASCEND_HOME}/ascendc/lib64/cmake"; do
        if [ -f "${p}/ASC/ASCConfig.cmake" ] || [ -f "${p}/ASC/asc-config.cmake" ]; then
            CMAKE_OPTIONS="${CMAKE_OPTIONS} -DCMAKE_PREFIX_PATH=${p}"
            break
        fi
    done
fi
[ -n "${ASC_DIR}" ] && CMAKE_OPTIONS="${CMAKE_OPTIONS} -DASC_DIR=${ASC_DIR}"

if [ -n "${BUILD_OPS}" ]; then
    # Convert the comma-separated operator list to a CMake list.
    TEST_NAMES_CMAKE="${BUILD_OPS//,/;}"
    CMAKE_OPTIONS="${CMAKE_OPTIONS} -DBUILD_TEST=ON -DTEST_NAMES=${TEST_NAMES_CMAKE}"
fi

# Generate test data only when --run is explicitly requested.
if [ "${RUN_TEST}" == "ON" ]; then
    CMAKE_OPTIONS="${CMAKE_OPTIONS} -DSPMM_1D_GENERATE_TEST_DATA=ON"
fi

if [ "${ENABLE_PACKAGE}" == "TRUE" ]; then
    CMAKE_OPTIONS="${CMAKE_OPTIONS} -DENABLE_PACKAGE=ON -DCANN_3RD_LIB_PATH=${CANN_3RD_LIB_PATH}"
fi

cmake -B ${BUILD_DIR} ${CMAKE_OPTIONS}
cmake --build ${BUILD_DIR} -j
if [ "${ENABLE_PACKAGE}" == "TRUE" ]; then
    cmake --build ${BUILD_DIR} --target package
else
    cmake --install ${BUILD_DIR}
fi


# ==========================
# Run operator tests.
# ==========================
if [ "${RUN_TEST}" == "ON" ]; then
    # Convert the comma-separated operator names to an array.
    IFS=',' read -ra OP_ARRAY <<< "${BUILD_OPS}"

    FAILED_OPS=()
    PASSED_OPS=()

    for op in "${OP_ARRAY[@]}"; do
        TEST_BIN="${BUILD_DIR}/test/${op}/${op}_test"
        echo ""
        echo "========== Running ${op}_test =========="
        if [ ! -f "${TEST_BIN}" ]; then
            echo "[ERROR] Test binary not found: ${TEST_BIN}"
            FAILED_OPS+=("${op}")
            continue
        fi

        TEST_ARGS=()
        if [ "${op}" = "spmm_1d" ]; then
            TEST_DATA_DIR="${SPMM_DATA_DIR:-${BUILD_PATH}/test/spmm_1d/data}"
            TEST_MANIFEST="${TEST_DATA_DIR}/manifest.json"
            TEST_VERIFY_LEVEL="${SPMM_TEST_VERIFY_LEVEL:-1}"
            TEST_DEVICE_ID="${SPMM_TEST_DEVICE_ID:-0}"

            if [ ! -f "${TEST_MANIFEST}" ]; then
                echo "[ERROR] spmm_1d test manifest not found: ${TEST_MANIFEST}"
                FAILED_OPS+=("${op}")
                continue
            fi
            [[ "${TEST_VERIFY_LEVEL}" =~ ^[0-9]+$ ]] || {
                echo "[ERROR] SPMM_TEST_VERIFY_LEVEL must be a non-negative integer"
                FAILED_OPS+=("${op}")
                continue
            }
            [[ "${TEST_DEVICE_ID}" =~ ^[0-9]+$ ]] || {
                echo "[ERROR] SPMM_TEST_DEVICE_ID must be a non-negative integer"
                FAILED_OPS+=("${op}")
                continue
            }

            if ! read -r TEST_M TEST_N TEST_K < <(
                python3 - "${TEST_MANIFEST}" <<'PY_MANIFEST'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    manifest = json.load(handle)

try:
    dims = tuple(int(manifest[name]) for name in ("M", "N", "K"))
except (KeyError, TypeError, ValueError) as exc:
    raise SystemExit(f"invalid SpMM test manifest: {exc}")

if any(value <= 0 for value in dims):
    raise SystemExit(f"invalid SpMM dimensions in manifest: {dims}")

print(*dims)
PY_MANIFEST
            ); then
                echo "[ERROR] Failed to read SpMM dimensions from ${TEST_MANIFEST}"
                FAILED_OPS+=("${op}")
                continue
            fi

            TEST_ARGS=(
                "${TEST_M}" "${TEST_N}" "${TEST_K}"
                "${TEST_VERIFY_LEVEL}" "${TEST_DEVICE_ID}" "${TEST_DATA_DIR}"
            )
            printf '[INFO] spmm_1d CI case: M=%s, N=%s, K=%s, verifyLevel=%s, deviceId=%s\n' \
                "${TEST_M}" "${TEST_N}" "${TEST_K}" \
                "${TEST_VERIFY_LEVEL}" "${TEST_DEVICE_ID}"
        fi

        # Disable errexit while capturing the test exit code.
        set +e
        ACLSPARSE_SPMM_1D_KERNEL_DIR="${BUILD_OUT_PATH}/lib64/spmm_1d_kernels" \
        LD_LIBRARY_PATH="${BUILD_OUT_PATH}/lib64:${LD_LIBRARY_PATH}" \
        "${TEST_BIN}" "${TEST_ARGS[@]}"
        exit_code=$?
        set -e
        if [ $exit_code -eq 0 ]; then
            echo "[PASS] ${op}_test"
            PASSED_OPS+=("${op}")
        else
            echo "[FAIL] ${op}_test (exit code: $exit_code)"
            FAILED_OPS+=("${op}")
        fi
    done

    # Summarize test results.
    echo ""
    echo "========================================"
    echo "Test Summary:"
    echo "  Passed: ${#PASSED_OPS[@]} - ${PASSED_OPS[*]}"
    echo "  Failed: ${#FAILED_OPS[@]} - ${FAILED_OPS[*]}"
    echo "========================================"

    if [ ${#FAILED_OPS[@]} -gt 0 ]; then
        exit 1
    fi
fi
