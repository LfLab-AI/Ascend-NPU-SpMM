# AscSpMM

`AscSpMM` is a sparse matrix-dense matrix multiplication operator for Ascend NPUs.

The operator computes:

```text
C = A × B
```

Here, A is stored in vector-CSR format, B is a dense matrix, and C is the dense output matrix. The data types of A and B are FP16, and the data type of C is FP32.

## 1. Directory Structure

```text
sparse/spmm_1d/arch22/
├── CMakeLists.txt
├── spmm_1d.h
├── spmm_1d_host.cpp
├── spmm_1d_kernel.cce
└── internal/
    ├── spmm_1d_fp16_utils.h
    ├── spmm_1d_handle_compat.cpp
    ├── spmm_1d_kernel_utils.h
    ├── spmm_1d_kernel_variant.inc
    ├── spmm_1d_rt.h
    └── spmm_1d_tiling_keys.h

test/spmm_1d/arch22/
├── CMakeLists.txt
├── spmm_1d_test.cpp
├── utils/
│   ├── data_utils.h
│   └── file_utils.h
├── scripts/
│   ├── batch_common.sh
│   ├── prof.py
│   ├── run.sh
│   ├── spmm_1d_gen_data.py
│   ├── test_error.sh
│   ├── test_memory.sh
│   └── test_time.sh
└── tools/
    ├── generate_full_datasets.py
    └── spmm_1d_benchmark_cases.json
```

`data/`, `datasets_full/`, `datasets_error/`, profiling results, `build/`, and `build_out/` are all artifacts generated during execution or building.

## 2. Usage Instructions

### 2.1 Data Format

A is divided into row blocks of 16 consecutive rows and stored in vector-CSR format:

| Data | Type | Description |
|---|---|---|
| `values` | FP16 | Stores 16 elements of each nonzero vector block contiguously |
| `columnIndices` | int32 | The column index in A corresponding to each vector block |
| `rowOffsets` | int32 | Row-block pointer with a length of `M / 16 + 1` |
| `B` | FP16 | `K × N`, row-major |
| `C` | FP32 | `M × N`, written in column-major order on the device side |

The correspondence between test data files is as follows:

```text
vector_csr/A_data.bin    -> values
vector_csr/A_cols.bin    -> columnIndices
vector_csr/A_indptr.bin  -> rowOffsets
B_dense.bin              -> B
C_dense.bin              -> FP32 reference
```

The test reference should be computed by promoting the actually stored FP16 A and B to FP32.

The operator automatically selects a kernel based on the maximum number of nonzero vectors in each row block and N. Before invocation, B must be zero-padded according to the N granularity of the selected kernel, and C must be allocated according to the padded N. The test program has already completed this processing.

The B-pack workspace is calculated based on the number of AI Cores at runtime and the maximum row-block width. The caller should provide the actual capacity in the number of FP16 elements through `totalBPackElements`; if the capacity is insufficient, the interface returns `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`.

### 2.2 Public Interface

The interface declaration is located in `include/cann_ops_sparse.h`:

```cpp
aclsparseStatus_t aclsparseSpmm_1d(
    aclsparseHandle_t handle,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t vectorLength,
    const void *values,
    int64_t maxVectorsPerRow,
    const int32_t *columnIndices,
    const int32_t *rowOffsets,
    const void *b,
    void *c,
    int64_t totalBPackElements,
    void *bPackWorkspace);
```

Parameter descriptions:

| Parameter | Location | Description |
|---|---|---|
| `handle` | Host | aclSPARSE handle containing the execution stream |
| `m` | Host | Number of rows in A and C; must be greater than 0 and divisible by 16 |
| `n` | Host | Number of columns in B and C; the number of columns after padding should be passed |
| `k` | Host | Number of columns in A and number of rows in B |
| `vectorLength` | Host | Structured vector length; must be 16 |
| `values` | Device | Nonzero vector data in vector-CSR format, FP16 |
| `maxVectorsPerRow` | Host | Maximum number of nonzero vectors among all row blocks |
| `columnIndices` | Device | Vector-CSR column indices, int32 |
| `rowOffsets` | Device | Vector-CSR row-block pointer, int32 |
| `b` | Device | Dense matrix B, FP16, row-major, with dimensions `K × n` |
| `c` | Device | Output matrix C, FP32, with dimensions `M × n` |
| `totalBPackElements` | Host | Number of FP16 elements that `bPackWorkspace` can hold |
| `bPackWorkspace` | Device | Temporary B-pack workspace |

Usage constraints:

- A, B, C, indices, workspace, and debug buffers must all reside in Device memory;
- B must be stored in row-major order according to the passed `n`; the padding region should be filled with 0;
- The device output of C is column-major, and element `(i, j)` is located at `c[j * m + i]`;
- `totalBPackElements` must cover the workspace requirement calculated by the Host;
- The interface synchronizes the stream corresponding to the handle after the kernel launch.

Main return values:

| Return Value | Description |
|---|---|
| `ACL_SPARSE_STATUS_SUCCESS` | Execution succeeded |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | The handle is null |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | The input parameters, dimensions, alignment, or pointers are invalid |
| `ACL_SPARSE_STATUS_ARCH_MISMATCH` | The current SoC does not support the arch22 implementation |
| `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` | The workspace capacity is insufficient |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | The current build does not support the requested debug mode |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | Kernel registration, launch, synchronization, or device information query failed |

## 3. Build and Run

### 3.1 Environment Setup

Load the Ascend CANN environment:

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

The toolchain path can also be specified explicitly:

```bash
export ASCEND_HOME_PATH=/path/to/ascend-toolkit/latest
```

### 3.2 Build

Run the following command in the repository root directory:

```bash
bash build.sh --ops=spmm_1d --soc=ascend910b3
```

Build and run the default test:

```bash
bash build.sh --ops=spmm_1d --soc=ascend910b3 --run
```

`--run` reads `build/test/spmm_1d/data/manifest.json`, which is generated during the build phase, and automatically passes the test matrix dimensions `M`, `N`, and `K`, as well as the data directory, to `spmm_1d_test`. By default, correctness verification is performed using device 0; this can be overridden through the following environment variables:

```bash
SPMM_TEST_VERIFY_LEVEL=1 SPMM_TEST_DEVICE_ID=0 \
bash build.sh --ops=spmm_1d --soc=ascend910b3 --run
```

Main outputs:

```text
build/test/spmm_1d/spmm_1d_test
build_out/lib64/libops_sparse.so
build_out/lib64/spmm_1d_kernels/*.o
```

To manually specify the kernel directory:

```bash
export ACLSPARSE_SPMM_1D_KERNEL_DIR="$PWD/build_out/lib64/spmm_1d_kernels"
```

### 3.3 Run Script Parameters

Enter the script directory:

```bash
cd test/spmm_1d/arch22/scripts
```

`run.sh` is used for single-case data generation, correctness verification, or profiling:

```text
./run.sh <M> <N> <K> [sparsity] [d] [mode] [device_id]
```

| Parameter | Description | Default Value |
|---|---|---|
| `M` | Number of rows in A and C | Required |
| `N` | Original number of columns in B and C | Required |
| `K` | Number of columns in A and number of rows in B | Required |
| `sparsity` | Sparsity of A, an integer in the range `[0, 99]` | `85` |
| `d` | Structured vector length | `16` |
| `mode` | `gen` generates data; `verify` performs verification; `prof` performs profiling using msprof | `verify` |
| `device_id` | Ascend device ID | `0` |

The batch scripts `test_time.sh`, `test_memory.sh`, and `test_error.sh` use the same positional parameters:

```text
<script> <cases_json> [device_id] [case_name ...]
```

| Parameter | Description | Default Value |
|---|---|---|
| `cases_json` | Case configuration JSON file | Required |
| `device_id` | Ascend device ID | `0` |
| `case_name` | Run only the specified case; multiple cases can be provided, and all cases in the JSON are run if omitted | All cases |

### 3.4 Single-Case Execution

Generate data:

```bash
./run.sh 256 256 256 90 16 gen 0
```

Perform correctness verification:

```bash
./run.sh 256 256 256 90 16 verify 0
```

Perform profiling:

```bash
./run.sh 4096 4096 4096 95 16 prof 0
```

Use an already generated case in `datasets_full`:

```bash
SPMM_FULL_DATA_CASE=bench_sq_m4096_n4096_k4096_s95_d16 \
./run.sh 4096 4096 4096 95 16 verify 0
```

### 3.5 Batch Execution

Run the following commands from the `test/spmm_1d/arch22` directory.

Generate the time and memory test datasets:

```bash
python3 tools/generate_full_datasets.py \
  --cases tools/spmm_1d_benchmark_cases.json \
  --out datasets_full
```

Time test:

```bash
scripts/test_time.sh tools/spmm_1d_benchmark_cases.json 0
```

The results are saved to:

```text
scripts/prof_time_cases/time_summary.tsv
```

Memory test:

```bash
scripts/test_memory.sh tools/spmm_1d_benchmark_cases.json 0
```

The results are saved to:

```text
scripts/prof_memory_cases/memory_summary.csv
```

Error test:

```bash
scripts/test_error.sh tools/spmm_1d_benchmark_cases.json 0
```

The results are saved to:

```text
scripts/error_test_results/spmm_error_metrics.csv
```
