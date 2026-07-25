# aclsparseSpmm_1d

`aclsparseSpmm_1d` 是面向 Ascend 910B / Ascend 910_93（arch22）的 1-D 结构化稀疏矩阵乘算子。

算子计算：

```text
C = A × B
```

其中 A 使用 vector-CSR 格式存储，B 为稠密矩阵，C 为稠密输出矩阵。A、B 的数据类型为 FP16，C 的数据类型为 FP32。结构化向量长度固定为 16，因此要求 `M % 16 == 0`。

## 1. 目录结构

```text
sparse/spmm_1d/arch22/
├── CMakeLists.txt
├── spmm_1d.h
├── spmm_1d_host.cpp
├── spmm_1d_kernel.cce
└── internal/
    ├── spmm_1d_fp16_utils.h
    ├── spmm_1d_fp32_utils.h
    ├── spmm_1d_handle_compat.cpp
    ├── spmm_1d_kernel_utils.h
    ├── spmm_1d_rt.h
    └── spmm_1d_types.h

test/spmm_1d/arch22/
├── CMakeLists.txt
├── README.md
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
    ├── generate_ci_data.py
    ├── generate_error_datasets.py
    ├── generate_full_datasets.py
    ├── run_error_tests.py
    ├── spmm_1d_benchmark_cases.json
    ├── spmm_1d_msprof_memory.py
    └── use_full_dataset.py
```

`data/`、`datasets_full/`、`datasets_error/`、profiling 结果、`build/` 和 `build_out/` 均为运行或构建生成物。

## 2. 使用说明

### 2.1 数据格式

A 按连续 16 行划分为一个 row block，并以 vector-CSR 格式保存：

| 数据 | 类型 | 说明 |
|---|---|---|
| `values` | FP16 | 每个非零向量块连续保存 16 个元素 |
| `columnIndices` | int32 | 每个向量块对应的 A 列号 |
| `rowOffsets` | int32 | row-block 指针，长度为 `M / 16 + 1` |
| `B` | FP16 | `K × N`，row-major |
| `C` | FP32 | `M × N`，设备侧按 column-major 写出 |

测试数据文件对应关系如下：

```text
vector_csr/A_data.bin    -> values
vector_csr/A_cols.bin    -> columnIndices
vector_csr/A_indptr.bin  -> rowOffsets
B_dense.bin              -> B
C_dense.bin              -> FP32 reference
```

测试 reference 应使用实际保存的 FP16 A、B 提升为 FP32 后计算。

算子根据每个 row block 的最大非零向量数和 N 自动选择 kernel。调用前需要按照所选 kernel 的 N 粒度对 B 进行零填充，并按填充后的 N 分配 C。测试程序已经完成该处理。

B-pack workspace 按运行时 AI Core 数和最大 row-block 宽度计算。调用方应按 FP16 元素数通过 `totalBPackElements` 提供实际容量；容量不足时接口返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`。

### 2.2 公共接口

接口声明位于 `include/cann_ops_sparse.h`：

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
    const int64_t *bPackOffsets,
    int64_t totalBPackElements,
    void *bPackWorkspace,
    int32_t *debugOutput,
    int32_t debugEnable);
```

参数说明：

| 参数 | 位置 | 说明 |
|---|---|---|
| `handle` | Host | aclSPARSE handle，包含执行 stream |
| `m` | Host | A、C 的行数，必须大于 0 且能被 16 整除 |
| `n` | Host | B、C 的列数；应传入完成 padding 后的列数 |
| `k` | Host | A 的列数及 B 的行数 |
| `vectorLength` | Host | 结构化向量长度，必须为 16 |
| `values` | Device | vector-CSR 非零向量数据，FP16 |
| `maxVectorsPerRow` | Host | 所有 row block 中非零向量数的最大值 |
| `columnIndices` | Device | vector-CSR 列索引，int32 |
| `rowOffsets` | Device | vector-CSR row-block 指针，int32 |
| `b` | Device | 稠密矩阵 B，FP16、row-major，尺寸为 `K × n` |
| `c` | Device | 输出矩阵 C，FP32，尺寸为 `M × n` |
| `bPackOffsets` | Device | 保留参数；不参与计算，传入 `nullptr` |
| `totalBPackElements` | Host | `bPackWorkspace` 可容纳的 FP16 元素数 |
| `bPackWorkspace` | Device | B-pack 临时工作空间 |
| `debugOutput` | Device | 调试输出缓冲区；未启用调试时可传 `nullptr` |
| `debugEnable` | Host | 是否启用 kernel 调试；release 构建应传 0 |

使用约束：

- A、B、C、索引、workspace 和 debug 缓冲区均为 Device 内存；
- B 必须按照传入的 `n` 进行 row-major 存储；padding 区域应填 0；
- C 的设备输出为 column-major，元素 `(i, j)` 位于 `c[j * m + i]`；
- `totalBPackElements` 必须覆盖 Host 计算出的 workspace 需求；
- 接口在 kernel launch 后同步 handle 对应的 stream。

主要返回值：

| 返回值 | 说明 |
|---|---|
| `ACL_SPARSE_STATUS_SUCCESS` | 执行成功 |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | handle 为空 |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | 输入参数、维度、对齐或指针非法 |
| `ACL_SPARSE_STATUS_ARCH_MISMATCH` | 当前 SoC 不支持 arch22 实现 |
| `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` | workspace 容量不足 |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | 当前构建不支持请求的调试模式 |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | kernel 注册、启动、同步或设备信息查询失败 |

## 3. 构建与运行

### 3.1 环境准备

加载 Ascend CANN 环境：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

也可以显式指定工具链路径：

```bash
export ASCEND_HOME_PATH=/path/to/ascend-toolkit/latest
```

### 3.2 构建

在仓库根目录执行：

```bash
bash build.sh --ops=spmm_1d --soc=ascend910b3
```

构建并运行默认测试：

```bash
bash build.sh --ops=spmm_1d --soc=ascend910b3 --run
```

`--run` 会读取构建阶段生成的 `build/test/spmm_1d/data/manifest.json`，自动将测试矩阵的 `M`、`N`、`K` 和数据目录传给 `spmm_1d_test`。默认执行正确性验证并使用设备 0；可通过以下环境变量覆盖：

```bash
SPMM_TEST_VERIFY_LEVEL=1 SPMM_TEST_DEVICE_ID=0 \
bash build.sh --ops=spmm_1d --soc=ascend910b3 --run
```

主要输出：

```text
build/test/spmm_1d/spmm_1d_test
build_out/lib64/libops_sparse.so
build_out/lib64/spmm_1d_kernels/*.o
```

如需手动指定 kernel 目录：

```bash
export ACLSPARSE_SPMM_1D_KERNEL_DIR="$PWD/build_out/lib64/spmm_1d_kernels"
```

### 3.3 运行脚本参数

进入脚本目录：

```bash
cd test/spmm_1d/arch22/scripts
```

`run.sh` 用于单 case 数据生成、正确性验证或 profiling：

```text
./run.sh <M> <N> <K> [sparsity] [d] [mode] [device_id]
```

| 参数 | 说明 | 默认值 |
|---|---|---|
| `M` | A、C 的行数 | 必填 |
| `N` | B、C 的原始列数 | 必填 |
| `K` | A 的列数及 B 的行数 | 必填 |
| `sparsity` | A 的稀疏率，整数范围 `[0, 99]` | `85` |
| `d` | 结构化向量长度 | `16` |
| `mode` | `gen` 生成数据；`verify` 验证；`prof` 使用 msprof profiling | `verify` |
| `device_id` | Ascend 设备编号 | `0` |

批量脚本 `test_time.sh`、`test_memory.sh` 和 `test_error.sh` 使用相同的位置参数：

```text
<script> <cases_json> [device_id] [case_name ...]
```

| 参数 | 说明 | 默认值 |
|---|---|---|
| `cases_json` | case 配置 JSON 文件 | 必填 |
| `device_id` | Ascend 设备编号 | `0` |
| `case_name` | 仅运行指定 case；可传入多个，省略时运行 JSON 中全部 case | 全部 case |

### 3.4 单 case 运行

生成数据：

```bash
./run.sh 256 256 256 90 16 gen 0
```

执行正确性验证：

```bash
./run.sh 256 256 256 90 16 verify 0
```

执行 profiling：

```bash
./run.sh 4096 4096 4096 95 16 prof 0
```

使用 `datasets_full` 中已经生成的 case：

```bash
SPMM_FULL_DATA_CASE=bench_sq_m4096_n4096_k4096_s95_d16 \
./run.sh 4096 4096 4096 95 16 verify 0
```

### 3.5 批量运行

以下命令从 `test/spmm_1d/arch22` 目录执行。

生成时间和内存测试数据集：

```bash
python3 tools/generate_full_datasets.py \
  --cases tools/spmm_1d_benchmark_cases.json \
  --out datasets_full
```

时间测试：

```bash
scripts/test_time.sh tools/spmm_1d_benchmark_cases.json 0
```

结果保存在：

```text
scripts/prof_time_cases/time_summary.tsv
```

内存测试：

```bash
scripts/test_memory.sh tools/spmm_1d_benchmark_cases.json 0
```

结果保存在：

```text
scripts/prof_memory_cases/memory_summary.csv
```

生成误差测试数据集：

```bash
python3 tools/generate_error_datasets.py \
  --cases tools/spmm_1d_benchmark_cases.json \
  --out datasets_error \
  --replicas 3
```

误差测试：

```bash
scripts/test_error.sh tools/spmm_1d_benchmark_cases.json 0
```

结果保存在：

```text
scripts/error_test_results/spmm_error_metrics.csv
```

### 引用我们的工作请联系：[liusong@xjtu.edu.cn]

