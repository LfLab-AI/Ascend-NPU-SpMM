# AscSpMM 算子实现、运行与测试说明

> 适用版本：多 tiling 特化 kernel、host 运行时 dispatch、原生 FP16 A/B 输入、FP32 累加与 FP32 C 输出版本。  
> 以下命令假设项目位于 `/path/to/ascSpMM`。进入项目根目录后，后续路径均相对于 `ascSpMM/`。  
> 当前向量块维度：`d = 16`。A 按连续 16 行组成一个竖直向量块，因此数据生成要求 `M % 16 == 0`；N、K 可以不是 16 的倍数。

---

## 1. 项目概述

本项目实现结构化稀疏矩阵与稠密矩阵乘法：

```text
C = A_sparse × B_dense
```

矩阵和存储约定：

```text
A: M × K，16 行竖直向量块结构化稀疏，vector-CSR
B: K × N，row-major，FP16
C: M × N，kernel 输出 FP32，当前 GM 布局为 column-major
```

当前版本的主要特点：

1. A、B 从文件到 kernel 全程使用原生 FP16，不再由 host 从 FP32 临时转换；
2. Cube MAD 使用 FP16 输入和 FP32 L0C 累加，最终以 FP32 写回 C；
3. 一次编译 4 个 tiling 特化 kernel，host 根据 `max_vectors_per_row` 自动 dispatch；
4. 支持 N/K 非规则值，host 对 N 方向做零 padding；
5. 提供单 case 运行、批量时间、批量内存和批量误差测试；
6. 批量测试集合共 42 组：28 个方阵对比 case 和 14 个长方形/特殊 case。

关键文件结构：

```text
ascSpMM/
├── Readme_ascSpMM.md
├── include/				# 一些必要的头文件
├── src/
│   ├── main.cpp
│   ├── spmm.h
│   ├── spmm_kernel.cce
│   └── utils/
│       ├── file_utils.h
├── shell/
│   ├── makefile
│   ├── batch_common.sh
│   ├── run.sh
│   ├── test_time.sh
│   ├── test_memory.sh
│   ├── test_error.sh
│   ├── prof.py
│   └── spmm_gen_data.py
├── tools/
│   ├── spmm_benchmark_cases.json
│   ├── generate_full_datasets.py
│   ├── generate_error_datasets.py
│   ├── use_full_dataset.py
│   ├── spmm_msprof_memory.py
│   └── run_error_tests.py
├── data/                 # 当前运行数据
├── datasets_full/        # 时间/内存测试数据，生成后存在
└── datasets_error/       # 三组误差测试数据，生成后存在
```

以下目录由编译或测试过程生成：

```text
shell/build/
shell/prof_time_cases/
shell/prof_memory_cases/
shell/error_test_results/
```

---

## 2. 主要运行方法

### 2.1 环境与首次准备

进入工程目录：

```bash
cd /path/to/ascSpMM
```

除非另有说明，本文后续命令均从 `ascSpMM/` 根目录开始执行。

确认 Ascend 环境、Python 和 msprof 可用：

```bash
npu-smi info
python3 --version
msprof --help >/dev/null
```

当前数据合同为：

```text
vector_csr/A_data.bin     FP16
vector_csr/A_cols.bin     int32
vector_csr/A_indptr.bin   int32
B_dense.bin               FP16，K × N，row-major
C_dense.bin               FP32，M × N，row-major reference
```


### 2.2 生成 42 组 full dataset

`datasets_full` 供时间测试、内存测试以及 `run.sh` 的 full-dataset 模式使用：

```bash
python3 tools/generate_full_datasets.py \
  --cases tools/spmm_benchmark_cases.json \
  --out datasets_full \
  --force
```

检查数量：

```bash
find datasets_full \
  -mindepth 2 \
  -maxdepth 2 \
  -name manifest.json \
  | wc -l
```

全部完成应为：

```text
42
```

抽查数据类型：

```bash
case_dir="datasets_full/bench_sq_m256_n256_k256_s90_d16"

grep -H '^dtype:' \
  "${case_dir}/vector_csr/A_vector_csr_meta.txt" \
  "${case_dir}/B_dense_meta.txt" \
  "${case_dir}/C_dense_meta.txt"
```

预期 A/B 为 `float16`，C 为 `float32`。

### 2.3 完整编译一次

```bash
cd shell
make clean
make
cd ..
```

也可以让任意批量脚本通过 `rebuild=1` 在整批开始前编译一次。后续测试均传 `rebuild=0`，避免重复编译。

### 2.4 使用 `run.sh` 运行单个 case

 `run.sh` 完整命令：

```bash
./run.sh <M> <N> <K> [sparsity] [d] [mode] [device_id] [rebuild]
```

模式：

```text
gen      准备数据后退出
verify   执行结果验证
prof     使用 msprof 采集 kernel 时间
```

使用临时数据生成并验证：

```bash
cd shell

SPMM_FORCE_REGEN=1 \
./run.sh 256 256 256 90 16 verify 0 1
```

后续复用现有 build：

```bash
./run.sh 256 256 256 90 16 verify 0 0
```

使用预生成 full dataset：

```bash
SPMM_FULL_DATA_CASE=bench_sq_m4096_n4096_k4096_s95_d16 \
./run.sh 4096 4096 4096 95 16 verify 0 0
```

单 case profiling：

```bash
SPMM_FULL_DATA_CASE=bench_sq_m4096_n4096_k4096_s95_d16 \
./run.sh 4096 4096 4096 95 16 prof 0 0
```

仅生成/切换数据：

```bash
./run.sh 256 256 256 90 16 gen 0 0
```


### 2.5 批量时间测试：`test_time.sh`

三个批量入口统一使用：

```bash
<script> <cases_json> [device_id] [rebuild] [case_name ...]
```

以下命令从 `ascSpMM/` 根目录开始。第一次编译并测试一个 case：

```bash
cd shell

./test_time.sh \
  ../tools/spmm_benchmark_cases.json \
  0 \
  1 \
  bench_sq_m256_n256_k256_s90_d16
```

复用已有 build，测试全部 42 组：

```bash
./test_time.sh \
  ../tools/spmm_benchmark_cases.json \
  0 \
  0
```

只测试指定 case：

```bash
./test_time.sh \
  ../tools/spmm_benchmark_cases.json \
  0 \
  0 \
  bench_sq_m4096_n4096_k4096_s95_d16 \
  bench_stress_m8192_n8192_k8192_s95_d16
```

结果：

```text
shell/prof_time_cases/time_summary.tsv
```

主要列：

```text
case_name
M N K sparsity
avg_ms
effective_tflops
dense_equiv_tflops
max_vectors_per_row
AIC_N_BATCH
SPARSE_K_TILE
```

### 2.6 批量内存测试：`test_memory.sh`

以下命令从 `ascSpMM/` 根目录开始，并复用已有 build：

```bash
cd shell

./test_memory.sh \
  ../tools/spmm_benchmark_cases.json \
  0 \
  0
```

单 case：

```bash
./test_memory.sh \
  ../tools/spmm_benchmark_cases.json \
  0 \
  0 \
  bench_sq_m4096_n4096_k4096_s95_d16
```

结果：

```text
shell/prof_memory_cases/memory_summary.csv
```

指标：

```text
input_binary_MiB
requested_device_gm_MiB
msprof_app_hbm_peak_MiB
```

### 2.7 生成误差测试数据

误差测试使用三套独立、可复现数据：

```text
datasets_error/
├── dataset1/<case>/
├── dataset2/<case>/
└── dataset3/<case>/
```

在 `ascSpMM/` 根目录先估算空间：

```bash
python3 tools/generate_error_datasets.py \
  --cases tools/spmm_benchmark_cases.json \
  --out datasets_error \
  --replicas 3 \
  --dry-run
```

生成全部 126 份数据：

```bash
python3 tools/generate_error_datasets.py \
  --cases tools/spmm_benchmark_cases.json \
  --out datasets_error \
  --replicas 3
```

生成器支持断点续跑；完整数据会自动跳过。

### 2.8 批量误差测试：`test_error.sh`

以下命令从 `ascSpMM/` 根目录开始：

```bash
cd shell

./test_error.sh \
  ../tools/spmm_benchmark_cases.json \
  0 \
  0
```

默认：

```text
dataset IDs        = 1 2 3
denominator floor  = 0.1
```

结果：

```text
shell/error_test_results/spmm_error_metrics.csv
```

每个 case 有三行，核心指标为：

```text
max_upper_relative_error
max_lower_relative_error
mean_relative_error
```

其中：

```text
上区间：kernel > reference
下区间：kernel < reference
相对误差分母：max(|reference|, 0.1)
平均值：所有元素绝对相对误差的平均值
```

### 2.9 三类批量测试输出汇总

| 脚本 | 数据集 | 主要输出 |
|---|---|---|
| `test_time.sh` | `datasets_full/<case>` | `prof_time_cases/time_summary.tsv` |
| `test_memory.sh` | `datasets_full/<case>` | `prof_memory_cases/memory_summary.csv` |
| `test_error.sh` | `datasets_error/dataset1~3/<case>` | `error_test_results/spmm_error_metrics.csv` |

---

## 3. 数学逻辑与 vector-CSR

标准矩阵乘法：

```text
A ∈ R^(M × K)
B ∈ R^(K × N)
C ∈ R^(M × N)

C[i, j] = Σ A[i, k] × B[k, j]
```

A 被按 16 行划分为 row block。每个非零向量块包含：

```text
1 个 A 列号
连续 16 行的 16 个 FP16 数值
```

一个 row block 可表示为：

```text
A_block:     16 × 非零向量块数
B_selected:  非零向量块数 × N
C_block:     16 × N

C_block = A_block × B_selected
```

为了适配 Cube，kernel 计算转置形式：

```text
C_block^T = B_selected^T × A_block^T
```

---

## 4. 输入输出格式

### 4.1 A：vector-CSR

| 文件 | 类型 | 含义 |
|---|---:|---|
| `vector_csr/A_data.bin` | FP16 | 所有非零向量块数值，每块连续 d 个元素 |
| `vector_csr/A_cols.bin` | int32 | 每个向量块对应的 A 列号/B 行号 |
| `vector_csr/A_indptr.bin` | int32 | row-block 指针，长度 `M/d + 1` |
| `A_vector_csr_meta.txt` | 文本 | shape、d、向量块数、dtype 等元信息 |

第 r 个 row block 的向量范围：

```text
A_indptr[r] ... A_indptr[r+1]-1
```

`max_vectors_per_row` 决定 host 选择哪个 tiling kernel。

### 4.2 B：FP16 row-major

```text
B_dense.bin: K × N_original，FP16，row-major
B[k, n] = B_dense[k × N_original + n]
```

host 按所选 kernel 的 N 粒度构造：

```text
N_kernel = align_up(N_original, AIC_N_BATCH × 16)
```

额外列填 0，验证时只比较原始 N。

### 4.3 C：FP32 reference 与 FP32 kernel 输出

参考结果：

```text
C_dense.bin: M × N，FP32，row-major
```

生成逻辑：

```text
A_fp16 = quantize(A)
B_fp16 = quantize(B)
C_ref_fp32 = fp32(A_fp16) × fp32(B_fp16)
```

kernel：

```text
L0A: FP16
L0B: FP16
L0C: FP32
GM C: FP32，column-major
```

验证索引：

```text
got = C_out[j × M + i]
ref = C_ref[i × N + j]
```

---

## 5. Kernel 接口与运行时 dispatch

host 通过 `ascblasSpmm(...)` 传入：

```text
M、N_kernel、K
A values / cols / indptr
B_padded
C
B-pack workspace
workspace offsets
debug buffer
```

一次编译生成 4 个特化版本：

| max_vectors_per_row | AIC_N_BATCH | 每次处理 N 列 | SPARSE_K_TILE |
|---:|---:|---:|---:|
| `<= 256` | 8 | 128 | 256 |
| `<= 512` | 4 | 64 | 512 |
| `<= 1024` | 2 | 32 | 1024 |
| `> 1024` | 1 | 16 | 2048 |

这样既保留编译期常量优化，又能在运行时适配不同稀疏结构。

---

## 6. AIV/AIC 整体流水

```text
[Host]
  读取 FP16 A/B 与 FP32 C reference
  分析 A_indptr 并选择 kernel
  对 B 的 N 方向补零
  分配 GM 与 B-pack workspace
          │
          ▼
[AIV]
  按 A_cols gather B 行
  在 UB 中整理 B panel
  写入连续 GM workspace
  ready/ack 双缓冲同步
          │
          ▼
[AIC]
  B pack → L1_A → L0A
  A values → L1_B → L0B
  FP16 × FP16，FP32 L0C 累加
  Fixpipe 将 FP32 C 写回 GM
          │
          ▼
[Host]
  verify / profiler 解析
```

AIV 负责不规则 gather 和 pack；AIC 负责连续搬运、Cube MAD 和写回。

---

## 7. 同步与 workspace

AIV 与 AIC 使用 producer-consumer 同步：

```text
AIV 写 slot
→ ready
→ AIC 消费
→ ack
→ AIV 复用 slot
```

AIC 内部同步顺序：

```text
GM → L1
→ L1 → L0
→ MAD
→ Fixpipe
```

B-pack workspace 为双缓冲 ring。当前内存测试显示，大规模或较低稀疏度 case 中，B-pack workspace 往往是显式 Device GM 的主要组成部分。

---

## 8. Host 侧流程

```text
1. 初始化 ACL、device、stream、handle
2. 读取 FP16 vector-CSR A
3. 统计 max_vectors_per_row
4. 选择 4 个特化 kernel 之一
5. 对 N 方向做 padding
6. 读取 FP16 B 并构造 B_padded
7. 计算 workspace offsets
8. 分配 Device GM
9. H2D
10. 启动 kernel
11. verify：D2H C，与 FP32 reference 比较
12. prof：重复启动并解析 msprof
13. 清理资源
```

---

## 9. 主要优化

1. **C 核/V 核协同**：AIV 处理 gather/pack，AIC 处理矩阵乘加；
2. **vector-CSR**：16 行竖直向量块匹配 Cube 输出块；
3. **多 tiling dispatch**：按稀疏 K 长度动态选特化 kernel；
4. **B pack 连续化**：将随机 B 行整理为连续 workspace；
5. **A 块复用**：同一 row block 的 A 在多个 N batch 间复用；
6. **N padding**：避免非满 N batch 的复杂处理；
7. **K 尾块支持**：区分真实长度和硬件对齐长度；
8. **双缓冲 workspace**：AIV 生产与 AIC 消费重叠；
9. **FP32 累加**：FP16 输入在 L0C 中进行 FP32 累加和输出。

---

## 10. 验证与误差指标

原有 pass/fail 判定仍由：

```text
SPMM_VERIFY_ABS_TOL
SPMM_VERIFY_REL_TOL
```

控制。

方向感知误差使用：

```text
relative_error =
    |kernel - reference|
    / max(|reference|, denominator_floor)
```

默认批量测试采用：

```text
denominator_floor = 0.1
```

机器可解析输出：

```text
SPMM_VERIFY_METRICS,M,N,K,max_upper_relative_error,max_lower_relative_error,mean_relative_error,...
```

批量误差脚本从该行提取数据，不依赖其他中文或调试输出。

---

## 11. 当前 42-case 测试集合

case 清单：

```text
tools/spmm_benchmark_cases.json
```

构成：

```text
28 个方阵：
  size = 64, 256, 512, 1024, 2048, 4096, 8192
  sparsity = 90, 95, 98, 99

14 个长方形/特殊 case：
  7 种 shape
  sparsity = 95, 98
```

长方形/特殊 shape：

```text
512 × 3136 × 512
768 × 1024 × 3072
1024 × 2048 × 4096
2048 × 128 × 8192
3072 × 1024 × 768
4096 × 2048 × 1024
4448 × 3333 × 5555
```

---

## 12. 代表性性能数据

以下数据来自 Ascend 910B 上的 msprof 测量，用于展示性能量级和变化趋势。不同 CANN、驱动、编译参数和设备状态可能影响结果；复现实验时应以本机生成的：

```text
shell/prof_time_cases/time_summary.tsv
```

为准。

### 12.1 当前 case 清单中的代表性结果

| case | shape | sparsity | avg_ms | effective TFLOPS | dense-equivalent TFLOPS | tiling |
|---|---:|---:|---:|---:|---:|---|
| `bench_sq_m4096_n4096_k4096_s95_d16` | 4096³ | 95 | 0.754697 | 9.105574 | 182.111435 | AIC8 / K256 |
| `bench_stress_m8192_n8192_k8192_s95_d16` | 8192³ | 95 | 6.391463 | 8.601408 | 172.028161 | AIC4 / K512 |
| `bench_sq_m4096_n4096_k4096_s90_d16` | 4096³ | 90 | 1.681949 | 8.171412 | 81.714103 | AIC4 / K512 |
| `bench_special_m4448_n3333_k5555_s95_d16` | 4448×3333×5555 | 95 | 1.201090 | 6.856597 | 137.131934 | AIC4 / K512 |

### 12.2 95% 稀疏度方阵趋势

| size | avg_ms | effective TFLOPS | dense-equivalent TFLOPS |
|---:|---:|---:|---:|
| 256 | 0.010706 | 0.156718 | 3.134171 |
| 512 | 0.016274 | 0.824725 | 16.494744 |
| 1024 | 0.047478 | 2.261565 | 45.231131 |
| 2048 | 0.152248 | 5.642062 | 112.841346 |
| 4096 | 0.754697 | 9.105574 | 182.111435 |
| 8192 | 6.391463 | 8.601408 | 172.028161 |

小规模受固定启动和流水开销影响较大；规模增大后，Cube 利用率提高。8192 case 的绝对时间继续增加，同时受到 workspace、访存和 tiling 选择影响。

### 12.3 4096³ 稀疏度趋势

| sparsity | avg_ms | effective TFLOPS | dense-equivalent TFLOPS | tiling |
|---:|---:|---:|---:|---|
| 90 | 1.681949 | 8.171412 | 81.714103 | AIC4 / K512 |
| 95 | 0.754697 | 9.105574 | 182.111435 | AIC8 / K256 |
| 98 | 0.475549 | 5.780217 | 289.011129 | AIC8 / K256 |
| 99 | 0.372081 | 3.693788 | 369.379123 | AIC8 / K256 |

dense-equivalent TFLOPS 随稀疏度提高而增加；effective TFLOPS 在极高稀疏度下降，是因为真实计算量减少后固定开销占比上升。

### 12.4 长方形与特殊规模

| case | shape | sparsity | avg_ms | effective TFLOPS | dense-equivalent TFLOPS |
|---|---:|---:|---:|---:|---:|
| `bench_rect_tfdown_m1024_n2048_k4096_s95_d16` | 1024×2048×4096 | 95 | 0.130236 | 6.595662 | 131.913366 |
| `bench_rect_bert_down_m768_n1024_k3072_s95_d16` | 768×1024×3072 | 95 | 0.055801 | 4.329534 | 86.590531 |
| `bench_rect_tfup_m4096_n2048_k1024_s95_d16` | 4096×2048×1024 | 95 | 0.226741 | 3.788431 | 75.768693 |
| `bench_rect_rnn_m2048_n128_k8192_s95_d16` | 2048×128×8192 | 95 | 0.120701 | 1.779177 | 35.583527 |
| `bench_special_m4448_n3333_k5555_s95_d16` | 4448×3333×5555 | 95 | 1.201090 | 6.856597 | 137.131934 |

N 很小的 RNN 形状难以充分展开 AIC N batch，因此性能显著低于大 N case。

---

## 13. 全部脚本参数与作用

### 13.1 `shell/run.sh`

```bash
./run.sh <M> <N> <K> [sparsity] [d] [mode] [device_id] [rebuild]
```

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `M` | 必填 | A/C 行数 |
| `N` | 必填 | B/C 列数 |
| `K` | 必填 | A 列数/B 行数 |
| `sparsity` | 85 | A 稀疏度百分比 |
| `d` | 16 | 竖直向量块行数，要求 `M % d == 0` |
| `mode` | verify | `gen`、`verify` 或 `prof` |
| `device_id` | 0 | Ascend device ID |
| `rebuild` | 1 | 1：编译；0：复用 build |

环境变量：

| 变量 | 作用 |
|---|---|
| `SPMM_FORCE_REGEN=1` | 强制重生成临时数据 |
| `SPMM_SKIP_DATA_GEN=1` | 跳过数据准备，直接信任 `data/` |
| `SPMM_FULL_DATA_CASE=<name>` | 从 `datasets_full/<name>` 切换数据 |
| `SPMM_VERIFY_LEVEL=0/1/2` | 覆盖验证等级；2 输出详细 debug |
| `KERNEL_CFLAGS` | 额外 kernel 编译参数 |
| `HOST_CFLAGS` | 额外 host 编译参数 |

### 13.2 三个批量入口的共同位置参数

```bash
./test_time.sh   <cases_json> [device_id] [rebuild] [case_name ...]
./test_memory.sh <cases_json> [device_id] [rebuild] [case_name ...]
./test_error.sh  <cases_json> [device_id] [rebuild] [case_name ...]
```

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `cases_json` | 必填 | 顶层含 `cases` 数组或直接为数组的 JSON |
| `device_id` | 0 | Ascend device ID |
| `rebuild` | `SPMM_REBUILD`，否则 1 | 1：整批前编译一次；0：复用 build |
| `case_name ...` | 空 | 精确 case 名过滤；为空时运行全部 |

共同环境变量：

| 变量 | 作用 |
|---|---|
| `SPMM_REBUILD=0/1` | 未显式提供 rebuild 时的默认值 |
| `KERNEL_CFLAGS` | 批量编译时传给 make |
| `HOST_CFLAGS` | 批量编译时传给 make |
| `ASCEND_HOME_PATH` | Ascend Toolkit 路径 |
| `LD_LIBRARY_PATH` | Ascend runtime/driver 动态库路径 |

`batch_common.sh` 是共享内部库，负责参数解析、编译、dataset 合同校验与数据切换，不能直接执行。

### 13.3 `shell/test_time.sh`

环境变量：

| 变量 | 默认值 | 作用 |
|---|---:|---|
| `SPMM_TIME_DATASET_ROOT` | `datasets_full` | full dataset 根目录 |
| `SPMM_TIME_PROF_ROOT` | `shell/prof_time_cases` | 时间结果目录 |
| `SPMM_TIME_KEEP_OLD` | 0 | 1：保留旧结果目录 |
| `SPMM_TIME_GEN_MISSING` | 0 | 1：缺失/旧数据自动生成或重生成 |
| `SPMM_TIME_WARMUP` | prof.py 默认 1 | 跳过的 warmup kernel 行数 |
| `SPMM_TIME_RUNS` | prof.py 默认 20 | 平均的 measured kernel 行数 |

### 13.4 `shell/test_memory.sh`

环境变量：

| 变量 | 默认值 | 作用 |
|---|---:|---|
| `SPMM_MEMORY_DATASET_ROOT` | `datasets_full` | full dataset 根目录 |
| `SPMM_MEMORY_PROF_ROOT` | `shell/prof_memory_cases` | 内存结果目录 |
| `SPMM_MEMORY_KEEP_OLD` | 0 | 1：保留旧 profiler 目录 |
| `SPMM_MEMORY_GEN_MISSING` | 0 | 1：自动生成缺失/旧 full dataset |
| `SPMM_MEMORY_HOLD_MS` | 300 | kernel 完成后保持 Device 内存存活时长 |
| `SPMM_MEMORY_FREQ` | 100 | APP HBM 采样频率，范围 1~100 Hz |
| `SPMM_MEMORY_MIN_SAMPLES` | 3 | APP HBM 最少有效样本数 |
| `SPMM_MEMORY_VEC_LENGTH` | 16 | 静态 GM 计算使用的向量长度 |
| `SPMM_MEMORY_B_PACK_N_BATCH` | 64 | workspace 静态计算的 pack batch 数 |
| `SPMM_MEMORY_PIPE_DEPTH` | 2 | workspace 双缓冲深度 |

### 13.5 `shell/test_error.sh`

环境变量：

| 变量 | 默认值 | 作用 |
|---|---:|---|
| `SPMM_ERROR_DATASET_ROOT` | `datasets_error` | 三套误差数据根目录 |
| `SPMM_ERROR_OUTPUT_ROOT` | `shell/error_test_results` | 误差 CSV/日志目录 |
| `SPMM_ERROR_DATASET_IDS` | `1 2 3` | 要测试的数据集编号 |
| `SPMM_ERROR_DENOM_FLOOR` | 0.1 | 相对误差分母下限 |
| `SPMM_ERROR_RESTART` | 0 | 1：备份旧 CSV 并重新开始 |

### 13.6 `shell/spmm_gen_data.py`

```bash
python3 spmm_gen_data.py <M> <N> <K> [sparsity] [d] [dtype]
```

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `M N K` | 必填 | 矩阵尺寸 |
| `sparsity` | 85 | A 稀疏度 |
| `d` | 16 | 向量块维度 |
| `dtype` | fp16 | A/B 文件类型；正常运行应使用 fp16 |

无论 A/B dtype 如何，C reference 始终保存为 FP32。

### 13.7 `tools/generate_full_datasets.py`

常规批量模式：

```bash
python3 tools/generate_full_datasets.py \
  [--cases JSON] [--out DIR] [--only CASE ...] [--force] [--base-seed N]
```

自定义单 case：

```bash
python3 tools/generate_full_datasets.py \
  --name NAME --m M --n N --k K --sparsity S --d D \
  [--source-hint TEXT] [--out DIR] [--force] [--base-seed N]
```

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--cases` | `tools/spmm_benchmark_cases.json` | case 列表 |
| `--out` | `datasets_full` | 输出根目录 |
| `--only` | 空 | 仅生成指定 case |
| `--force` | false | 删除并重生成旧/不兼容数据 |
| `--base-seed` | 20260714 | 可复现随机种子基值 |
| `--name` | 空 | 自定义 case 名 |
| `--m --n --k` | 空 | 自定义尺寸 |
| `--sparsity` | 空 | 自定义稀疏度 |
| `--d` | 空 | 自定义向量块维度 |
| `--source-hint` | 空 | manifest 描述 |

### 13.8 `tools/generate_error_datasets.py`

```bash
python3 tools/generate_error_datasets.py \
  [--cases JSON] [--out DIR] [--replicas N] [--base-seed N] \
  [--only CASE ...] [--force] [--dry-run] [--chunk-mib N]
```

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--cases` | `tools/spmm_benchmark_cases.json` | case 列表 |
| `--out` | `datasets_error` | 输出根目录 |
| `--replicas` | 3 | 每个 case 的独立数据份数 |
| `--base-seed` | 20260714 | seed 基值 |
| `--only` | 空 | 仅生成指定 case |
| `--force` | false | 强制重生成 |
| `--dry-run` | false | 只显示数量和空间估算 |
| `--chunk-mib` | 64 | 生成 B 时临时 FP32 chunk 上限 |

### 13.9 `tools/use_full_dataset.py`

```bash
python3 tools/use_full_dataset.py <case> \
  [--datasets DATASET_ROOT] \
  [--target TARGET_DIR]
```

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `case` | 必填 | dataset case 目录名 |
| `--datasets` | `datasets_full` | 源根目录 |
| `--target` | `data` | 目标运行目录 |

目标目录会先被删除，再完整复制源 case。

### 13.10 `shell/prof.py`

```bash
python3 prof.py M N K sparsity [options]
```

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `M N K sparsity` | 必填 | 计算 TFLOPS 所需的 case 信息 |
| `--prof-dir` | `prof` | 搜索 task_time CSV 的目录 |
| `--csv` | 空 | 显式指定 task_time CSV |
| `--kernel-name` | `spmm_kernel` | kernel 名或前缀 |
| `--exact-kernel-name` | false | 要求 kernel 名完全匹配 |
| `--preferred-kernel-type` | `MIX_AIC` | 优先选取的 kernel_type |
| `--warmup` | 1 | 跳过的行数 |
| `--runs` | 20 | 平均行数 |
| `--strict` | false | 行数不足时直接失败 |
| `--header` | false | 输出表头 |
| `--precision` | 6 | 数值小数位 |
| `--a-data` | 项目 `data/vector_csr/A_data.bin` | 推导实际 nnz |
| `--a-meta` | 同目录 meta | 识别 FP16/FP32 元素宽度 |

### 13.11 `tools/spmm_msprof_memory.py`

子命令：

```text
input       计算输入二进制占用
requested   计算显式 aclrtMalloc 请求量
msprof      提取 APP HBM 峰值
report      合并三类结果为 JSON
```

共同/主要参数：

| 参数 | 作用 |
|---|---|
| `--dataset-dir` | case 数据目录 |
| `--M --N --K --d` | case 尺寸与块维度 |
| `--vec-length` | vector length |
| `--b-pack-n-batch` | workspace pack 配置 |
| `--pipe-depth` | workspace 缓冲深度 |
| `--prof-dir` | msprof 输出目录 |
| `--device-id` | 设备编号过滤 |
| `--min-samples` | 最少 APP HBM 样本 |
| `--precision` | 输出精度 |
| `--json` | 输出 JSON |
| `--case-name` | report case 名 |
| `--sparsity` | report 稀疏度 |

### 13.12 `tools/run_error_tests.py`

该脚本通常由 `test_error.sh` 调用，也可直接执行：

```bash
python3 tools/run_error_tests.py \
  [--cases JSON] [--datasets DIR] [--output DIR] \
  [--executable FILE] [--device ID] \
  [--dataset-ids ID ...] [--only CASE ...] \
  [--denominator-floor X] [--restart]
```

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--cases` | benchmark JSON | case 列表 |
| `--datasets` | `datasets_error` | 三套数据根目录 |
| `--output` | `shell/error_test_results` | 输出目录 |
| `--executable` | `shell/build/spmm` | 已编译程序 |
| `--device` | 0 | device ID |
| `--dataset-ids` | 1 2 3 | 运行的数据集编号 |
| `--only` | 空 | case 过滤 |
| `--denominator-floor` | 0.1 | 相对误差分母下限 |
| `--restart` | false | 备份旧 CSV 后重新开始 |


### 引用我们的工作请联系：liusong@xjtu.edu.cn
