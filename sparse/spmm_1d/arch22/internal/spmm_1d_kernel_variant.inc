using namespace fp16;

#ifndef SPMM_B_PACK_N_BATCH
#define SPMM_B_PACK_N_BATCH 64
#endif

#ifndef SPMM_AIC_N_BATCH
#define SPMM_AIC_N_BATCH 8
#endif

#ifndef SPMM_B_PACK_PIPE_DEPTH
#define SPMM_B_PACK_PIPE_DEPTH 2
#endif

#ifndef SPMM_B_PACK_SUB_TILE
#define SPMM_B_PACK_SUB_TILE 16
#define SPMM_B_PACK_SUB_TILE_WAS_DEFAULT 1
#endif

#ifndef SPMM_SPARSE_K_TILE
#define SPMM_SPARSE_K_TILE 256
#endif

#ifndef SPMM_ENABLE_AIV_PANEL_PIPELINE
#define SPMM_ENABLE_AIV_PANEL_PIPELINE 0
#endif

#ifndef SPMM_DIRECT_B_GATHER_AIC
#define SPMM_DIRECT_B_GATHER_AIC 0
#endif

#ifndef SPMM_ENABLE_L0C_PIPELINE
#define SPMM_ENABLE_L0C_PIPELINE 0
#endif

static_assert(
    SPMM_ENABLE_AIV_PANEL_PIPELINE == 0 ||
    SPMM_ENABLE_AIV_PANEL_PIPELINE == 1,
    "SPMM_ENABLE_AIV_PANEL_PIPELINE must be 0 or 1");

static_assert(
    SPMM_DIRECT_B_GATHER_AIC == 0 ||
    SPMM_DIRECT_B_GATHER_AIC == 1,
    "SPMM_DIRECT_B_GATHER_AIC must be 0 or 1");

static_assert(
    SPMM_ENABLE_L0C_PIPELINE == 0 ||
    SPMM_ENABLE_L0C_PIPELINE == 1,
    "SPMM_ENABLE_L0C_PIPELINE must be 0 or 1");

static_assert(
    !(SPMM_ENABLE_AIV_PANEL_PIPELINE && SPMM_DIRECT_B_GATHER_AIC),
    "AIV panel pipeline and direct AIC gather are mutually exclusive");

constexpr int64_t BLOCK_SIZE = 16;
constexpr int64_t VECTOR_LEN = 16;

/*
 * Cube computes C_block^T = B_selected^T * A_block^T.
 * B-pack workspace is row-major:
 *   B_pack[i * B_PACK_BATCH_COLS + j] = B[col_i, n_base + j].
 * AIC interprets the stride as B_selected^T and loads A_block^T into L0B.
 */
constexpr int32_t SPARSE_K_TILE = SPMM_SPARSE_K_TILE;
constexpr int32_t B_PACK_SUB_TILE = SPMM_B_PACK_SUB_TILE;
/* Compile-time tiling:
 * B_PACK_N_BATCH controls the AIV pack width in 16-column blocks, while
 * AIC_N_BATCH controls the AIC compute width. Partial B-pack batches are
 * packed as one grouped panel instead of falling back to per-16-column
 * packing. The ready/ack protocol remains B-pack-batch based, and AIC may
 * consume one or more compute batches from each ready workspace slot.
 */
constexpr int32_t B_PACK_N_BATCH = SPMM_B_PACK_N_BATCH;  // AIV pack super-batch, in 16-column n_blocks
constexpr int32_t AIC_N_BATCH = SPMM_AIC_N_BATCH;      // AIC compute batch, in 16-column n_blocks
constexpr int32_t B_PACK_PIPE_DEPTH = SPMM_B_PACK_PIPE_DEPTH;  // GM workspace ring slots
static_assert(B_PACK_N_BATCH > 0, "SPMM_B_PACK_N_BATCH must be positive");
static_assert(AIC_N_BATCH > 0, "SPMM_AIC_N_BATCH must be positive");
static_assert(B_PACK_PIPE_DEPTH > 0 && B_PACK_PIPE_DEPTH <= 8,
              "SPMM_B_PACK_PIPE_DEPTH must be in [1, 8]");
static_assert(B_PACK_SUB_TILE > 0 && B_PACK_SUB_TILE % BLOCK_SIZE == 0,
              "SPMM_B_PACK_SUB_TILE must be a positive multiple of 16");
static_assert(B_PACK_SUB_TILE <= 32,
              "SPMM_B_PACK_SUB_TILE must not exceed 32 rows");
static_assert(B_PACK_N_BATCH >= AIC_N_BATCH,
              "SPMM_B_PACK_N_BATCH must be >= SPMM_AIC_N_BATCH");
static_assert(B_PACK_N_BATCH % AIC_N_BATCH == 0,
              "SPMM_B_PACK_N_BATCH must be divisible by SPMM_AIC_N_BATCH");
constexpr int32_t B_PACK_BATCH_COLS = B_PACK_N_BATCH * BLOCK_SIZE;
constexpr int32_t AIC_BATCH_COLS = AIC_N_BATCH * BLOCK_SIZE;
constexpr int32_t L0A_CAPACITY_HALF_ELEMS =
    64 * 1024 / sizeof(__fp16);
constexpr int32_t L0B_CAPACITY_HALF_ELEMS =
    64 * 1024 / sizeof(__fp16);
constexpr int32_t L1_A_REGION_HALF_ELEMS =
    64 * 1024 / sizeof(__fp16);
constexpr int32_t L0C_CAPACITY_FLOAT_ELEMS =
    64 * 1024 / sizeof(float);
constexpr int32_t L0C_TILE_FLOAT_ELEMS =
    AIC_BATCH_COLS * VECTOR_LEN;
// Limit the AIV double-panel workspace to 128 KiB.
constexpr int32_t AIV_DOUBLE_PANEL_MAX_FP16_ELEMS = 64 * 1024;
static_assert(
    !SPMM_ENABLE_AIV_PANEL_PIPELINE ||
    2 * B_PACK_SUB_TILE * B_PACK_BATCH_COLS <=
        AIV_DOUBLE_PANEL_MAX_FP16_ELEMS,
    "AIV panel double buffer exceeds 128 KiB");
static_assert(SPARSE_K_TILE > 0 && SPARSE_K_TILE % BLOCK_SIZE == 0,
              "SPMM_SPARSE_K_TILE must be a positive multiple of 16");
static_assert(AIC_BATCH_COLS * SPARSE_K_TILE <= L0A_CAPACITY_HALF_ELEMS,
              "AIC N batch x sparse K tile exceeds the 64KB L0A capacity");
static_assert(AIC_BATCH_COLS * SPARSE_K_TILE <= L1_A_REGION_HALF_ELEMS,
              "AIC N batch x sparse K tile overlaps the L1_B partition");
static_assert(
    !SPMM_ENABLE_L0C_PIPELINE ||
    2 * L0C_TILE_FLOAT_ELEMS <= L0C_CAPACITY_FLOAT_ELEMS,
    "two output tiles exceed the 64KB L0C capacity");
constexpr int32_t SYNC_B_PACK_READY_BASE = 0;
constexpr int32_t SYNC_B_PACK_ACK_BASE = 8;

__aicore__ __inline__ int32_t ceil_div_16_i32(int32_t x)
{
    return (x + 15) / 16;
}

__aicore__ __inline__ int32_t b_pack_ready_flag(int64_t task_seq)
{
    return SYNC_B_PACK_READY_BASE +
        (int32_t)(task_seq % B_PACK_PIPE_DEPTH);
}

__aicore__ __inline__ int32_t b_pack_ack_flag(int64_t task_seq)
{
    return SYNC_B_PACK_ACK_BASE +
        (int32_t)(task_seq % B_PACK_PIPE_DEPTH);
}

#if !SPMM_DIRECT_B_GATHER_AIC
__aicore__ __inline__ void copy_b_pack_row_major_to_l1(
    __cbuf__ __fp16 *L1_A,
    __gm__ __fp16 *B_pack_tile,
    int32_t source_stride,
    int32_t k_tile_round,
    int32_t k_tile_actual,
    int32_t n_actual)
{
    int32_t n_round = ceil_div_16_i32(n_actual) * 16;

    /*
     * Row-major workspace:
     *   B_pack_tile[i * source_stride + j] = B[col_i, n_base + j]
     *
     * Viewed as a column-major matrix, each sparse vector i is one column
     * of an n_actual x k_tile_actual left matrix. This avoids AIV-side
     * vtranspose; the transpose is represented by the source stride.
     */
    spmm_matrix_gm2cbuf_ND2nZ(
        L1_A,
        B_pack_tile,
        n_round,
        k_tile_round,
        n_actual,
        k_tile_actual,
        source_stride
    );
}
#endif

#if SPMM_DIRECT_B_GATHER_AIC
/*
 * Direct sparse B gather for very light rows.
 *
 * Each selected B row is copied straight from its original GM location into
 * the nZ L1 layout consumed by load_cbuf_to_ca. This bypasses the AIV UB
 * gather, the GM workspace write, and the AIC workspace read.
 *
 * The destination expression mirrors the large-stride fallback in
 * spmm_matrix_gm2cbuf_ND2nZ: sparse vector i is one logical column of the
 * n_actual x k_tile_actual left matrix.
 */
__aicore__ __inline__ void copy_b_selected_direct_to_l1(
    __cbuf__ __fp16 *L1_A,
    __gm__ __fp16 *B,
    __gm__ int *row_cols,
    int32_t vec_base,
    int32_t K,
    int32_t N,
    int32_t n_base,
    int32_t k_tile_round,
    int32_t k_tile_actual,
    int32_t n_actual)
{
    for (int32_t i = 0; i < k_tile_actual; ++i) {
        int32_t col = row_cols[vec_base + i];
        if (col < 0 || col >= K) {
            continue;
        }

        __gm__ __fp16 *row_src =
            B + (int64_t)col * (int64_t)N + (int64_t)n_base;

        copy_gm_to_cbuf_multi_nd2nz_b16(
            L1_A + (int64_t)i * CUBE_K0,
            row_src,
            static_cast<uint8_t>(0),
            static_cast<uint16_t>(1),
            static_cast<uint16_t>(1),
            static_cast<uint16_t>(n_actual),
            static_cast<uint16_t>(0),
            static_cast<uint16_t>(0),
            static_cast<uint16_t>(k_tile_round),
            static_cast<uint16_t>(0),
            static_cast<uint16_t>(0)
        );
    }
}
#endif

#if __DAV_C220_CUBE__
__aicore__ __inline__ void run_aic(
    int M,
    int N,
    int K,
    int vec_length,
    __gm__ __fp16 *values,
    __gm__ int *col_indices,
    __gm__ int *row_offsets,
    __gm__ __fp16 *B,
    __gm__ float *C,
    __gm__ void *ffts_addr,
    __gm__ __fp16 *workspace1,
    int64_t b_pack_slot_stride_elems,
    int64_t total_b_pack_elems,
    int64_t max_vectors_per_row,
    int64_t num_n_blocks,
    int64_t ldc
)
{
    (void)total_b_pack_elems;

    set_ffts_base_addr((uint64_t)ffts_addr);

    set_padding(0);
    set_atomic_none();
    set_nd_para(0x1);

    int32_t core_id = get_block_idx();
    int32_t core_cnt = get_block_num();

    /* L1_A stages B_selected^T; L1_B stages A_block^T. */
    __cbuf__ __fp16 *L1_A = (__cbuf__ __fp16 *)(uintptr_t)0;
    __cbuf__ __fp16 *L1_B = (__cbuf__ __fp16 *)(uintptr_t)(64 * 1024);

    __ca__ __fp16 *L0A = (__ca__ __fp16 *)(uintptr_t)0;
    __cb__ __fp16 *L0B = (__cb__ __fp16 *)(uintptr_t)0;
    __cc__ float  *L0C = (__cc__ float  *)(uintptr_t)0;

    /*
     * workspace1 is a per-core GM ring from AIV to AIC.
     * The host allocates B_PACK_PIPE_DEPTH fixed-size slots for each active core:
     *
     *   slot_stride = max_row_k_round * B_PACK_BATCH_COLS
     *   core_base   = core_id * B_PACK_PIPE_DEPTH * slot_stride
     *   slot        = task_seq % B_PACK_PIPE_DEPTH
     *   memory      = core_base + slot * slot_stride
     *
     * Each slot stores a row-major B pack:
     *   B_pack[i * B_PACK_BATCH_COLS + j] = B[col_i, n_base + j]
     *
     * task_seq increases monotonically across row blocks on each core. Before
     * reusing a slot, AIV waits for the acknowledgement of
     * task_seq - B_PACK_PIPE_DEPTH, avoiding a pipeline drain after each row block.
     */
    __gm__ __fp16 *B_pack = workspace1;
    int64_t b_pack_core_stride_elems =
        (int64_t)B_PACK_PIPE_DEPTH * b_pack_slot_stride_elems;
    __gm__ __fp16 *core_B_pack =
        B_pack + (int64_t)core_id * b_pack_core_stride_elems;

    int64_t num_row_blocks_i64 = ((int64_t)M + vec_length - 1) / vec_length;
    int32_t num_n_blocks_i32 = (int32_t)num_n_blocks;

    int64_t row_pack_task_base = 0;
    /*
     * Cross-iteration resource-release events.
     *
     * l1_release_pending:
     *   MTE1 has finished consuming the current L1_A/L1_B contents before
     *   MTE2 is allowed to overwrite either staging region.
     *
     * l0_release_pending:
     *   PIPE_M has finished reading L0A/L0B before MTE1 is allowed to load
     *   the next tile into the same L0 addresses.
     *
     * Keeping these events pending across N tiles and row blocks allows the
     * next GM->L1 transfer to overlap the previous MAD/Fixpipe while still
     * protecting every reused buffer.
     */
    bool l1_release_pending = false;
    bool l0_release_pending = false;
#if SPMM_ENABLE_L0C_PIPELINE
    /*
     * Two L0C halves are alternated by N batch. PIPE_FIX releases each half
     * independently, allowing MAD for batch p+1 to overlap Fixpipe for p.
     */
    bool l0c_fix_pending0 = false;
    bool l0c_fix_pending1 = false;
#endif

    for (int64_t m_block_idx = core_id;
         m_block_idx < num_row_blocks_i64;
         m_block_idx += core_cnt) {

        int32_t row_block = (int32_t)m_block_idx;

        int32_t start_vec = row_offsets[row_block];
        int32_t end_vec = row_offsets[row_block + 1];
        int32_t num_vectors = end_vec - start_vec;

        if (start_vec < 0 || end_vec < start_vec) {
            continue;
        }

        if (num_vectors == 0) {
            continue;
        }

        if (num_vectors > (int32_t)max_vectors_per_row) {
            continue;
        }

        int32_t total_k_fracs = ceil_div_16_i32(num_vectors);
        int32_t row_k_round = total_k_fracs * 16;
        __gm__ __fp16 *A_src = values + start_vec * VECTOR_LEN;
        __gm__ int *row_cols = col_indices + start_vec;

        /* Keep the complete A row block in L0B whenever it fits. */
        bool resident_a_fast_path =
            (num_vectors > 0) &&
            (total_k_fracs > 0) &&
            (total_k_fracs <= 255) &&
            ((int64_t)row_k_round * VECTOR_LEN <=
             (int64_t)L0B_CAPACITY_HALF_ELEMS);

        bool single_k_tile_fast_path =
            resident_a_fast_path &&
            (num_vectors <= SPARSE_K_TILE);

        if (resident_a_fast_path) {
            if (l1_release_pending) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                l1_release_pending = false;
            }

            spmm_matrix_gm2cbuf_ND2nN(
                L1_B,
                A_src,
                VECTOR_LEN,
                row_k_round,
                VECTOR_LEN,
                num_vectors,
                VECTOR_LEN
            );

            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

            if (l0_release_pending) {
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                l0_release_pending = false;
            }

            load_cbuf_to_cb(
                L0B,
                L1_B,
                0,
                (uint8_t)total_k_fracs,
                1,
                0,
                0,
                true,
                inc
            );

            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
            l1_release_pending = true;
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        }
        /*
         * Fast-path one-stage B look-ahead.
         *
         * After MTE1 has moved the current B tile from L1_A to L0A, L1_A is
         * no longer read by the current MAD.  The same L1 region can therefore
         * receive the next AIC N batch while PIPE_M computes the current batch
         * and PIPE_FIX writes it back.  Prefetch is kept inside one ready
         * B-pack task so it never needs to wait for a future ready flag in
         * front of the current MAD.
         */
        bool b_l1_prefetch_pending = false;

        for (int32_t n_block_idx = 0;
             n_block_idx < num_n_blocks_i32;
             n_block_idx += AIC_N_BATCH) {

            int32_t n_base = n_block_idx * BLOCK_SIZE;

            int32_t batch_n_actual = N - n_base;
            int32_t max_batch_n = AIC_N_BATCH * BLOCK_SIZE;
            if (batch_n_actual > max_batch_n) {
                batch_n_actual = max_batch_n;
            }
            int32_t batch_n_fracs = ceil_div_16_i32(batch_n_actual);
            int32_t n_batch_idx = n_block_idx / B_PACK_N_BATCH;
            int64_t pack_task_seq =
                row_pack_task_base + (int64_t)n_batch_idx;
            int32_t pack_n_block_base = n_batch_idx * B_PACK_N_BATCH;
            int32_t local_n_block = n_block_idx - pack_n_block_base;
            bool first_compute_in_pack = (local_n_block == 0);
            bool last_compute_in_pack =
                (n_block_idx + AIC_N_BATCH >= num_n_blocks_i32) ||
                (local_n_block + AIC_N_BATCH >= B_PACK_N_BATCH);

            if (batch_n_actual <= 0 || batch_n_actual > max_batch_n) {
                continue;
            }

            if (first_compute_in_pack) {
#if !SPMM_DIRECT_B_GATHER_AIC
                wait_flag_dev(b_pack_ready_flag(pack_task_seq));
#endif
            }

            if (single_k_tile_fast_path) {
                int32_t k_tile_actual = num_vectors;
                int32_t k_tile_round = row_k_round;
                int32_t k_tile_fracs = total_k_fracs;

                int32_t pipe_slot =
                    (int32_t)(pack_task_seq % B_PACK_PIPE_DEPTH);
                __gm__ __fp16 *B_contig =
                    core_B_pack +
                    (int64_t)pipe_slot * b_pack_slot_stride_elems +
                    (int64_t)local_n_block * BLOCK_SIZE;

                if (b_l1_prefetch_pending) {
                    /*
                     * The preceding N iteration already queued this GM->L1
                     * transfer and its MTE2->MTE1 ready event.
                     */
                    b_l1_prefetch_pending = false;
                } else {
                    if (l1_release_pending) {
                        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                        l1_release_pending = false;
                    }

#if SPMM_DIRECT_B_GATHER_AIC
                    copy_b_selected_direct_to_l1(
                        L1_A,
                        B,
                        row_cols,
                        0,
                        K,
                        N,
                        n_base,
                        k_tile_round,
                        k_tile_actual,
                        batch_n_actual
                    );
#else
                    copy_b_pack_row_major_to_l1(
                        L1_A,
                        B_contig,
                        B_PACK_BATCH_COLS,
                        k_tile_round,
                        k_tile_actual,
                        batch_n_actual
                    );

                    /*
                     * Early ACK remains valid in the L0B-resident fast path:
                     * after this MTE2 B_pack read completes, this n-batch no
                     * longer touches the GM workspace slot.
                     */
                    if (last_compute_in_pack) {
                        ffts_cross_core_sync(
                            PIPE_MTE2,
                            GET_FFST_MSG(2, b_pack_ack_flag(pack_task_seq)));
                    }
#endif

                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
                }
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

                if (l0_release_pending) {
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    l0_release_pending = false;
                }
                for (int32_t batch_n_frac = 0;
                     batch_n_frac < batch_n_fracs;
                     ++batch_n_frac) {
                    load_cbuf_to_ca(
                        L0A + CUBE_MATRIX_SIZE * k_tile_fracs * batch_n_frac,
                        L1_A,
                        (uint16_t)(batch_n_frac * k_tile_fracs),
                        (uint8_t)k_tile_fracs,
                        1,
                        0,
                        0,
                        true,
                        inc
                    );
                }

                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                l1_release_pending = true;

                /*
                 * A_block^T remains resident in L0B for the current row block.
                 * Each N batch only loads the next B_selected^T tile into L0A.
                 */
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

                __cc__ float *L0C_tile = L0C;
#if SPMM_ENABLE_L0C_PIPELINE
                int32_t l0c_slot =
                    (n_block_idx / AIC_N_BATCH) & 1;
                if (l0c_slot == 0) {
                    if (l0c_fix_pending0) {
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                        l0c_fix_pending0 = false;
                    }
                } else {
                    if (l0c_fix_pending1) {
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                        l0c_fix_pending1 = false;
                    }
                    L0C_tile = L0C + L0C_TILE_FLOAT_ELEMS;
                }
#endif
                mad(
                    L0C_tile,
                    L0A,
                    L0B,
                    (uint16_t)batch_n_actual,
                    (uint16_t)k_tile_actual,
                    (uint16_t)VECTOR_LEN,
                    0,
                    1,
                    0,
                    false,
                    false,
                    false,
                    true
                );

                /*
                 * Explicit look-ahead for the next AIC N batch in the same
                 * ready B-pack slot.  MAD has already been issued to PIPE_M.
                 * MTE2 waits only until MTE1 releases the shared L1_A region;
                 * it never waits for MAD or Fixpipe, so the next GM->L1 copy
                 * runs in parallel with the current compute/writeback chain.
                 */
                int32_t next_n_block_idx =
                    n_block_idx + AIC_N_BATCH;
                bool has_next_compute =
                    next_n_block_idx < num_n_blocks_i32;
                bool may_prefetch_next =
#if SPMM_DIRECT_B_GATHER_AIC
                    has_next_compute;
#else
                    !last_compute_in_pack;
#endif
                if (may_prefetch_next) {
                    int32_t next_n_base =
                        next_n_block_idx * BLOCK_SIZE;
                    int32_t next_batch_n_actual = N - next_n_base;
                    if (next_batch_n_actual > max_batch_n) {
                        next_batch_n_actual = max_batch_n;
                    }

                    int32_t next_local_n_block =
                        local_n_block + AIC_N_BATCH;
                    __gm__ __fp16 *next_B_contig =
                        core_B_pack +
                        (int64_t)pipe_slot * b_pack_slot_stride_elems +
                        (int64_t)next_local_n_block * BLOCK_SIZE;

                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                    l1_release_pending = false;

#if SPMM_DIRECT_B_GATHER_AIC
                    copy_b_selected_direct_to_l1(
                        L1_A,
                        B,
                        row_cols,
                        0,
                        K,
                        N,
                        next_n_base,
                        k_tile_round,
                        k_tile_actual,
                        next_batch_n_actual
                    );
#else
                    copy_b_pack_row_major_to_l1(
                        L1_A,
                        next_B_contig,
                        B_PACK_BATCH_COLS,
                        k_tile_round,
                        k_tile_actual,
                        next_batch_n_actual
                    );

                    bool next_is_last_compute_in_pack =
                        (next_n_block_idx + AIC_N_BATCH >=
                            num_n_blocks_i32) ||
                        (next_local_n_block + AIC_N_BATCH >=
                            B_PACK_N_BATCH);
                    if (next_is_last_compute_in_pack) {
                        ffts_cross_core_sync(
                            PIPE_MTE2,
                            GET_FFST_MSG(
                                2,
                                b_pack_ack_flag(pack_task_seq)));
                    }
#endif

                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
                    b_l1_prefetch_pending = true;
                }

                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                l0_release_pending = true;
#if SPMM_ENABLE_L0C_PIPELINE
                if (l0c_slot == 0) {
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                } else {
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                }
#else
                set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
#endif
                int64_t c_offset =
                    m_block_idx * VECTOR_LEN +
                    (int64_t)n_base * ldc;

                copy_matrix_cc_to_gm(
                    C + c_offset,
                    L0C_tile,
                    0,
                    VECTOR_LEN,
                    (uint16_t)batch_n_actual,
                    (uint32_t)ldc,
                    VECTOR_LEN,
                    0,
                    0,
                    0,
                    false,
                    true
                );

#if SPMM_ENABLE_L0C_PIPELINE
                if (l0c_slot == 0) {
                    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    l0c_fix_pending0 = true;
                } else {
                    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                    l0c_fix_pending1 = true;
                }
#else
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
#endif
                continue;
            }

            __cc__ float *L0C_multi_tile = L0C;
#if SPMM_ENABLE_L0C_PIPELINE
            /*
             * Multi-K rows use the same ping-pong ownership protocol as the
             * single-K fast path.  Each N tile accumulates all of its K
             * fragments into one L0C half; after the final MAD, PIPE_FIX may
             * drain that half while PIPE_M starts the next N tile in the
             * other half.
             */
            int32_t l0c_multi_slot =
                (n_block_idx / AIC_N_BATCH) & 1;
            if (l0c_multi_slot == 0) {
                if (l0c_fix_pending0) {
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    l0c_fix_pending0 = false;
                }
            } else {
                if (l0c_fix_pending1) {
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                    l0c_fix_pending1 = false;
                }
                L0C_multi_tile = L0C + L0C_TILE_FLOAT_ELEMS;
            }
#endif
            bool first_k_tile = true;

            for (int32_t vec_base = 0;
                 vec_base < num_vectors;
                 vec_base += SPARSE_K_TILE) {

                int32_t k_tile_actual = num_vectors - vec_base;
                if (k_tile_actual > SPARSE_K_TILE) {
                    k_tile_actual = SPARSE_K_TILE;
                }

                int32_t k_tile_fracs = ceil_div_16_i32(k_tile_actual);
                int32_t k_tile_round = k_tile_fracs * 16;

                if (k_tile_fracs <= 0 || k_tile_fracs > 255) {
                    continue;
                }

                bool last_k_tile =
                    (vec_base + SPARSE_K_TILE >= num_vectors);

                __gm__ __fp16 *A_tile_src =
                    A_src + (int64_t)vec_base * VECTOR_LEN;
                __cb__ __fp16 *A_l0_tile = L0B;
                if (resident_a_fast_path) {
                    A_l0_tile =
                        L0B + (int64_t)(vec_base / BLOCK_SIZE) *
                            CUBE_MATRIX_SIZE;
                }
                int32_t pipe_slot =
                    (int32_t)(pack_task_seq % B_PACK_PIPE_DEPTH);
                __gm__ __fp16 *B_contig =
                    core_B_pack +
                    (int64_t)pipe_slot * b_pack_slot_stride_elems +
                    (int64_t)vec_base * B_PACK_BATCH_COLS +
                    (int64_t)local_n_block * BLOCK_SIZE;
                if (l1_release_pending) {
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                    l1_release_pending = false;
                }

                /*
                 * L1_A stores the left operand B_selected.
                 *
                 * B_contig is row-major, with one row per sparse vector.
                 * source_stride maps it to the B_selected^T left-operand path.
                 * The original row-major B address cannot be passed directly to this path.
                 * Skipping B_contig would require an additional DN-to-NZ or UB reorganization.
                 */
#if SPMM_DIRECT_B_GATHER_AIC
                copy_b_selected_direct_to_l1(
                    L1_A,
                    B,
                    row_cols,
                    vec_base,
                    K,
                    N,
                    n_base,
                    k_tile_round,
                    k_tile_actual,
                    batch_n_actual
                );
#else
                copy_b_pack_row_major_to_l1(
                    L1_A,
                    B_contig,
                    B_PACK_BATCH_COLS,
                    k_tile_round,
                    k_tile_actual,
                    batch_n_actual
                );

                /* Release the workspace slot after its last GM->L1 read. */
                if (last_k_tile && last_compute_in_pack) {
                    ffts_cross_core_sync(
                        PIPE_MTE2,
                        GET_FFST_MSG(2, b_pack_ack_flag(pack_task_seq)));
                }
#endif

                /* Stage A per K tile only when the full row does not fit L0B. */
                if (!resident_a_fast_path) {
                    spmm_matrix_gm2cbuf_ND2nN(
                        L1_B,
                        A_tile_src,
                        VECTOR_LEN,
                        k_tile_round,
                        VECTOR_LEN,
                        k_tile_actual,
                        VECTOR_LEN
                    );
                }

                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

                if (l0_release_pending) {
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    l0_release_pending = false;
                }

                /*
                 * L1 -> L0A:
                 *   B_selected^T[n_actual x k_tile_actual]
                 */
                for (int32_t batch_n_frac = 0;
                     batch_n_frac < batch_n_fracs;
                     ++batch_n_frac) {
                    load_cbuf_to_ca(
                        L0A + CUBE_MATRIX_SIZE * k_tile_fracs * batch_n_frac,
                        L1_A,
                        (uint16_t)(batch_n_frac * k_tile_fracs),
                        (uint8_t)k_tile_fracs,
                        1,
                        0,
                        0,
                        true,
                        inc
                    );
                }

                if (!resident_a_fast_path) {
                    load_cbuf_to_cb(
                        L0B,
                        L1_B,
                        0,
                        (uint8_t)k_tile_fracs,
                        1,
                        0,
                        0,
                        true,
                        inc
                    );
                }

                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                l1_release_pending = true;
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                mad(
                    L0C_multi_tile,
                    L0A,
                    A_l0_tile,
                    (uint16_t)batch_n_actual,
                    (uint16_t)k_tile_actual,
                    (uint16_t)VECTOR_LEN,
                    0,
                    1,
                    0,
                    false,
                    false,
                    false,
                    first_k_tile
                );

                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                l0_release_pending = true;
                if (last_k_tile) {
#if SPMM_ENABLE_L0C_PIPELINE
                    if (l0c_multi_slot == 0) {
                        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                    } else {
                        set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                    }
#else
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
#endif
                }
                first_k_tile = false;
            }

            /* Write the 16-row output tile in column-major layout. */
            int64_t c_offset =
                m_block_idx * VECTOR_LEN +
                (int64_t)n_base * ldc;

            copy_matrix_cc_to_gm(
                C + c_offset,
                L0C_multi_tile,
                0,
                VECTOR_LEN,
                (uint16_t)batch_n_actual,
                (uint32_t)ldc,
                VECTOR_LEN,
                0,
                0,
                0,
                false,
                true
            );

#if SPMM_ENABLE_L0C_PIPELINE
            if (l0c_multi_slot == 0) {
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                l0c_fix_pending0 = true;
            } else {
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                l0c_fix_pending1 = true;
            }
#else
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
#endif
        }
        row_pack_task_base +=
            (num_n_blocks_i32 + B_PACK_N_BATCH - 1) / B_PACK_N_BATCH;
    }

    if (l1_release_pending) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        l1_release_pending = false;
    }
    if (l0_release_pending) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        l0_release_pending = false;
    }
#if SPMM_ENABLE_L0C_PIPELINE
    if (l0c_fix_pending0) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        l0c_fix_pending0 = false;
    }
    if (l0c_fix_pending1) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        l0c_fix_pending1 = false;
    }
#endif
    /*
     * Terminal drain is outside the hot loops. Use per-pipeline barriers
     * instead of PIPE_ALL so kernel completion only waits for pipelines that
     * can still own data from this AIC path.
     */
    pipe_barrier(PIPE_MTE2);
    pipe_barrier(PIPE_MTE1);
    pipe_barrier(PIPE_M);
    pipe_barrier(PIPE_FIX);

}
#endif

#if __DAV_C220_VEC__
#if !SPMM_DIRECT_B_GATHER_AIC
__aicore__ __inline__ void pack_b_selected_panels_nbatch_row_major_aiv(
    int N,
    int32_t n_base,
    int32_t n_actual,
    int32_t vec_base,
    __gm__ int *row_cols,
    __gm__ __fp16 *B,
    __gm__ __fp16 *B_pack_batch_dst,
    __ubuf__ __fp16 *panel_ub)
{
    /* Pack 16 selected B rows into one fixed-stride workspace panel. */
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

    for (int32_t inner = 0; inner < B_PACK_SUB_TILE; ++inner) {
        int32_t col = row_cols[vec_base + inner];
        __gm__ __fp16 *row_src =
            B + (int64_t)col * (int64_t)N + n_base;

        copy_gm_to_ubuf_align_b16(
            panel_ub + (int64_t)inner * B_PACK_BATCH_COLS,
            row_src,
            0,
            1,
            n_actual * (int32_t)sizeof(__fp16),
            0,
            0,
            0,
            0
        );
    }

    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    spmm_matrix_ubuf2gm(
        B_pack_batch_dst + (int64_t)vec_base * B_PACK_BATCH_COLS,
        panel_ub,
        n_actual,
        B_PACK_SUB_TILE,
        B_PACK_BATCH_COLS,
        B_PACK_BATCH_COLS
    );

    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

__aicore__ __inline__ void pack_b_selected_panels_row_major_direct_aiv(
    int N,
    int K,
    int32_t n_base,
    int32_t n_actual,
    int32_t vec_base,
    int32_t num_vectors,
    __gm__ int *row_cols,
    __gm__ __fp16 *B,
    __gm__ __fp16 *B_pack_dst,
    __ubuf__ __fp16 *panel_ub)
{
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

    for (int32_t inner = 0; inner < B_PACK_SUB_TILE; ++inner) {
        int32_t sparse_idx = vec_base + inner;
        if (sparse_idx >= num_vectors) {
            continue;
        }

        int32_t col = row_cols[sparse_idx];
        if (col < 0 || col >= K) {
            continue;
        }

        __gm__ __fp16 *row_src =
            B + (int64_t)col * (int64_t)N + n_base;

        copy_gm_to_ubuf_align_b16(
            panel_ub + (int64_t)inner * B_PACK_BATCH_COLS,
            row_src,
            0,
            1,
            n_actual * (int32_t)sizeof(__fp16),
            0,
            0,
            0,
            0
        );
    }

    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    for (int32_t inner = 0; inner < B_PACK_SUB_TILE; ++inner) {
        int32_t sparse_idx = vec_base + inner;
        if (sparse_idx >= num_vectors) {
            continue;
        }

        int32_t col = row_cols[sparse_idx];
        if (col < 0 || col >= K) {
            continue;
        }

        copy_ubuf_to_gm_align_b16(
            B_pack_dst + (int64_t)inner * B_PACK_BATCH_COLS,
            panel_ub + (int64_t)inner * B_PACK_BATCH_COLS,
            0,
            1,
            n_actual * (int32_t)sizeof(__fp16),
            0,
            0,
            0,
            0
        );
    }

    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

#if SPMM_ENABLE_AIV_PANEL_PIPELINE
/* Two UB panels overlap GM->UB of panel p+1 with UB->GM of panel p. */
template <event_t EventId>
__aicore__ __inline__ void launch_b_panel_read_aiv(
    int N,
    int32_t n_base,
    int32_t n_actual,
    int32_t vec_base,
    int32_t panel_rows,
    __gm__ int *row_cols,
    __gm__ __fp16 *B,
    __ubuf__ __fp16 *panel_ub)
{
    set_flag(PIPE_V, PIPE_MTE2, EventId);
    wait_flag(PIPE_V, PIPE_MTE2, EventId);

    for (int32_t inner = 0; inner < panel_rows; ++inner) {
        int32_t col = row_cols[vec_base + inner];
        __gm__ __fp16 *row_src =
            B + (int64_t)col * (int64_t)N + n_base;

        copy_gm_to_ubuf_align_b16(
            panel_ub + (int64_t)inner * B_PACK_BATCH_COLS,
            row_src,
            0,
            1,
            n_actual * (int32_t)sizeof(__fp16),
            0,
            0,
            0,
            0
        );
    }

    set_flag(PIPE_MTE2, PIPE_V, EventId);
}

template <event_t EventId>
__aicore__ __inline__ void wait_b_panel_read_aiv()
{
    wait_flag(PIPE_MTE2, PIPE_V, EventId);
}

template <event_t EventId>
__aicore__ __inline__ void launch_b_panel_write_aiv(
    int32_t n_actual,
    int32_t vec_base,
    int32_t panel_rows,
    __gm__ __fp16 *B_pack_batch_dst,
    __ubuf__ __fp16 *panel_ub)
{
    set_flag(PIPE_V, PIPE_MTE3, EventId);
    wait_flag(PIPE_V, PIPE_MTE3, EventId);

    spmm_matrix_ubuf2gm(
        B_pack_batch_dst + (int64_t)vec_base * B_PACK_BATCH_COLS,
        panel_ub,
        n_actual,
        panel_rows,
        B_PACK_BATCH_COLS,
        B_PACK_BATCH_COLS
    );

    set_flag(PIPE_MTE3, PIPE_V, EventId);
}

template <event_t EventId>
__aicore__ __inline__ void wait_b_panel_write_aiv()
{
    wait_flag(PIPE_MTE3, PIPE_V, EventId);
}

/* The partial tail participates in the same ping-pong pipeline. */
__aicore__ __inline__ void pack_b_selected_panels_nbatch_row_major_aiv_pipelined(
    int N,
    int32_t n_base,
    int32_t n_actual,
    int32_t num_vectors,
    __gm__ int *row_cols,
    __gm__ __fp16 *B,
    __gm__ __fp16 *B_pack_batch_dst,
    __ubuf__ __fp16 *panel_ub0,
    __ubuf__ __fp16 *panel_ub1)
{
    int32_t panel_count =
        (num_vectors + B_PACK_SUB_TILE - 1) / B_PACK_SUB_TILE;
    bool write_pending0 = false;
    bool write_pending1 = false;

    if (panel_count <= 0) {
        return;
    }

    int32_t first_rows = num_vectors;
    if (first_rows > B_PACK_SUB_TILE) {
        first_rows = B_PACK_SUB_TILE;
    }
    launch_b_panel_read_aiv<EVENT_ID0>(
        N, n_base, n_actual, 0, first_rows, row_cols, B, panel_ub0);

    for (int32_t panel = 0; panel < panel_count; ++panel) {
        int32_t vec_base = panel * B_PACK_SUB_TILE;
        int32_t panel_rows = num_vectors - vec_base;
        if (panel_rows > B_PACK_SUB_TILE) {
            panel_rows = B_PACK_SUB_TILE;
        }
        bool use_buf0 = ((panel & 1) == 0);

        if (use_buf0) {
            wait_b_panel_read_aiv<EVENT_ID0>();
        } else {
            wait_b_panel_read_aiv<EVENT_ID1>();
        }

        int32_t next_panel = panel + 1;
        if (next_panel < panel_count) {
            int32_t next_vec_base = next_panel * B_PACK_SUB_TILE;
            int32_t next_rows = num_vectors - next_vec_base;
            if (next_rows > B_PACK_SUB_TILE) {
                next_rows = B_PACK_SUB_TILE;
            }
            bool next_uses_buf0 = ((next_panel & 1) == 0);

            if (next_uses_buf0) {
                if (write_pending0) {
                    wait_b_panel_write_aiv<EVENT_ID0>();
                    write_pending0 = false;
                }
                launch_b_panel_read_aiv<EVENT_ID0>(
                    N,
                    n_base,
                    n_actual,
                    next_vec_base,
                    next_rows,
                    row_cols,
                    B,
                    panel_ub0);
            } else {
                if (write_pending1) {
                    wait_b_panel_write_aiv<EVENT_ID1>();
                    write_pending1 = false;
                }
                launch_b_panel_read_aiv<EVENT_ID1>(
                    N,
                    n_base,
                    n_actual,
                    next_vec_base,
                    next_rows,
                    row_cols,
                    B,
                    panel_ub1);
            }
        }

        if (use_buf0) {
            launch_b_panel_write_aiv<EVENT_ID0>(
                n_actual,
                vec_base,
                panel_rows,
                B_pack_batch_dst,
                panel_ub0);
            write_pending0 = true;
        } else {
            launch_b_panel_write_aiv<EVENT_ID1>(
                n_actual,
                vec_base,
                panel_rows,
                B_pack_batch_dst,
                panel_ub1);
            write_pending1 = true;
        }
    }

    if (write_pending0) {
        wait_b_panel_write_aiv<EVENT_ID0>();
    }
    if (write_pending1) {
        wait_b_panel_write_aiv<EVENT_ID1>();
    }
}
#endif  // SPMM_ENABLE_AIV_PANEL_PIPELINE
#endif  // !SPMM_DIRECT_B_GATHER_AIC

__aicore__ __inline__ void run_aiv(
    int M,
    int N,
    int K,
    int vec_length,
    __gm__ __fp16 *values,
    __gm__ int *col_indices,
    __gm__ int *row_offsets,
    __gm__ __fp16 *B,
    __gm__ float *C,
    __gm__ void *ffts_addr,
    __gm__ __fp16 *workspace1,
    int64_t b_pack_slot_stride_elems,
    int64_t total_b_pack_elems,
    int64_t max_vectors_per_row,
    int64_t num_n_blocks,
    int64_t ldc
)
{
    (void)values;
    (void)C;
    (void)max_vectors_per_row;
    (void)ldc;

    set_ffts_base_addr((uint64_t)ffts_addr);
    set_vector_mask(-1, -1);
    set_mask_norm();

    __ubuf__ __fp16 *panel_ub0 = (__ubuf__ __fp16 *)(uintptr_t)0;
    __ubuf__ __fp16 *panel_ub1 =
        panel_ub0 + (int64_t)B_PACK_SUB_TILE * B_PACK_BATCH_COLS;
    __ubuf__ __fp16 *panel_ub = panel_ub0;

    int32_t core_id = get_block_idx();
    int32_t core_cnt = get_block_num();
    int32_t num_row_blocks =
        (int32_t)(((int64_t)M + vec_length - 1) / vec_length);
    int32_t num_n_blocks_i32 = (int32_t)num_n_blocks;
    int32_t num_n_batches_i32 =
        (num_n_blocks_i32 + B_PACK_N_BATCH - 1) / B_PACK_N_BATCH;
    int64_t b_pack_core_stride_elems =
        (int64_t)B_PACK_PIPE_DEPTH * b_pack_slot_stride_elems;
    __gm__ __fp16 *core_B_pack =
        workspace1 + (int64_t)core_id * b_pack_core_stride_elems;
    int64_t pack_task_seq = 0;

#if !SPMM_DIRECT_B_GATHER_AIC
    if (total_b_pack_elems > 0) {
        for (int32_t row_block = core_id;
             row_block < num_row_blocks;
             row_block += core_cnt) {

            int32_t start_vec = row_offsets[row_block];
            int32_t end_vec = row_offsets[row_block + 1];
            int32_t num_vectors = end_vec - start_vec;

            if (start_vec < 0 || end_vec < start_vec || num_vectors <= 0) {
                continue;
            }

            __gm__ int *row_cols = col_indices + start_vec;

            for (int32_t n_batch_idx = 0;
                 n_batch_idx < num_n_batches_i32;
                 ++n_batch_idx) {

                if (pack_task_seq >= B_PACK_PIPE_DEPTH) {
                    wait_flag_dev(
                        b_pack_ack_flag(pack_task_seq - B_PACK_PIPE_DEPTH));
                }

                int32_t n_block_begin = n_batch_idx * B_PACK_N_BATCH;
                int32_t n_base = n_block_begin * BLOCK_SIZE;

                int32_t n_batch_actual = N - n_base;
                if (n_batch_actual > B_PACK_BATCH_COLS) {
                    n_batch_actual = B_PACK_BATCH_COLS;
                }
                if (n_batch_actual <= 0) {
                    ffts_cross_core_sync(
                        PIPE_MTE3,
                        GET_FFST_MSG(2, b_pack_ready_flag(pack_task_seq)));
                    ++pack_task_seq;
                    continue;
                }

                int32_t pipe_slot =
                    (int32_t)(pack_task_seq % B_PACK_PIPE_DEPTH);
                __gm__ __fp16 *B_pack_batch_dst =
                    core_B_pack +
                    (int64_t)pipe_slot * b_pack_slot_stride_elems;

                bool fast_grouped_store =
                    ((n_batch_actual % BLOCK_SIZE) == 0);

#if SPMM_ENABLE_AIV_PANEL_PIPELINE
                if (fast_grouped_store) {
                    pack_b_selected_panels_nbatch_row_major_aiv_pipelined(
                        N,
                        n_base,
                        n_batch_actual,
                        num_vectors,
                        row_cols,
                        B,
                        B_pack_batch_dst,
                        panel_ub0,
                        panel_ub1
                    );
                } else
#endif
                {
                    for (int32_t vec_base = 0;
                         vec_base < num_vectors;
                         vec_base += B_PACK_SUB_TILE) {

                        bool full_sparse_tile =
                            fast_grouped_store &&
                            (vec_base + B_PACK_SUB_TILE <= num_vectors);

                        if (full_sparse_tile) {
                            pack_b_selected_panels_nbatch_row_major_aiv(
                                N,
                                n_base,
                                n_batch_actual,
                                vec_base,
                                row_cols,
                                B,
                                B_pack_batch_dst,
                                panel_ub
                            );
                        } else {
                            pack_b_selected_panels_row_major_direct_aiv(
                                N,
                                K,
                                n_base,
                                n_batch_actual,
                                vec_base,
                                num_vectors,
                                row_cols,
                                B,
                                B_pack_batch_dst +
                                    (int64_t)vec_base * B_PACK_BATCH_COLS,
                                panel_ub
                            );
                        }
                    }
                }

                ffts_cross_core_sync(
                    PIPE_MTE3,
                    GET_FFST_MSG(2, b_pack_ready_flag(pack_task_seq)));
                ++pack_task_seq;
            }
        }

        int64_t drain_begin = pack_task_seq - B_PACK_PIPE_DEPTH;
        if (drain_begin < 0) {
            drain_begin = 0;
        }
        for (int64_t task_seq = drain_begin;
             task_seq < pack_task_seq;
             ++task_seq) {
            wait_flag_dev(b_pack_ack_flag(task_seq));
        }
    }
#endif

    // Every panel already has MTE2->V and MTE3->V events; only drain the two
    // data-movement pipelines used by the AIV path before kernel completion.
    pipe_barrier(PIPE_MTE2);
    pipe_barrier(PIPE_MTE3);
}
#endif

#ifdef SPMM_B_PACK_SUB_TILE_WAS_DEFAULT
#undef SPMM_B_PACK_SUB_TILE_WAS_DEFAULT
#undef SPMM_B_PACK_SUB_TILE
#endif
