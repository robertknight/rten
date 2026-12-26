// Compute kernels.
//
// The `#include` lines are replaced in `device.rs`.

#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

#define FUNCTION static
typedef device const float* Floats;
typedef device const int* Ints;
typedef device float* OutFloats;

// Version of the kernel, and number of threads in each threadgroup.
constant int VARIANT [[function_constant(0)]];
constant uint WORKGROUP_SIZE [[function_constant(1)]];

#include "params.h"
#include "wgsl_kernels.metal"

constant bool A_ROWS_CONTIGUOUS = VARIANT & 1;
constant bool B_ROWS_CONTIGUOUS = VARIANT & 2;

// Compute a convolution. `a` contains the kernels and `b` is an image. This is
// converted to a matrix with a column for each output position, containing the
// input elements for that position.
constant bool IS_CONV = VARIANT & 4;

// True if the output is smaller than a tile in the `matmul` kernel.
constant bool SMALL_OUTPUT = VARIANT & 8;

// True if the depth is not a multiple of the block size in the `matmul` kernel.
constant bool PARTIAL_DEPTH = VARIANT & 16;

// True if an element of `bias` is added to each row or column of a matmul's output.
constant bool HAS_ROW_BIAS = VARIANT & 32;
constant bool HAS_COL_BIAS = VARIANT & 64;

// True if a tensor with the same shape as a matmul's output is added to it.
constant bool HAS_ADDEND = VARIANT & 128;

// A `UnaryOp` which is applied to a matmul's output. This is zero if there isn't one.
constant int ACTIVATION = VARIANT >> 8;

static float apply_activation(float x, constant MatMulKernelParams& params) {
    return ACTIVATION == 0
        ? x
        : unary_apply_unary(ACTIVATION, x, params.activation_args[0], params.activation_args[1]);
}

static float4 apply_activation(float4 x, constant MatMulKernelParams& params) {
    for (uint i = 0; i < 4 && ACTIVATION != 0; i++) {
        x[i] = apply_activation(x[i], params);
    }
    return x;
}

// Read 4 elements from a row of a matrix, replacing elements after the end of
// the row with zeros.
static float4 load_row4(
    device const float* row,
    uint col,
    uint n_cols,
    uint col_stride,
    bool contiguous
) {
    if (contiguous && col + 4 <= n_cols) {
        return float4(*(device const packed_float4*)(row + col));
    }
    float4 value = 0.0f;
    for (uint i = 0; i < 4 && col + i < n_cols; i++) {
        value[i] = row[(col + i) * col_stride];
    }
    return value;
}

// Size of the blocks in the `matmul` kernel.
constant constexpr uint BLOCK = 8;

// The rows or columns of a matrix which are in a block.
struct Range {
    uint start;
    uint size;
    // First row or column which is not part of an earlier block.
    uint first_new;
};

// Return the range for a block in a tile.
//
// The last tile is moved back so that it is full. If the whole dimension is smaller
// than a tile, this is done for the last block instead.
static Range block_range(uint tile, uint block, uint tile_blocks, uint dim_size) {
    uint tile_size = tile_blocks * BLOCK;
    uint start = block * BLOCK;
    if (dim_size >= tile_size) {
        uint tile_start = tile * tile_size;
        return {min(tile_start, dim_size - tile_size) + start, BLOCK, tile_start};
    }
    if (dim_size >= BLOCK) {
        return {min(start, dim_size - BLOCK), BLOCK, start};
    }
    return {start, start < dim_size ? dim_size - start : 0, start};
}

// Load a block of a matrix, where either the elements of each row (if
// `contiguous_rows` is true) or each column are contiguous.
static simdgroup_float8x8 load_block(
    device const float* data,
    constant uint* strides,
    bool contiguous_rows
) {
    simdgroup_float8x8 result;
    if (contiguous_rows) {
        simdgroup_load(result, data, strides[0]);
    } else {
        simdgroup_load(result, data, strides[1], 0, true);
    }
    return result;
}

// Load a block of a matrix with fewer than 8 rows or columns, and fill the rest of
// the block with zeros.
static simdgroup_float8x8 load_partial_block(
    device const float* data,
    constant uint* strides,
    uint rows,
    uint cols,
    threadgroup float* temp,
    uint lane
) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < BLOCK * BLOCK; i += 32) {
        uint row = i / BLOCK;
        uint col = i % BLOCK;
        bool in_range = row < rows && col < cols;
        temp[i] = in_range ? data[ulong(row) * strides[0] + ulong(col) * strides[1]] : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 result;
    simdgroup_load(result, temp, BLOCK);
    return result;
}

// Size of the output tiles in the `matmul` kernel, in blocks.
constant constexpr uint MR = 2;
constant constexpr uint NR = 4;

// Add `a @ b` to a tile of the output.
static void multiply_add(
    thread simdgroup_float8x8 (&acc)[MR][NR],
    thread const simdgroup_float8x8 (&a)[MR],
    thread const simdgroup_float8x8 (&b)[NR]
) {
    for (uint r = 0; r < MR; r++) {
        for (uint c = 0; c < NR; c++) {
            simdgroup_multiply_accumulate(acc[r][c], a[r], b[c], acc[r][c]);
        }
    }
}

// Compute `activation(a @ b * alpha + bias + addend)`.
//
// Each threadgroup computes a 16x32 tile of the output using 8x8 matrices. The
// depth dimension is divided between the SIMD groups in the threadgroup. This
// allows enough SIMD groups to run at once when the output is small.
//
// The inputs are loaded directly from device memory. On an M3 Pro this is faster
// than sharing copies in threadgroup memory between SIMD groups, for matrices of
// all sizes.
template <uint N_SIMD_GROUPS>
kernel void matmul(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* addend [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant MatMulKernelParams& kernel_params [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    constant MatMulParams& params = kernel_params.matmul;
    constant WindowParams& window = kernel_params.window;

    // Results from each SIMD group.
    threadgroup float4 partial[N_SIMD_GROUPS][MR * NR * BLOCK * BLOCK / 4];
    // Blocks of the inputs which can't be loaded directly.
    threadgroup float4 temp[N_SIMD_GROUPS][NR * BLOCK * BLOCK / 4];
    threadgroup float4* b_block = temp[simd_group];

    uint batch = group.z;
    ulong out_offset = ulong(batch) * params.rows * params.cols;
    out += out_offset;
    addend += out_offset;
    for (int dim = 0; dim < MAX_DIMS - 2; dim++) {
        uint index = batch % params.batch_shape[dim];
        a += index * params.a_batch_strides[dim];
        b += index * params.b_batch_strides[dim];
        batch /= params.batch_shape[dim];
    }

    Range rows[MR];
    Range cols[NR];
    simdgroup_float8x8 acc[MR][NR];
    for (uint r = 0; r < MR; r++) {
        rows[r] = block_range(group.y, r, MR, params.rows);
        for (uint c = 0; c < NR; c++) {
            acc[r][c] = simdgroup_float8x8(0.0f);
        }
    }
    for (uint c = 0; c < NR; c++) {
        cols[c] = block_range(group.x, c, NR, params.cols);
    }

    uint n_blocks = (params.depth + BLOCK - 1) / BLOCK;
    uint chunk = (n_blocks + N_SIMD_GROUPS - 1) / N_SIMD_GROUPS;
    uint first_block = simd_group * chunk;
    uint end_block = min(n_blocks, first_block + chunk);

    // Get the position of each block, relative to the first row and column. This is
    // faster if the offsets don't depend on `rows` and `cols`.
    ulong first_depth = ulong(first_block) * BLOCK;
    device const float* a_data =
        a + ulong(rows[0].start) * params.a_strides[0] + first_depth * params.a_strides[1];
    device const float* b_data =
        b + first_depth * params.b_strides[0] + ulong(cols[0].start) * params.b_strides[1];
    uint a_offsets[MR];
    uint b_offsets[NR];
    for (uint r = 0; r < MR; r++) {
        a_offsets[r] = (SMALL_OUTPUT ? rows[r].start - rows[0].start : r * BLOCK) * params.a_strides[0];
    }
    for (uint c = 0; c < NR; c++) {
        uint col = SMALL_OUTPUT ? cols[c].start - cols[0].start : c * BLOCK;
        b_offsets[c] = B_ROWS_CONTIGUOUS ? col : col * params.b_strides[1];
    }

    // For convolutions, each thread loads 4 columns from the same row of two of
    // the blocks of `b`. Get the positions in the image for these columns, and the
    // position in the kernel for the row. If a position in the image is negative,
    // it wraps to a large value.
    uint b_row = lane % 16 / 2;
    uint4 image_y[2];
    uint4 image_x[2];
    bool4 valid_cols[2];
    uint channel = 0;
    uint kernel_y = 0;
    uint kernel_x = 0;
    uint kernel_size = window.kernel_h * window.kernel_w;
    if (IS_CONV) {
        for (uint i = 0; i < 2; i++) {
            Range range = cols[lane / 16 + i * 2];
            uint4 offset = lane % 2 * 4 + uint4(0, 1, 2, 3);
            uint4 col = range.start + offset;
            valid_cols[i] = offset < range.size;
            image_y[i] = col / window.out_w * window.stride_y - window.pad_top;
            image_x[i] = col % window.out_w * window.stride_x - window.pad_left;
        }
        uint k = first_block * BLOCK + b_row;
        channel = k / kernel_size;
        kernel_y = k % kernel_size / window.kernel_w;
        kernel_x = k % window.kernel_w;
    }
    // Change in the position in the kernel between blocks. Adding this avoids
    // division, which is slow.
    uint channel_step = IS_CONV ? BLOCK / kernel_size : 0;
    uint kernel_y_step = IS_CONV ? BLOCK % kernel_size / window.kernel_w : 0;
    uint kernel_x_step = IS_CONV ? BLOCK % window.kernel_w : 0;

    for (uint block = first_block; block < end_block; block++) {
        uint depth = PARTIAL_DEPTH ? min(BLOCK, params.depth - block * BLOCK) : BLOCK;
        simdgroup_float8x8 a_mat[MR];
        simdgroup_float8x8 b_mat[NR];
        if (IS_CONV) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            device const float* image = b + channel * window.in_h * window.in_w;
            for (uint i = 0; i < 2; i++) {
                uint4 y = image_y[i] + kernel_y * window.dilation_y;
                uint4 x = image_x[i] + kernel_x * window.dilation_x;
                bool4 valid = valid_cols[i] && y < window.in_h && x < window.in_w && b_row < depth;
                // Load from the start if a position is invalid. This is faster than
                // branching.
                uint4 index = select(uint4(0), y * window.in_w + x, valid);
                device const float* src = b_row < depth ? image : b;
                float4 value = float4(src[index[0]], src[index[1]], src[index[2]], src[index[3]]);
                uint block_index = lane / 16 + i * 2;
                b_block[block_index * 16 + lane % 16] = select(float4(0.0f), value, valid);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0; c < NR; c++) {
                simdgroup_load(b_mat[c], (threadgroup float*)(b_block + c * 16), BLOCK);
            }

            channel += channel_step;
            kernel_y += kernel_y_step;
            kernel_x += kernel_x_step;
            if (kernel_x >= window.kernel_w) {
                kernel_x -= window.kernel_w;
                kernel_y++;
            }
            if (kernel_y >= window.kernel_h) {
                kernel_y -= window.kernel_h;
                channel++;
            }
        }

        bool full_blocks = !SMALL_OUTPUT || (params.rows >= BLOCK && (IS_CONV || params.cols >= BLOCK));
        if (full_blocks && depth == BLOCK) {
            for (uint r = 0; r < MR; r++) {
                a_mat[r] = load_block(a_data + a_offsets[r], params.a_strides, A_ROWS_CONTIGUOUS);
            }
            for (uint c = 0; c < NR && !IS_CONV; c++) {
                b_mat[c] = load_block(b_data + b_offsets[c], params.b_strides, B_ROWS_CONTIGUOUS);
            }
            multiply_add(acc, a_mat, b_mat);
        } else {
            threadgroup float* block_temp = (threadgroup float*)b_block;
            for (uint r = 0; r < MR; r++) {
                a_mat[r] = load_partial_block(
                    a_data + a_offsets[r], params.a_strides, rows[r].size, depth, block_temp, lane
                );
            }
            for (uint c = 0; c < NR && !IS_CONV; c++) {
                b_mat[c] = load_partial_block(
                    b_data + b_offsets[c], params.b_strides, depth, cols[c].size, block_temp, lane
                );
            }
            multiply_add(acc, a_mat, b_mat);
        }
        a_data += ulong(BLOCK) * params.a_strides[1];
        b_data += ulong(BLOCK) * params.b_strides[0];
    }

    bool full_tile = (group.y + 1) * MR * BLOCK <= params.rows && (group.x + 1) * NR * BLOCK <= params.cols;
    if (N_SIMD_GROUPS == 1 && full_tile && params.alpha == 1.0f && !HAS_ROW_BIAS && !HAS_COL_BIAS && !HAS_ADDEND && ACTIVATION == 0) {
        for (uint r = 0; r < MR; r++) {
            for (uint c = 0; c < NR; c++) {
                device float* dest = out + ulong(rows[r].start) * params.cols + cols[c].start;
                simdgroup_store(acc[r][c], dest, params.cols);
            }
        }
        return;
    }

    // Add the results from each SIMD group.
    for (uint r = 0; r < MR; r++) {
        for (uint c = 0; c < NR; c++) {
            threadgroup float* dest = (threadgroup float*)(partial[simd_group] + (r * NR + c) * 16);
            simdgroup_store(acc[r][c], dest, BLOCK);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = simd_group * 32 + lane; i < MR * NR * 16; i += N_SIMD_GROUPS * 32) {
        float4 sum = 0.0f;
        for (uint j = 0; j < N_SIMD_GROUPS; j++) {
            sum += partial[j][i];
        }
        sum *= params.alpha;

        // Store elements that are inside the output and are not also part of the
        // previous block.
        uint r = i / 16 / NR;
        uint c = i / 16 % NR;
        uint row = rows[r].start + i % 16 / 2;
        uint col = cols[c].start + i % 2 * 4;
        if (row < rows[r].first_new || row >= params.rows) {
            continue;
        }
        if (HAS_ROW_BIAS) {
            sum += bias[row];
        }
        if (HAS_COL_BIAS) {
            sum += load_row4(bias, col, params.cols, 1, true);
        }
        if (HAS_ADDEND) {
            sum += load_row4(addend + ulong(row) * params.cols, col, params.cols, 1, true);
        }
        sum = apply_activation(sum, kernel_params);
        device float* dest = out + ulong(row) * params.cols + col;
        if (col >= cols[c].first_new && col + 4 <= params.cols) {
            *(device packed_float4*)dest = sum;
            continue;
        }
        for (uint j = 0; j < 4; j++) {
            if (col + j >= cols[c].first_new && col + j < params.cols) {
                dest[j] = sum[j];
            }
        }
    }
}

// The number of SIMD groups is a template parameter so that no more threadgroup
// memory is allocated than needed. Using more than needed reduces the number of
// threadgroups which run at once.
template [[host_name("matmul_1")]] kernel decltype(matmul<1>) matmul<1>;
template [[host_name("matmul_2")]] kernel decltype(matmul<2>) matmul<2>;
template [[host_name("matmul_4")]] kernel decltype(matmul<4>) matmul<4>;

// Number of SIMD groups in each threadgroup in `matmul_few_rows`.
constant constexpr uint FEW_ROWS_SIMD_GROUPS = 16;

// Compute `activation(a @ b * alpha + bias + addend)`, where `a` has few rows and either the rows or the
// columns of `b` are contiguous.
//
// Each element of `b` is used few times, so the speed depends on how fast it can
// be read. This requires many SIMD groups to be reading at once, so the depth
// dimension is divided between the SIMD groups in a threadgroup.
kernel void matmul_few_rows(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* addend [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant MatMulKernelParams& kernel_params [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    constant MatMulParams& params = kernel_params.matmul;
    uint batch = group.z;
    ulong out_offset = (ulong(batch) * params.rows + group.y) * params.cols;
    out += out_offset;
    addend += out_offset;
    for (int dim = 0; dim < MAX_DIMS - 2; dim++) {
        uint index = batch % params.batch_shape[dim];
        a += index * params.a_batch_strides[dim];
        b += index * params.b_batch_strides[dim];
        batch /= params.batch_shape[dim];
    }
    a += group.y * params.a_strides[0];

    if (B_ROWS_CONTIGUOUS) {
        // Each thread computes part of the sum for 4 columns. If there are few columns then
        // several threads in each SIMD group compute parts of the same sum.
        threadgroup float4 partial[FEW_ROWS_SIMD_GROUPS][32];

        uint col_blocks = (params.cols + 3) / 4;
        uint n_parts = max(width / col_blocks, 1u);
        uint lane_cols = n_parts > 1 ? col_blocks : width;
        uint part = lane / lane_cols;
        uint col = part < n_parts ? (group.x * width + lane % lane_cols) * 4 : params.cols;
        uint n_cols = col < params.cols ? min(4u, params.cols - col) : 0;
        b += col;
        float4 acc = 0.0f;
        if (n_cols > 0) {
            uint n_chunks = FEW_ROWS_SIMD_GROUPS * n_parts;
            uint chunk = (params.depth + n_chunks - 1) / n_chunks;
            uint start = (simd_group * n_parts + part) * chunk;
            uint end = min(params.depth, start + chunk);
            for (uint k = start; k < end; k++) {
                device const float* b_row = b + ulong(k) * params.b_strides[0];
                acc += a[k * params.a_strides[1]] * load_row4(b_row, 0, n_cols, 1, true);
            }
        }
        partial[simd_group][lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_group == 0 && part == 0) {
            acc = 0.0f;
            for (uint i = 0; i < FEW_ROWS_SIMD_GROUPS; i++) {
                for (uint j = 0; j < n_parts; j++) {
                    acc += partial[i][lane + j * lane_cols];
                }
            }
            acc *= params.alpha;
            if (HAS_ROW_BIAS) {
                acc += bias[group.y];
            }
            if (HAS_COL_BIAS) {
                acc += load_row4(bias, col, params.cols, 1, true);
            }
            if (HAS_ADDEND) {
                acc += load_row4(addend, col, params.cols, 1, true);
            }
            acc = apply_activation(acc, kernel_params);
            for (uint i = 0; i < n_cols; i++) {
                out[col + i] = acc[i];
            }
        }
        return;
    }

    // Each SIMD group computes one column.
    uint col = group.x * FEW_ROWS_SIMD_GROUPS + simd_group;
    if (col >= params.cols) {
        return;
    }
    b += ulong(col) * params.b_strides[1];
    float acc = 0.0f;
    for (uint k = lane * 4; k < params.depth; k += width * 4) {
        float4 a_block = load_row4(a, k, params.depth, params.a_strides[1], A_ROWS_CONTIGUOUS);
        acc += dot(a_block, load_row4(b, k, params.depth, 1, true));
    }
    acc = simd_sum(acc) * params.alpha;
    if (HAS_ROW_BIAS) {
        acc += bias[group.y];
    }
    if (HAS_COL_BIAS) {
        acc += bias[col];
    }
    if (HAS_ADDEND) {
        acc += addend[col];
    }
    if (lane == 0) {
        out[col] = apply_activation(acc, kernel_params);
    }
}

// Flags for the `attention` kernel. The first three are true if rows of each input are
// contiguous, or false if columns are.
constant bool Q_ROWS_CONTIGUOUS = VARIANT & 1;
constant bool K_ROWS_CONTIGUOUS = VARIANT & 2;
constant bool V_ROWS_CONTIGUOUS = VARIANT & 4;
constant bool ATTENTION_HAS_BIAS = VARIANT & 8;
constant bool ATTENTION_FLUSH_NANS = VARIANT & 16;

// Number of output rows computed by each threadgroup in the `attention` kernel, in blocks.
constant constexpr uint ATTENTION_ROWS = 2;

// Number of keys which are processed at once in the `attention` kernel, in blocks.
constant constexpr uint ATTENTION_KEYS = 4;

// Compute `softmax(q @ k * scale + bias) @ v * out_scale`.
//
// `DEPTH` is the number of columns in `q` and `v`, in blocks.
//
// The result for each row is a sum over keys, `sum(exp(score) * v) / sum(exp(score))`. Both
// sums are updated for a few keys at a time. This avoids writing the scores to device
// memory, which is slow for long sequences.
template <uint DEPTH>
kernel void attention(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant AttentionParams& params [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint ROWS = ATTENTION_ROWS * BLOCK;
    constexpr uint KEYS = ATTENTION_KEYS * BLOCK;
    constexpr uint COLS = DEPTH * BLOCK;

    // Scores for some of the keys.
    threadgroup float4 temp[ROWS * KEYS / 4];
    threadgroup float* temp_floats = (threadgroup float*)temp;

    uint batch = group.y;
    out += ulong(batch) * params.rows * COLS;
    for (int dim = 0; dim < MAX_DIMS - 2; dim++) {
        uint index = batch % params.batch_shape[dim];
        q += index * params.q_batch_strides[dim];
        k += index * params.k_batch_strides[dim];
        v += index * params.v_batch_strides[dim];
        bias += index * params.bias_batch_strides[dim];
        batch /= params.batch_shape[dim];
    }

    // The last tile is moved back so that it is full.
    uint first_row = min(group.x * ROWS, params.rows - ROWS);
    q += ulong(first_row) * params.q_strides[0];

    // Sums which are divided by `sum` to get the output. Keeping these in threadgroup memory is
    // faster than in registers, as there are too many of them.
    threadgroup float4 totals[ROWS * COLS / 4];
    threadgroup float* total_floats = (threadgroup float*)totals;
    for (uint i = lane; i < ROWS * COLS / 4; i += 32) {
        totals[i] = 0.0f;
    }

    // Each thread processes half of a row of scores.
    uint row = lane / 2;
    uint half_row = lane % 2;

    // Offset which is subtracted from scores in this row, so that the exponentials don't
    // overflow. This is negative infinity until there is a finite score.
    float offset = -INFINITY;
    float sum = 0.0f;

    for (uint next_key = 0; next_key < params.keys; next_key += KEYS) {
        // The last chunk is moved back so that it is full.
        uint first_key = min(next_key, params.keys - KEYS);

        simdgroup_float8x8 products[ATTENTION_ROWS][ATTENTION_KEYS];
        for (uint r = 0; r < ATTENTION_ROWS; r++) {
            for (uint c = 0; c < ATTENTION_KEYS; c++) {
                products[r][c] = simdgroup_float8x8(0.0f);
            }
        }
        device const float* k_data = k + ulong(first_key) * params.k_strides[1];
        for (uint d = 0; d < DEPTH; d++) {
            simdgroup_float8x8 q_mat[ATTENTION_ROWS];
            for (uint r = 0; r < ATTENTION_ROWS; r++) {
                device const float* data =
                    q + ulong(r * BLOCK) * params.q_strides[0] + d * BLOCK * params.q_strides[1];
                q_mat[r] = load_block(data, params.q_strides, Q_ROWS_CONTIGUOUS);
            }
            for (uint c = 0; c < ATTENTION_KEYS; c++) {
                device const float* data = k_data + ulong(d * BLOCK) * params.k_strides[0]
                    + ulong(c * BLOCK) * params.k_strides[1];
                simdgroup_float8x8 k_mat = load_block(data, params.k_strides, K_ROWS_CONTIGUOUS);
                for (uint r = 0; r < ATTENTION_ROWS; r++) {
                    simdgroup_multiply_accumulate(products[r][c], q_mat[r], k_mat, products[r][c]);
                }
            }
        }
        for (uint r = 0; r < ATTENTION_ROWS; r++) {
            for (uint c = 0; c < ATTENTION_KEYS; c++) {
                simdgroup_store(products[r][c], temp_floats + r * BLOCK * KEYS + c * BLOCK, KEYS);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float4 scores[KEYS / 8];
        float highest = -INFINITY;
        for (uint i = 0; i < KEYS / 8; i++) {
            uint col = half_row * KEYS / 2 + i * 4;
            float4 x = temp[(row * KEYS + col) / 4] * params.scale;
            uint4 key = first_key + col + uint4(0, 1, 2, 3);
            if (ATTENTION_HAS_BIAS) {
                device const float* row_bias =
                    bias + ulong(first_row + row) * params.bias_strides[0];
                for (uint j = 0; j < 4; j++) {
                    x[j] += row_bias[key[j] * params.bias_strides[1]];
                }
            }
            // Skip keys that were part of the previous chunk.
            x = select(x, -INFINITY, key < next_key);
            scores[i] = x;
            highest = max(highest, max(max(x[0], x[1]), max(x[2], x[3])));
        }
        highest = max(highest, simd_shuffle_xor(highest, 1));

        // Change the offset if exponentials could become too large. The limit is less than the
        // logarithm of the largest float, as there can be many keys and `v` can be large.
        bool change_offset = highest > offset + 40.0f;
        if (simd_any(change_offset)) {
            float new_offset = change_offset ? highest : offset;
            float factor = change_offset ? exp(offset - new_offset) : 1.0f;
            offset = new_offset;
            sum *= factor;
            // Multiply rows of the output so far by `factor`.
            for (uint r = 0; r < ATTENTION_ROWS; r++) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = 0; i < 2; i++) {
                    uint index = lane * 2 + i;
                    float row_factor = simd_shuffle(factor, (r * BLOCK + index / BLOCK) * 2);
                    temp_floats[index] = index / BLOCK == index % BLOCK ? row_factor : 0.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 factors;
                simdgroup_load(factors, temp_floats, BLOCK);
                for (uint d = 0; d < DEPTH; d++) {
                    simdgroup_float8x8 x;
                    simdgroup_load(x, total_floats + r * BLOCK * COLS + d * BLOCK, COLS);
                    simdgroup_store(factors * x, total_floats + r * BLOCK * COLS + d * BLOCK, COLS);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0; i < KEYS / 8; i++) {
            // If `offset` is not finite then all scores are negative infinity.
            float4 x = exp(scores[i] - (offset == -INFINITY ? 0.0f : offset));
            sum += x[0] + x[1] + x[2] + x[3];
            temp[(row * KEYS + half_row * KEYS / 2) / 4 + i] = x;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0; r < ATTENTION_ROWS; r++) {
            for (uint c = 0; c < ATTENTION_KEYS; c++) {
                simdgroup_load(products[r][c], temp_floats + r * BLOCK * KEYS + c * BLOCK, KEYS);
            }
        }
        device const float* v_data = v + ulong(first_key) * params.v_strides[0];
        for (uint d = 0; d < DEPTH; d++) {
            simdgroup_float8x8 acc[ATTENTION_ROWS];
            for (uint r = 0; r < ATTENTION_ROWS; r++) {
                simdgroup_load(acc[r], total_floats + r * BLOCK * COLS + d * BLOCK, COLS);
            }
            for (uint c = 0; c < ATTENTION_KEYS; c++) {
                device const float* data = v_data + ulong(c * BLOCK) * params.v_strides[0]
                    + ulong(d * BLOCK) * params.v_strides[1];
                simdgroup_float8x8 v_mat = load_block(data, params.v_strides, V_ROWS_CONTIGUOUS);
                for (uint r = 0; r < ATTENTION_ROWS; r++) {
                    simdgroup_multiply_accumulate(acc[r], products[r][c], v_mat, acc[r]);
                }
            }
            for (uint r = 0; r < ATTENTION_ROWS; r++) {
                simdgroup_store(acc[r], total_floats + r * BLOCK * COLS + d * BLOCK, COLS);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    sum += simd_shuffle_xor(sum, 1);
    float scale = ATTENTION_FLUSH_NANS && sum == 0.0f ? 0.0f : params.out_scale / sum;
    if (first_row + row < group.x * ROWS) {
        return;
    }
    for (uint i = 0; i < COLS / 8; i++) {
        uint col = half_row * COLS / 2 + i * 4;
        float4 value = totals[(row * COLS + col) / 4] * scale;
        *(device packed_float4*)(out + ulong(first_row + row) * COLS + col) = value;
    }
}

template [[host_name("attention_16")]] kernel decltype(attention<2>) attention<2>;
template [[host_name("attention_32")]] kernel decltype(attention<4>) attention<4>;
template [[host_name("attention_64")]] kernel decltype(attention<8>) attention<8>;
