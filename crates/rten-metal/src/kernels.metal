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

// Read elements from four columns of the matrix described in `IS_CONV`.
static float4 load_image4(
    device const float* image,
    uint row,
    uint col,
    uint n_cols,
    constant WindowParams& window
) {
    uint kernel_size = window.kernel_h * window.kernel_w;
    uint channel = row / kernel_size;
    uint kernel_index = row % kernel_size;
    uint ky = kernel_index / window.kernel_w;
    uint kx = kernel_index % window.kernel_w;
    image += channel * window.in_h * window.in_w;

    // If a position is negative, it wraps to a large value.
    uint y_offset = ky * window.dilation_y - window.pad_top;
    uint x_offset = kx * window.dilation_x - window.pad_left;
    uint out_y = col / window.out_w;
    uint out_x = col % window.out_w;

    if (window.stride_x == 1 && out_x + 4 <= window.out_w) {
        uint y = out_y * window.stride_y + y_offset;
        uint x = out_x + x_offset;
        if (y >= window.in_h) {
            return 0.0f;
        }
        if (x < window.in_w && x + 4 <= window.in_w) {
            return float4(*(device const packed_float4*)(image + y * window.in_w + x));
        }
    }

    float4 value = 0.0f;
    for (uint i = 0; i < 4 && col + i < n_cols; i++) {
        uint y = out_y * window.stride_y + y_offset;
        uint x = out_x * window.stride_x + x_offset;
        if (y < window.in_h && x < window.in_w) {
            value[i] = image[y * window.in_w + x];
        }
        out_x++;
        if (out_x == window.out_w) {
            out_x = 0;
            out_y++;
        }
    }
    return value;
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

// Compute `a @ b * alpha`.
//
// Each threadgroup computes a 32x32 tile of the output. Blocks of the inputs are
// copied to threadgroup memory, which is faster than reading them from device
// memory in each SIMD group. There are two SIMD groups, which each compute a
// 16x32 tile using 8x8 matrices.
kernel void matmul(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatMulKernelParams& kernel_params [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    constant MatMulParams& params = kernel_params.matmul;
    constexpr uint TILE = 32;
    constexpr uint DEPTH = 16;
    constexpr uint N_THREADS = 64;
    // Size of the tile computed by each SIMD group, in 8x8 matrices.
    constexpr uint MR = 2;
    constexpr uint NR = 4;

    // Blocks of the inputs. For partial tiles this is also used for the output.
    threadgroup float block[TILE * TILE];
    threadgroup float* a_block = block;
    threadgroup float* b_block = block + TILE * DEPTH;

    uint batch = group.z;
    out += ulong(batch) * params.rows * params.cols;
    for (int dim = 0; dim < MAX_DIMS - 2; dim++) {
        uint index = batch % params.batch_shape[dim];
        a += index * params.a_batch_strides[dim];
        b += index * params.b_batch_strides[dim];
        batch /= params.batch_shape[dim];
    }

    uint first_row = group.y * TILE;
    uint first_col = group.x * TILE;
    uint n_rows = min(TILE, params.rows - first_row);
    uint n_cols = min(TILE, params.cols - first_col);
    a += first_row * params.a_strides[0];
    if (!IS_CONV) {
        b += first_col * params.b_strides[1];
    }
    out += ulong(first_row) * params.cols + first_col;

    simdgroup_float8x8 acc[MR][NR];
    for (uint r = 0; r < MR; r++) {
        for (uint c = 0; c < NR; c++) {
            acc[r][c] = simdgroup_float8x8(0.0f);
        }
    }

    for (uint k = 0; k < params.depth; k += DEPTH) {
        uint n_depth = min(DEPTH, params.depth - k);

        // Copy blocks of the inputs, using fast paths for blocks which are full
        // and have contiguous rows.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool a_full = A_ROWS_CONTIGUOUS && n_rows == TILE && n_depth == DEPTH;
        for (uint i = thread_index; i < TILE * DEPTH / 4; i += N_THREADS) {
            uint row = i / (DEPTH / 4);
            uint col = (i % (DEPTH / 4)) * 4;
            if (a_full) {
                device const float* src = a + row * params.a_strides[0] + k + col;
                float4 value = float4(*(device const packed_float4*)src);
                ((threadgroup float4*)a_block)[i] = value * params.alpha;
                continue;
            }
            float4 value = 0.0f;
            if (row < n_rows) {
                device const float* a_row = a + row * params.a_strides[0] + k * params.a_strides[1];
                value = load_row4(a_row, col, n_depth, params.a_strides[1], A_ROWS_CONTIGUOUS);
            }
            ((threadgroup float4*)a_block)[i] = value * params.alpha;
        }
        bool b_full = B_ROWS_CONTIGUOUS && n_cols == TILE && n_depth == DEPTH;
        for (uint i = thread_index; i < DEPTH * TILE / 4; i += N_THREADS) {
            uint row = i / (TILE / 4);
            uint col = (i % (TILE / 4)) * 4;
            if (IS_CONV) {
                float4 value = 0.0f;
                if (row < n_depth && col < n_cols) {
                    value = load_image4(b, k + row, first_col + col, params.cols, kernel_params.window);
                }
                ((threadgroup float4*)b_block)[i] = value;
                continue;
            }
            if (b_full) {
                device const float* src = b + (k + row) * params.b_strides[0] + col;
                ((threadgroup float4*)b_block)[i] = float4(*(device const packed_float4*)src);
                continue;
            }
            float4 value = 0.0f;
            if (row < n_depth) {
                device const float* b_row = b + ulong(k + row) * params.b_strides[0];
                value = load_row4(b_row, col, n_cols, params.b_strides[1], B_ROWS_CONTIGUOUS);
            }
            ((threadgroup float4*)b_block)[i] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint d = 0; d < DEPTH; d += 8) {
            simdgroup_float8x8 a_mat[MR];
            simdgroup_float8x8 b_mat[NR];
            for (uint r = 0; r < MR; r++) {
                simdgroup_load(a_mat[r], a_block + (simd_group * MR + r) * 8 * DEPTH + d, DEPTH);
            }
            for (uint c = 0; c < NR; c++) {
                simdgroup_load(b_mat[c], b_block + d * TILE + c * 8, TILE);
            }
            for (uint r = 0; r < MR; r++) {
                for (uint c = 0; c < NR; c++) {
                    simdgroup_multiply_accumulate(acc[r][c], a_mat[r], b_mat[c], acc[r][c]);
                }
            }
        }
    }

    if (n_rows == TILE && n_cols == TILE) {
        for (uint r = 0; r < MR; r++) {
            for (uint c = 0; c < NR; c++) {
                ulong row = (simd_group * MR + r) * 8;
                simdgroup_store(acc[r][c], out + row * params.cols + c * 8, params.cols);
            }
        }
        return;
    }

    // Copy the part of the tile that is inside the output.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < MR; r++) {
        for (uint c = 0; c < NR; c++) {
            simdgroup_store(acc[r][c], block + (simd_group * MR + r) * 8 * TILE + c * 8, TILE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_index; i < TILE * TILE; i += N_THREADS) {
        uint row = i / TILE;
        uint col = i % TILE;
        if (row < n_rows && col < n_cols) {
            out[ulong(row) * params.cols + col] = block[i];
        }
    }
}

// Number of SIMD groups in each threadgroup in `matmul_few_rows`.
constant constexpr uint FEW_ROWS_SIMD_GROUPS = 16;

// Compute `a @ b * alpha`, where `a` has few rows and either the rows or the
// columns of `b` are contiguous.
//
// Each element of `b` is used few times, so the speed depends on how fast it can
// be read. This requires many SIMD groups to be reading at once, so the depth
// dimension is divided between the SIMD groups in a threadgroup.
kernel void matmul_few_rows(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MatMulKernelParams& kernel_params [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]
) {
    constant MatMulParams& params = kernel_params.matmul;
    uint batch = group.z;
    out += (ulong(batch) * params.rows + group.y) * params.cols;
    for (int dim = 0; dim < MAX_DIMS - 2; dim++) {
        uint index = batch % params.batch_shape[dim];
        a += index * params.a_batch_strides[dim];
        b += index * params.b_batch_strides[dim];
        batch /= params.batch_shape[dim];
    }
    a += group.y * params.a_strides[0];

    if (B_ROWS_CONTIGUOUS) {
        // Each thread computes part of the sum for 4 columns.
        threadgroup float4 partial[FEW_ROWS_SIMD_GROUPS][32];

        uint col = (group.x * width + lane) * 4;
        uint n_cols = col < params.cols ? min(4u, params.cols - col) : 0;
        b += col;
        float4 acc = 0.0f;
        if (n_cols > 0) {
            uint chunk = (params.depth + FEW_ROWS_SIMD_GROUPS - 1) / FEW_ROWS_SIMD_GROUPS;
            uint end = min(params.depth, (simd_group + 1) * chunk);
            for (uint k = simd_group * chunk; k < end; k++) {
                device const float* b_row = b + ulong(k) * params.b_strides[0];
                acc += a[k * params.a_strides[1]] * load_row4(b_row, 0, n_cols, 1, true);
            }
        }
        partial[simd_group][lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_group == 0) {
            for (uint i = 1; i < FEW_ROWS_SIMD_GROUPS; i++) {
                acc += partial[i][lane];
            }
            acc *= params.alpha;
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
    if (lane == 0) {
        out[col] = acc;
    }
}
