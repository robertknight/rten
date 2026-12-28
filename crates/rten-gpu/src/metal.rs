//! Kernels which are written in the Metal Shading Language.
//!
//! These use Metal features which rten-tile doesn't support.

use crate::GpuError;
use crate::conv::Conv;
use crate::device::{BufferSlice, Grid, NativeKernel, NativeLibrary};
use crate::elementwise::{N_ARGS, UnaryOp, unary_op_constants};
use crate::encoder::Recorder;
use crate::kernels::MAX_DIMS;
use crate::matmul::{MatMul, MatMulBias};
use crate::params;
use crate::params::{AttentionParams, MatMulParams, Params, WindowParams};

/// Number of threads in a SIMD group.
const SIMD_WIDTH: usize = 32;

/// Rows and columns in the tiles computed by each threadgroup in the `matmul` kernel.
const MATMUL_TILE: [usize; 2] = [16, 32];

/// Number of rows and keys that are processed together in the `attention` kernel.
const ATTENTION_TILE: [usize; 2] = [16, 32];

/// Return the name of the kernel for attention where each head has a given size.
fn attention_kernel(depth: u32) -> Option<&'static str> {
    match depth {
        16 => Some("attention_16"),
        32 => Some("attention_32"),
        64 => Some("attention_64"),
        _ => None,
    }
}

/// Size of the blocks in the `matmul` kernel.
const MATMUL_BLOCK: usize = 8;

/// Minimum size of the part of the depth dimension which is computed by each SIMD
/// group in the `matmul` kernel, if there are several.
const MIN_MATMUL_DEPTH: usize = 32;

/// Total number of SIMD groups to use in the `matmul` kernel, if possible.
///
/// If the output has fewer tiles than this, the work for each is divided between
/// several SIMD groups.
const TARGET_MATMUL_SIMD_GROUPS: usize = 1024;

/// Return true if the `matmul_few_rows` kernel supports a matrix multiplication and is
/// expected to be faster than the `matmul` kernel.
fn use_few_rows_kernel(params: &MatMulParams) -> bool {
    let &MatMulParams {
        rows,
        cols,
        depth,
        b_strides: [b_row_stride, b_col_stride],
        ..
    } = params;
    if rows as usize >= MATMUL_BLOCK || (b_row_stride != 1 && b_col_stride != 1) {
        return false;
    }

    // The `matmul` kernel is limited by how fast `b` can be read, as long as the output is
    // large enough. `matmul_few_rows` can read it faster, but its speed is limited by
    // computation if the depth is small. These limits were measured on an M3 Pro.
    let [rows, cols, depth] = [rows, cols, depth].map(u64::from);
    let min_depth_per_row = if b_col_stride == 1 { 16 } else { 128 };
    let is_read_limited = rows == 1 || rows * min_depth_per_row <= depth;
    let has_small_output = rows * cols <= depth * 32;
    is_read_limited || has_small_output
}

/// Number of SIMD groups in each threadgroup in the `matmul_few_rows` kernel.
const FEW_ROWS_SIMD_GROUPS: usize = 16;

params! {
    /// Parameters for the `matmul` and `matmul_few_rows` kernels.
    struct MatMulKernelParams {
        matmul: MatMulParams,

        /// Parameters of the convolution, if the kernel is computing one.
        window: WindowParams,

        activation_args: [f32; N_ARGS],
    }
}

static LIBRARY: NativeLibrary = NativeLibrary { source };

/// Return the source of the kernels.
fn source() -> String {
    let mut params = vec![format!("#define MAX_DIMS {MAX_DIMS}\n")];
    MatMulKernelParams::add_definitions(&mut params);
    AttentionParams::add_definitions(&mut params);
    let unary_ops = unary_op_constants() + include_str!("metal/unary_ops.metal");
    include_str!("metal/kernels.metal")
        .replace("#include \"params.h\"", &params.concat())
        .replace("#include \"unary_ops.metal\"", &unary_ops)
}

/// A batch of attention operations, which compute
/// `out = softmax(q @ k * scale + bias) @ v * out_scale`.
///
/// The output is written contiguously. No dimensions are empty.
#[derive(Copy, Clone)]
pub(crate) struct Attention<'a> {
    pub q: BufferSlice<'a>,
    pub k: BufferSlice<'a>,
    pub v: BufferSlice<'a>,
    pub out: BufferSlice<'a>,

    /// Values to add to the scores, which can be negative infinity.
    pub bias: Option<BufferSlice<'a>>,

    /// If true, the output is zero for rows where all scores are negative infinity.
    /// Otherwise it is NaN.
    pub flush_nans: bool,
    pub params: AttentionParams,
}

/// Return true if a convolution is expected to be faster if the input is first converted to a
/// matrix.
///
/// The `matmul` kernel can read elements for a convolution from the image, but this is slower
/// than reading a matrix. The time saved is proportional to the number of output channels,
/// and the time to create the matrix is not.
pub(crate) fn use_im2col(op: &Conv) -> bool {
    // These limits were measured on an M3 Pro.
    const MIN_CHANNELS: usize = 384;
    const MIN_OUTPUT_LEN: usize = 256 * 1024;

    // Limit on the memory used for the matrix.
    const MAX_MATRIX_BYTES: usize = 256 * 1024 * 1024;

    let window = &op.params;
    let channels = (window.out_channels / op.groups) as usize;
    let positions = window.out_h as usize * window.out_w as usize;
    let depth = [
        window.in_channels,
        window.kernel_h,
        window.kernel_w,
        op.batch,
    ];
    let matrix_bytes = depth
        .iter()
        .fold(positions * size_of::<f32>(), |size, &dim| {
            size.saturating_mul(dim as usize)
        });
    channels >= MIN_CHANNELS
        && channels * positions >= MIN_OUTPUT_LEN
        && matrix_bytes <= MAX_MATRIX_BYTES
}

/// Return the version of the `matmul` kernel and the grid for matrices with a given
/// size.
///
/// `flags` specifies the layout of the inputs and the operations to combine with the matmul.
fn matmul_kernel(
    flags: i32,
    rows: u32,
    cols: u32,
    depth: u32,
    batch: usize,
) -> (NativeKernel, Grid) {
    let [rows, cols, depth] = [rows, cols, depth].map(|size| size as usize);
    let [tile_rows, tile_cols] = MATMUL_TILE;
    let groups = [cols.div_ceil(tile_cols), rows.div_ceil(tile_rows), batch];

    let n_groups = groups.iter().product::<usize>().max(1);
    let max_simd_groups = TARGET_MATMUL_SIMD_GROUPS
        .div_ceil(n_groups)
        .min(depth / MIN_MATMUL_DEPTH);
    let (name, n_simd_groups) = match max_simd_groups {
        0..=1 => ("matmul_1", 1),
        2..=3 => ("matmul_2", 2),
        _ => ("matmul_4", 4),
    };

    let small_output = rows < tile_rows || cols < tile_cols;
    let partial_depth = !depth.is_multiple_of(MATMUL_BLOCK);
    let kernel = NativeKernel {
        library: &LIBRARY,
        name,
        variant: flags | (small_output as i32 * 8) | (partial_depth as i32 * 16),
    };
    (
        kernel,
        Grid::Tiles {
            count: groups,
            threads: n_simd_groups * SIMD_WIDTH,
        },
    )
}

/// Return the flags for the bias, addend and activation in matmul kernels.
fn combined_op_flags(
    bias: Option<MatMulBias>,
    addend: Option<BufferSlice>,
    activation: UnaryOp,
) -> i32 {
    let bias = match bias {
        Some(MatMulBias::Rows(_)) => 32,
        Some(MatMulBias::Columns(_)) => 64,
        None => 0,
    };
    bias | ((addend.is_some() as i32) << 7) | (activation.code() << 8)
}

/// Return true if [`matmul`] supports an input with a given size and `[row, column]` strides.
pub(crate) fn supports_matrix(rows: usize, cols: usize, strides: [usize; 2]) -> bool {
    rows.min(cols) < MATMUL_BLOCK || strides.contains(&1)
}

/// Multiply matrices. This does nothing if the output is empty.
///
/// # Safety
///
/// See [`matmul`](crate::matmul::matmul).
pub(crate) unsafe fn matmul(rec: &mut Recorder, op: &MatMul) -> Result<(), GpuError> {
    let params = MatMulKernelParams {
        matmul: op.params,
        window: WindowParams::default(),
        activation_args: op.activation.args(),
    };
    let MatMulParams {
        rows,
        cols,
        depth,
        b_strides: [_, b_col_stride],
        ..
    } = op.params;
    // Pass any buffer in place of the bias and addend if they are not used.
    let bias = match op.bias {
        Some(MatMulBias::Rows(bias) | MatMulBias::Columns(bias)) => bias,
        None => op.a,
    };
    let buffers = [op.a, op.b, bias, op.addend.unwrap_or(op.a), op.out];
    let variant =
        op.params.contiguous_rows() | combined_op_flags(op.bias, op.addend, op.activation);
    let batch = op.params.batch_size();

    if use_few_rows_kernel(&op.params) {
        // Number of columns computed by each threadgroup.
        let group_cols = if b_col_stride == 1 {
            4 * SIMD_WIDTH
        } else {
            FEW_ROWS_SIMD_GROUPS
        };
        let groups = [(cols as usize).div_ceil(group_cols), rows as usize, batch];
        let grid = Grid::Tiles {
            count: groups,
            threads: FEW_ROWS_SIMD_GROUPS * SIMD_WIDTH,
        };
        let kernel = NativeKernel {
            library: &LIBRARY,
            name: "matmul_few_rows",
            variant,
        };
        // Safety: The caller ensures that this is safe.
        return unsafe {
            rec.commands
                .dispatch_native(&kernel, &buffers, params.as_bytes(), grid)
        };
    }

    let (kernel, grid) = matmul_kernel(variant, rows, cols, depth, batch);
    // Safety: The caller ensures that this is safe.
    unsafe {
        rec.commands
            .dispatch_native(&kernel, &buffers, params.as_bytes(), grid)
    }
}

/// Compute a convolution without creating a matrix for the input. This does nothing if the
/// output is empty.
///
/// # Safety
///
/// See [`conv`](crate::conv::conv).
pub(crate) unsafe fn conv(rec: &mut Recorder, op: &Conv) -> Result<(), GpuError> {
    let &Conv {
        batch,
        groups,
        params: window,
        ..
    } = op;
    let rows = window.out_channels / groups;
    let cols = window.out_h * window.out_w;
    let group_in_channels = window.in_channels / groups;
    let depth = group_in_channels * window.kernel_h * window.kernel_w;
    let in_len = window.in_h * window.in_w;
    let params = MatMulKernelParams {
        matmul: MatMulParams {
            alpha: 1.,
            rows,
            cols,
            depth,
            a_strides: [depth, 1],
            b_strides: [0, 0],
            batch_shape: [groups, batch, 1],
            a_batch_strides: [rows * depth, 0, 0],
            b_batch_strides: [group_in_channels * in_len, window.in_channels * in_len, 0],
        },
        window,
        activation_args: op.activation.args(),
    };
    let n_matrices = batch as usize * groups as usize;
    let flags = 1 | 4 | combined_op_flags(op.bias.map(MatMulBias::Rows), op.addend, op.activation);
    let (kernel, grid) = matmul_kernel(flags, rows, cols, depth, n_matrices);
    // Pass any buffer in place of the bias and addend if they are not used.
    let buffers = [
        op.weights,
        op.input,
        op.bias.unwrap_or(op.weights),
        op.addend.unwrap_or(op.weights),
        op.out,
    ];
    // Safety: The caller ensures that this is safe.
    unsafe {
        rec.commands
            .dispatch_native(&kernel, &buffers, params.as_bytes(), grid)
    }
}

/// Return true if [`attention`] supports inputs with the given layout, and is expected to be
/// faster than separate operations.
pub(crate) fn use_attention(params: &AttentionParams) -> bool {
    attention_kernel(params.depth).is_some()
        && params.rows as usize >= ATTENTION_TILE[0]
        && params.keys as usize >= ATTENTION_TILE[1]
        && params.has_contiguous_inputs()
}

/// Compute attention.
///
/// Fails if [`use_attention`] returns false.
///
/// # Safety
///
/// The requirements for buffers are the same as for
/// [`Commands::dispatch`](crate::Commands::dispatch). The inputs, output and bias must be inside
/// the buffers.
pub(crate) unsafe fn attention(rec: &mut Recorder, op: &Attention) -> Result<(), GpuError> {
    let params = &op.params;
    let name = attention_kernel(params.depth)
        .filter(|_| use_attention(params))
        .ok_or(GpuError::Unsupported("attention with these shapes"))?;
    let kernel = NativeKernel {
        library: &LIBRARY,
        name,
        variant: (params.q_strides[1] == 1) as i32
            | ((params.k_strides[1] == 1) as i32) << 1
            | ((params.v_strides[1] == 1) as i32) << 2
            | (op.bias.is_some() as i32) << 3
            | (op.flush_nans as i32) << 4,
    };
    let groups = [
        (params.rows as usize).div_ceil(ATTENTION_TILE[0]),
        params.batch_size(),
        1,
    ];
    // Pass any buffer in place of the bias if there isn't one.
    let buffers = [op.q, op.k, op.v, op.bias.unwrap_or(op.q), op.out];
    let grid = Grid::Tiles {
        count: groups,
        threads: SIMD_WIDTH,
    };
    // Safety: The caller ensures that this is safe.
    unsafe {
        rec.commands
            .dispatch_native(&kernel, &buffers, params.as_bytes(), grid)
    }
}
