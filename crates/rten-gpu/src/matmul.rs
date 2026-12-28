//! Matrix multiplication.

use rten_tile::Language;

use crate::GpuError;
use crate::device::{BlasLayout, BlasMatMul, BlasMatrix, Grid};
use crate::elementwise::{UnaryFn, UnaryOp};
use crate::encoder::Encoder;
use crate::metal;
use crate::params::{AttentionParams, MatMulParams};
use crate::tensor::Tensor;
use crate::tiles::{
    BiasType, MatMulOutput, MatMulOutputParams, TileMatMul, TileMatMulParams, TiledMatMul,
};

/// How to compute matrix multiplications, and operations which use them.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum MatMulMethod {
    /// Use the kernels in [`crate::metal`].
    Metal,

    /// Use the backend's BLAS library.
    Blas,

    /// Use a kernel which is written using rten-tile.
    #[cfg_attr(not(feature = "testing"), expect(dead_code))]
    Tiles(TileMatMul),
}

impl MatMulMethod {
    /// Return true if [`matmul`] supports an input with a given size and `[row, column]`
    /// strides.
    pub fn supports_matrix(self, rows: usize, cols: usize, strides: [usize; 2]) -> bool {
        match self {
            Self::Metal | Self::Tiles(_) => metal::supports_matrix(rows, cols, strides),
            Self::Blas => blas_layout(rows, cols, strides).is_some(),
        }
    }

    /// Return true if attention with the given parameters should be computed by
    /// [`metal::attention`], instead of separate operations.
    pub fn use_attention(self, params: &AttentionParams) -> bool {
        self == Self::Metal && metal::use_attention(params)
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct MatMulOptions {
    pub method: MatMulMethod,

    /// Whether [`MatMulMethod::Blas`] can round inputs to the TF32 format.
    pub tf32: bool,
}

impl MatMulOptions {
    /// Return options with the method which is expected to be fastest.
    pub fn for_language(language: Language) -> MatMulOptions {
        MatMulOptions {
            method: match language {
                Language::Metal => MatMulMethod::Metal,
                Language::Cuda => MatMulMethod::Blas,
            },
            tf32: false,
        }
    }
}

/// Contiguous values to add to the output of a matrix multiplication. These are the
/// same for every matrix in the batch.
#[derive(Copy, Clone)]
pub(crate) enum MatMulBias<'a> {
    /// Contains an element to add to each row.
    Rows(&'a Tensor),

    /// Contains an element to add to each column.
    Columns(&'a Tensor),
}

/// A batch of matrix multiplications which compute
/// `out = activation(a @ b * alpha + bias + addend)`.
///
/// The output is written contiguously. If the depth is zero, `a @ b` is filled with
/// zeros.
#[derive(Copy, Clone)]
pub(crate) struct MatMul<'a> {
    pub a: &'a Tensor,
    pub b: &'a Tensor,
    pub out: &'a Tensor,

    pub bias: Option<MatMulBias<'a>>,

    /// Contiguous tensor with the same shape as the output, which is added to it before
    /// applying the activation.
    pub addend: Option<&'a Tensor>,

    /// Operation to apply to the output, or [`UnaryOp::Identity`] if there isn't one.
    pub activation: UnaryOp,
    pub params: MatMulParams,
}

/// Multiply matrices. This does nothing if the output is empty.
///
/// Fails if [`MatMulMethod::supports_matrix`] returns false for an input.
///
/// # Safety
///
/// The matrices, bias and addend must be inside the tensors.
pub(crate) unsafe fn matmul(
    enc: &mut Encoder,
    options: MatMulOptions,
    op: &MatMul,
) -> Result<(), GpuError> {
    match options.method {
        // Safety: This has the same requirements.
        MatMulMethod::Metal => unsafe { metal::matmul(enc, op) },
        MatMulMethod::Blas => {
            matmul_with_blas(enc, op, options.tf32)?;
            finish_matmul(enc, op)
        }
        MatMulMethod::Tiles(implementation) => matmul_with_tiles(enc, op, implementation),
    }
}

/// Return the layout to use for a matrix in a BLAS library, if it supports the strides.
fn blas_layout(
    rows: usize,
    cols: usize,
    [row_stride, col_stride]: [usize; 2],
) -> Option<BlasLayout> {
    let layout = |transposed, leading_dim| {
        Some(BlasLayout {
            transposed,
            leading_dim,
        })
    };

    // The strides of an empty matrix don't matter.
    if rows == 0 || cols == 0 {
        return layout(false, cols.max(1));
    }

    // The stride of a dimension with one element doesn't matter.
    if col_stride == 1 || cols == 1 {
        if rows == 1 {
            return layout(false, cols);
        } else if row_stride >= cols {
            return layout(false, row_stride);
        }
    }
    if row_stride == 1 || rows == 1 {
        if cols == 1 {
            return layout(true, rows);
        } else if col_stride >= rows {
            return layout(true, col_stride);
        }
    }
    None
}

/// Set the output of a matrix multiplication to `a @ b * alpha`, using a BLAS library.
///
/// This does nothing if the output is empty.
fn matmul_with_blas(enc: &mut Encoder, op: &MatMul, tf32: bool) -> Result<(), GpuError> {
    let params = &op.params;
    let [rows, cols, depth] = [params.rows, params.cols, params.depth].map(|size| size as usize);
    if rows == 0 || cols == 0 || params.batch_size() == 0 {
        return Ok(());
    }
    let layout = |rows, cols, strides: [u32; 2]| {
        blas_layout(rows, cols, strides.map(|stride| stride as usize))
            .ok_or(GpuError::Unsupported("matrix strides"))
    };
    let a_layout = layout(rows, depth, params.a_strides)?;
    let b_layout = layout(depth, cols, params.b_strides)?;

    // Use one command for each entry in the outer batch dimensions.
    let [batch, outer_shape @ ..] = params.batch_shape.map(|size| size as usize);
    for outer in 0..outer_shape.iter().product() {
        let indices = [outer % outer_shape[0], outer / outer_shape[0]];
        let matrix = |layout, [batch_stride, outer_strides @ ..]: [u32; 3]| BlasMatrix {
            offset: (indices.iter().zip(outer_strides))
                .map(|(index, stride)| index * stride as usize)
                .sum(),
            layout,
            batch_stride: batch_stride as usize,
        };
        let blas_op = BlasMatMul {
            a: matrix(a_layout, params.a_batch_strides),
            b: matrix(b_layout, params.b_batch_strides),
            out_offset: outer * batch * rows * cols,
            alpha: params.alpha,
            rows,
            cols,
            depth,
            batch,
            tf32,
        };
        enc.blas_matmul(&blas_op, [op.a, op.b], op.out)?;
    }
    Ok(())
}

/// Return the type of a bias and its tensor.
///
/// If there isn't a bias, this returns `unused`. Kernels need a tensor for each argument, but
/// don't read this one.
fn bias_tensor<'a>(bias: Option<MatMulBias<'a>>, unused: &'a Tensor) -> (BiasType, &'a Tensor) {
    match bias {
        Some(MatMulBias::Rows(bias)) => (BiasType::Rows, bias),
        Some(MatMulBias::Columns(bias)) => (BiasType::Columns, bias),
        None => (BiasType::None, unused),
    }
}

/// Apply the bias, addend and activation of a matrix multiplication to its output, which
/// must contain `a @ b * alpha`.
///
/// This does nothing if there are none of these.
fn finish_matmul(enc: &mut Encoder, op: &MatMul) -> Result<(), GpuError> {
    if op.bias.is_none() && op.addend.is_none() && op.activation == UnaryOp::Identity {
        return Ok(());
    }
    let (bias_type, bias) = bias_tensor(op.bias, op.out);
    let kernel = MatMulOutput {
        bias: bias_type,
        has_addend: op.addend.is_some(),
        activation: UnaryFn(op.activation),
    };
    let MatMulParams { rows, cols, .. } = op.params;
    let params = MatMulOutputParams {
        rows,
        cols,
        args: op.activation.args(),
    };
    let grid = Grid::Elements([cols as usize, rows as usize, op.params.batch_size()]);
    let inputs = [op.out, bias, op.addend.unwrap_or(op.out)];
    // Safety: Each thread reads and then writes one element of the output.
    unsafe { enc.dispatch_in_place(&kernel, &inputs, op.out, &params, grid) }
}

/// Compute a matrix multiplication using a kernel which is written using rten-tile.
///
/// This does nothing if the output is empty.
fn matmul_with_tiles(
    enc: &mut Encoder,
    op: &MatMul,
    implementation: TileMatMul,
) -> Result<(), GpuError> {
    let (bias_type, bias) = bias_tensor(op.bias, op.a);
    let [rows, cols] = [op.params.rows, op.params.cols].map(|size| size as usize);
    let tile = implementation.tile_size(rows, cols);
    let kernel = TiledMatMul {
        tile,
        a_contiguous: op.params.a_strides.map(|stride| stride == 1),
        b_contiguous: op.params.b_strides.map(|stride| stride == 1),
        bias: bias_type,
        has_addend: op.addend.is_some(),
        activation: UnaryFn(op.activation),
    };
    let params = TileMatMulParams {
        matmul: op.params,
        args: op.activation.args(),
    };
    let layout = tile.layout();
    let [tile_rows, tile_cols] = layout.tile();
    let grid = Grid::Tiles {
        count: [
            cols.div_ceil(tile_cols),
            rows.div_ceil(tile_rows),
            op.params.batch_size(),
        ],
        threads: layout.threads(),
    };
    let inputs = [op.a, op.b, bias, op.addend.unwrap_or(op.a)];
    enc.dispatch(&kernel, &inputs, op.out, &params, grid)
}
