//! Matrix multiplication.

use rten_gpu::{BlasLayout, BlasMatMul, BlasMatrix, Encoder, GpuError, Grid, KernelFormat, Tensor};
use rten_tile::{Language, MatrixLayout};

use crate::elementwise::{UnaryFn, UnaryOp};
use crate::params::{AttentionParams, MatMulParams};
use crate::tiles::{
    BiasType, MatMulOutput, MatMulOutputParams, OutputOps, TileMatMul, TileMatMulParams, TileSize,
    TiledAttention, TiledMatMul,
};

/// Minimum number of rows and columns for which matrices should have contiguous rows or columns.
const MIN_CONTIGUOUS_SIZE: usize = 8;

/// How to compute matrix multiplications, and operations which use them.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum MatMulMethod {
    /// Use the backend's BLAS library.
    Blas,

    /// Use a kernel which computes tiles of the output.
    Tiles(TileMatMul),
}

impl MatMulMethod {
    /// Return true if [`matmul`] supports an input with a given size and `[row, column]`
    /// strides.
    pub fn supports_matrix(self, rows: usize, cols: usize, strides: [usize; 2]) -> bool {
        match self {
            // Any strides work, but loading elements which are not contiguous is slow.
            Self::Tiles(_) => rows.min(cols) < MIN_CONTIGUOUS_SIZE || strides.contains(&1),
            Self::Blas => blas_layout(rows, cols, strides).is_some(),
        }
    }

    /// Return true if attention with the given parameters should be computed by [`attention`],
    /// instead of separate operations.
    pub fn use_attention(self, params: &AttentionParams) -> bool {
        self.attention_tiles().attention_tile_size(params).is_some()
    }

    /// Return the type of tiles to use for attention.
    pub fn attention_tiles(self) -> TileMatMul {
        match self {
            Self::Tiles(implementation) => implementation,
            Self::Blas => TileMatMul::Shared,
        }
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
    pub fn for_format(format: KernelFormat) -> MatMulOptions {
        MatMulOptions {
            method: match format {
                KernelFormat::Source(Language::Metal) => MatMulMethod::Tiles(TileMatMul::Blocks),
                KernelFormat::Source(Language::Cuda) => MatMulMethod::Blas,
                KernelFormat::SpirV => MatMulMethod::Tiles(TileMatMul::SmallShared),
                KernelFormat::Recorded => MatMulMethod::Tiles(TileMatMul::Shared),
            },
            tf32: false,
        }
    }
}

/// Contiguous values to add to the output of a matrix multiplication. These are the
/// same for every matrix in the batch.
#[derive(Clone)]
pub(crate) enum Bias {
    /// Contains an element to add to each row.
    Rows(Tensor),

    /// Contains an element to add to each column.
    Columns(Tensor),
}

impl Bias {
    pub fn tensor(&self) -> &Tensor {
        match self {
            Self::Rows(bias) | Self::Columns(bias) => bias,
        }
    }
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

    pub bias: Option<&'a Bias>,

    /// Contiguous tensor with the same shape as the output, which is added to it before
    /// applying the activation.
    pub addend: Option<&'a Tensor>,

    /// Operation to apply to the output, or [`UnaryOp::Identity`] if there isn't one.
    pub activation: UnaryOp,
    pub params: MatMulParams,
}

/// Multiply matrices. This does nothing if the output is empty.
///
/// Fails if the matrices, bias or addend are not inside the tensors, or
/// [`MatMulMethod::supports_matrix`] returns false for an input.
pub(crate) fn matmul(
    enc: &mut Encoder,
    options: MatMulOptions,
    op: &MatMul,
) -> Result<(), GpuError> {
    match options.method {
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

impl<'a> MatMul<'a> {
    fn output_ops(&self) -> OutputOps {
        OutputOps {
            bias: match self.bias {
                Some(Bias::Rows(_)) => BiasType::Rows,
                Some(Bias::Columns(_)) => BiasType::Columns,
                None => BiasType::None,
            },
            has_addend: self.addend.is_some(),
            activation: UnaryFn(self.activation),
        }
    }

    /// Return the bias and addend, or `unused` in place of those which don't exist. Kernels need
    /// a tensor for each argument, but don't read these.
    fn output_inputs(&self, unused: &'a Tensor) -> [&'a Tensor; 2] {
        let bias = self.bias.map(|bias| bias.tensor());
        [bias, self.addend].map(|input| input.unwrap_or(unused))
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
    let kernel = MatMulOutput {
        output: op.output_ops(),
    };
    let MatMulParams { rows, cols, .. } = op.params;
    let params = MatMulOutputParams {
        rows,
        cols,
        args: op.activation.args(),
    };
    let grid = Grid::Elements([cols as usize, rows as usize, op.params.batch_size()]);
    let [bias, addend] = op.output_inputs(op.out);
    let inputs = [op.out, bias, addend];
    // Safety: Each thread reads and then writes one element of the output.
    unsafe { enc.dispatch_in_place(&kernel, &inputs, op.out, &params, grid) }
}

/// Return whether the elements of each column, and of each row, are contiguous.
fn is_contiguous(strides: [u32; 2]) -> [bool; 2] {
    strides.map(|stride| stride == 1)
}

/// Compute a matrix multiplication using a kernel.
///
/// This does nothing if the output is empty.
fn matmul_with_tiles(
    enc: &mut Encoder,
    op: &MatMul,
    implementation: TileMatMul,
) -> Result<(), GpuError> {
    let tile = implementation.tile_size(&op.params);
    let kernel = TiledMatMul {
        tile,
        a_contiguous: is_contiguous(op.params.a_strides),
        b_contiguous: is_contiguous(op.params.b_strides),
        output: op.output_ops(),
    };
    let params = TileMatMulParams {
        matmul: op.params,
        args: op.activation.args(),
    };
    let [bias, addend] = op.output_inputs(op.a);
    let inputs = [op.a, op.b, bias, addend];
    enc.dispatch(
        &kernel,
        &inputs,
        op.out,
        &params,
        matmul_grid(tile, &op.params),
    )
}

/// Return the grid for a matrix multiplication which uses tiles with a given size.
pub(crate) fn matmul_grid(tile: TileSize, params: &MatMulParams) -> Grid {
    let size = [params.rows, params.cols];
    tile_grid(tile.layout(), size, params.batch_size())
}

/// Return the grid for a batch of matrices with `[rows, cols]` elements.
fn tile_grid(layout: MatrixLayout, size: [u32; 2], batch: usize) -> Grid {
    let [rows, cols] = [0, 1].map(|dim| (size[dim] as usize).div_ceil(layout.tile()[dim]));
    Grid::Tiles([cols, rows, batch])
}

/// A batch of attention operations, which compute
/// `out = softmax(q @ k * scale + bias) @ v * out_scale`.
///
/// The output is written contiguously.
#[derive(Copy, Clone)]
pub(crate) struct Attention<'a> {
    pub q: &'a Tensor,
    pub k: &'a Tensor,
    pub v: &'a Tensor,
    pub out: &'a Tensor,

    /// Values to add to the scores, which can be negative infinity.
    pub bias: Option<&'a Tensor>,

    /// If true, the output is zero for rows where all scores are negative infinity.
    /// Otherwise it is NaN.
    pub flush_nans: bool,
    pub params: AttentionParams,
}

/// Compute attention.
///
/// Fails if [`MatMulMethod::use_attention`] returns false.
pub(crate) fn attention(
    enc: &mut Encoder,
    options: MatMulOptions,
    op: &Attention,
) -> Result<(), GpuError> {
    let params = &op.params;
    let tile = (options.method.attention_tiles())
        .attention_tile_size(params)
        .ok_or(GpuError::Unsupported("attention with these shapes"))?;
    let kernel = TiledAttention {
        tile,
        q_contiguous: is_contiguous(params.q_strides),
        k_contiguous: is_contiguous(params.k_strides),
        v_contiguous: is_contiguous(params.v_strides),
        has_bias: op.bias.is_some(),
        flush_nans: op.flush_nans,
    };
    let grid = tile_grid(
        tile.layout(),
        [params.rows, params.depth],
        params.batch_size(),
    );
    // Pass any tensor in place of the bias if there isn't one.
    let inputs = [op.q, op.k, op.v, op.bias.unwrap_or(op.q)];
    enc.dispatch(&kernel, &inputs, op.out, params, grid)
}
