//! Convolutions.

use rten_gpu::{Encoder, GpuError, Grid, KernelCall, Tensor};

use crate::algorithms::matmul::{Bias, MatMul, MatMulMethod, MatMulOptions, matmul, matmul_grid};
use crate::algorithms::winograd::{conv_winograd, use_winograd};
use crate::kernels::images::Im2Col;
use crate::kernels::matmul::{
    BiasType, MatMulInputs, OutputOps, TileConvParams, TileMatMul, TiledConv,
};
use crate::kernels::old_elementwise::UnaryInputs;
use crate::kernels::params::{MatMulParams, WindowParams};
use crate::options::UnaryOp;
use crate::shape::to_u32;

/// A 2D convolution.
///
/// The input and weights must be contiguous, and the output is written
/// contiguously. The number of weights must fit in a `u32`.
#[derive(Copy, Clone)]
pub(crate) struct Conv<'a> {
    pub input: &'a Tensor,
    pub weights: &'a Tensor,
    pub out: &'a Tensor,

    /// Contiguous values to add to each output channel. This must be `None` if there
    /// are several groups.
    pub bias: Option<&'a Tensor>,

    /// Contiguous tensor with the same shape as the output, which is added to it before
    /// applying the activation.
    pub addend: Option<&'a Tensor>,

    /// Operation to apply to the output, or [`UnaryOp::Identity`] if there isn't one.
    pub activation: UnaryOp,
    pub batch: u32,

    /// Number of groups. This must not be zero, and must divide the number of input
    /// and output channels.
    pub groups: u32,
    pub params: WindowParams,
}

/// Compute a convolution. This does nothing if the output is empty.
///
/// Fails if the input, weights, bias or addend are not inside the tensors.
pub(crate) fn conv(enc: &mut Encoder, options: MatMulOptions, op: &Conv) -> Result<(), GpuError> {
    if use_winograd(op.batch, op.groups, &op.params) {
        return conv_winograd(enc, options, op);
    }
    // The weights are empty if the input has no channels or the size of the kernel is zero.
    let is_empty = op.weights.is_empty();
    match options.method {
        MatMulMethod::Tiles(implementation) if !is_empty && !use_im2col(op) => {
            conv_direct(enc, implementation, op)
        }
        _ => conv_with_im2col(enc, options, op),
    }
}

/// Return true if a convolution is expected to be faster if the input is first converted to a
/// matrix.
///
/// Reading elements of the matrix from the image is slower than reading a matrix. The time saved
/// is proportional to the number of output channels, and the time to create the matrix is not.
fn use_im2col(op: &Conv) -> bool {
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

/// Compute a convolution without creating a matrix for the input. This does nothing if the output
/// is empty.
fn conv_direct(enc: &mut Encoder, implementation: TileMatMul, op: &Conv) -> Result<(), GpuError> {
    let &Conv {
        batch,
        groups,
        params: window,
        ..
    } = op;
    let rows = window.out_channels / groups;
    let group_in_channels = window.in_channels / groups;
    let depth = group_in_channels * window.kernel_h * window.kernel_w;
    let in_len = window.in_h * window.in_w;
    let matmul = MatMulParams {
        alpha: 1.,
        rows,
        cols: window.out_h * window.out_w,
        depth,
        a_strides: [depth, 1],
        b_strides: [0, 0],
        batch_shape: [groups, batch, 1],
        a_batch_strides: [rows * depth, 0, 0],
        b_batch_strides: [group_in_channels * in_len, window.in_channels * in_len, 0],
    };
    let params = TileConvParams {
        matmul,
        window: WindowParams {
            in_channels: group_in_channels,
            ..window
        },
        args: op.activation.args(),
    };
    let tile = implementation.tile_size(&matmul);
    let kernel = TiledConv {
        tile,
        kernel: [window.kernel_h, window.kernel_w],
        output: OutputOps {
            bias: match op.bias {
                Some(_) => BiasType::Rows,
                None => BiasType::None,
            },
            has_addend: op.addend.is_some(),
            activation: op.activation.without_args(),
        },
    };
    let inputs = MatMulInputs {
        a: op.weights,
        b: op.input,
        bias: op.bias,
        addend: op.addend,
    };
    enc.dispatch(
        &KernelCall::new(&kernel, inputs, &params),
        op.out,
        matmul_grid(tile, &matmul),
    )
}

/// Compute a convolution using a matrix multiplication.
///
/// This creates a matrix for each group, with a column for each output position that
/// contains the input elements for that position. It does nothing if the output is
/// empty.
fn conv_with_im2col(enc: &mut Encoder, options: MatMulOptions, op: &Conv) -> Result<(), GpuError> {
    let &Conv {
        batch,
        groups,
        params: window,
        ..
    } = op;
    let rows = window.out_channels / groups;
    let cols = window.out_h * window.out_w;
    if batch == 0 || rows == 0 || cols == 0 {
        return Ok(());
    }
    let kernel_len = window.kernel_h * window.kernel_w;
    let depth = window.in_channels / groups * kernel_len;

    let matrix_len = depth as usize * cols as usize;
    let image_len = matrix_len * groups as usize;

    // The kernel uses 32-bit integers for the indices of elements.
    to_u32(image_len * batch as usize)?;
    let input_shape = [batch, window.in_channels, window.in_h, window.in_w];
    to_u32(input_shape.map(|size| size as usize).iter().product())?;

    let columns = &enc.alloc(&[image_len, batch as usize])?;
    let grid = Grid::Elements([
        cols as usize,
        kernel_len as usize,
        batch as usize * window.in_channels as usize,
    ]);
    enc.dispatch(
        &KernelCall::new(&Im2Col, UnaryInputs { a: op.input }, &window),
        columns,
        grid,
    )?;

    let bias = op.bias.cloned().map(Bias::Rows);
    let product = MatMul {
        a: op.weights,
        b: columns,
        out: op.out,
        bias: bias.as_ref(),
        addend: op.addend,
        activation: op.activation,
        params: MatMulParams {
            alpha: 1.,
            rows,
            cols,
            depth,
            a_strides: [depth, 1],
            b_strides: [cols, 1],
            batch_shape: [groups, batch, 1],
            a_batch_strides: [rows * depth, 0, 0],
            b_batch_strides: [to_u32(matrix_len)?, to_u32(image_len)?, 0],
        },
    };
    matmul(enc, options, &product)
}
