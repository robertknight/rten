//! Convolutions.

use crate::GpuError;
use crate::device::Grid;
use crate::elementwise::UnaryOp;
use crate::encoder::Encoder;
use crate::kernels::to_u32;
use crate::matmul::{MatMul, MatMulBias, MatMulMethod, MatMulOptions, matmul};
use crate::metal;
use crate::params::{MatMulParams, WindowParams};
use crate::tensor::Tensor;
use crate::tiles::Im2Col;
use crate::winograd::{conv_winograd, use_winograd};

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
/// # Safety
///
/// The input, weights, output, bias and addend must be inside the tensors.
pub(crate) unsafe fn conv(
    enc: &mut Encoder,
    options: MatMulOptions,
    op: &Conv,
) -> Result<(), GpuError> {
    if use_winograd(op) {
        conv_winograd(enc, options, op)
    } else if options.method == MatMulMethod::Metal && !metal::use_im2col(op) {
        // Safety: This has the same requirements.
        unsafe { metal::conv(enc, op) }
    } else {
        // Safety: This has the same requirements.
        unsafe { conv_with_im2col(enc, options, op) }
    }
}

/// Compute a convolution using a matrix multiplication.
///
/// This creates a matrix for each group, with a column for each output position that
/// contains the input elements for that position. It does nothing if the output is
/// empty.
///
/// # Safety
///
/// See [`conv`].
unsafe fn conv_with_im2col(
    enc: &mut Encoder,
    options: MatMulOptions,
    op: &Conv,
) -> Result<(), GpuError> {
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
    enc.dispatch(&Im2Col, &[op.input], columns, &window, grid)?;

    let product = MatMul {
        a: op.weights,
        b: columns,
        out: op.out,
        bias: op.bias.map(MatMulBias::Rows),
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
    // Safety: The parameters match the size of `columns`. The caller ensures that the
    // other tensors are valid.
    unsafe { matmul(enc, options, &product) }
}
