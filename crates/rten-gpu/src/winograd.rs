//! Fast convolutions with 3x3 kernels.
//!
//! The output is divided into 4x4 tiles. For each one, the part of the input that it depends
//! on is transformed into 36 values per channel. These are multiplied by weights which have
//! been transformed in a similar way, and the products are transformed into output elements.
//! This uses a quarter of the multiplications of a direct convolution, not including the
//! transforms.

use crate::GpuError;
use crate::device::{BufferSlice, Commands, Conv, Device, Grid, MatMul};
use crate::elementwise::UnaryOp;
use crate::encoder::BufferPool;
use crate::interface::{
    MatMulParams, WINOGRAD_INPUT, WINOGRAD_OUTPUT, WINOGRAD_WEIGHTS, WinogradParams,
};
use crate::kernels::to_u32;
use crate::util::conv_with_im2col;

/// Flag for the kernel which transforms the output, indicating that there is a bias.
pub(crate) const WINOGRAD_HAS_BIAS: i32 = 1;

/// Flag for the kernel which transforms the output, indicating that there is a tensor to add
/// to the output.
pub(crate) const WINOGRAD_HAS_ADDEND: i32 = 2;

/// Size of tiles in the output.
const TILE_SIZE: u32 = 4;

/// Number of elements in a transformed tile.
const TRANSFORMED_LEN: usize = 36;

/// Size in bytes of the transformed tiles that are processed at once, unless there are fewer
/// than [`MIN_CHUNK_TILES`]. This is rounded up to include whole rows of tiles.
///
/// The transformed tiles are larger than the input and output. If they fit in the GPU's
/// cache, this avoids being limited by the memory's bandwidth. On an M3 Pro, a convolution
/// of a 512x512 image with 64 channels is 1.4x faster than if all tiles are processed at
/// once.
const CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Minimum number of tiles to process at once. This gives the GPU enough to do in parallel.
const MIN_CHUNK_TILES: usize = 128;

/// Return the number of tiles in each dimension of an image.
fn tile_counts(op: &Conv) -> [u32; 2] {
    [op.params.out_h, op.params.out_w].map(|size| size.div_ceil(TILE_SIZE))
}

/// Return true if [`conv_winograd`] supports a convolution and is expected to be faster
/// than computing it directly.
pub fn use_winograd(op: &Conv) -> bool {
    let params = &op.params;
    let is_supported = op.groups == 1
        && [params.kernel_h, params.kernel_w] == [3, 3]
        && [params.stride_y, params.stride_x] == [1, 1]
        && [params.dilation_y, params.dilation_x] == [1, 1];
    if !is_supported {
        return false;
    }

    // Compare the multiplications which are avoided with the cost of the transforms. The
    // cost for the weights doesn't depend on the number of tiles, and the cost for the input
    // and output depends on the number of channels in each. The costs are relative to the
    // time saved per tile, input channel and output channel, as measured on an M3 Pro.
    const WEIGHTS_COST: f64 = 27.;
    const TILES_COST: f64 = 14.;
    let [tiles_h, tiles_w] = tile_counts(op).map(f64::from);
    let n_tiles = f64::from(op.batch) * tiles_h * tiles_w;
    let in_channels = f64::from(params.in_channels);
    let out_channels = f64::from(params.out_channels);
    let n_weights = in_channels * out_channels;
    n_tiles * n_weights
        > WEIGHTS_COST * n_weights + TILES_COST * n_tiles * (in_channels + out_channels)
}

/// Compute a convolution using Winograd's algorithm if this is expected to be faster, or a
/// matrix multiplication otherwise.
///
/// # Safety
///
/// See [`Commands::conv`].
pub unsafe fn conv_with_matmul(
    commands: &mut dyn Commands,
    device: &dyn Device,
    op: &Conv,
    pool: &mut BufferPool,
) -> Result<(), GpuError> {
    // Safety: These have the same requirements.
    unsafe {
        if use_winograd(op) {
            conv_winograd(commands, device, op, pool)
        } else {
            conv_with_im2col(commands, device, op, pool)
        }
    }
}

/// Compute a convolution for which [`use_winograd`] returns true.
///
/// The transformed weights are not stored for later use, as they are four times larger than
/// the originals.
///
/// # Safety
///
/// See [`Commands::conv`].
unsafe fn conv_winograd(
    commands: &mut dyn Commands,
    device: &dyn Device,
    op: &Conv,
    pool: &mut BufferPool,
) -> Result<(), GpuError> {
    let window = &op.params;
    let [in_channels, out_channels] =
        [window.in_channels, window.out_channels].map(|size| size as usize);
    let [tiles_h, tiles_w] = tile_counts(op);
    let total_tiles = op.batch as usize * tiles_h as usize * tiles_w as usize;
    // Kernels use 32-bit integers for the indices of elements.
    to_u32(total_tiles)?;

    let tile_bytes = in_channels.max(out_channels) * TRANSFORMED_LEN * size_of::<f32>();
    let chunk_tiles = (CHUNK_BYTES / tile_bytes)
        .max(MIN_CHUNK_TILES)
        .next_multiple_of(tiles_w as usize)
        .min(total_tiles);

    let weights_len = in_channels * out_channels;
    let mut buffers = Vec::new();
    for matrix_len in [
        weights_len,
        in_channels * chunk_tiles,
        out_channels * chunk_tiles,
    ] {
        let len = matrix_len * TRANSFORMED_LEN;
        to_u32(len)?;
        buffers.push(pool.alloc(device, len * size_of::<f32>())?);
    }
    let [weights, input, products] = [0, 1, 2].map(|i| BufferSlice {
        buffer: buffers[i].as_ref(),
        byte_offset: 0,
    });

    let mut params = WinogradParams {
        in_channels: window.in_channels,
        out_channels: window.out_channels,
        in_h: window.in_h,
        in_w: window.in_w,
        out_h: window.out_h,
        out_w: window.out_w,
        pad_top: window.pad_top,
        pad_left: window.pad_left,
        tiles_h,
        tiles_w,
        first_tile: 0,
        n_tiles: 0,
        args: op.activation.args(),
    };
    let grid = Grid::Elements([in_channels, out_channels, 1]);
    // Safety: `weights` has 36 elements for each position in the grid, and is kept alive by
    // `pool`. The caller ensures that `op.weights` is valid.
    unsafe { WINOGRAD_WEIGHTS.dispatch(commands, 0, [op.weights, weights], &params, grid) }?;

    let output_variant = (op.bias.is_some() as i32 * WINOGRAD_HAS_BIAS)
        | (op.addend.is_some() as i32 * WINOGRAD_HAS_ADDEND)
        | (op.activation.code() << 8);
    // Pass any buffer in place of the bias and addend if they are not used.
    let bias = op.bias.unwrap_or(op.input);
    let addend = op.addend.unwrap_or(op.input);
    for first_tile in (0..total_tiles).step_by(chunk_tiles) {
        let n_tiles = chunk_tiles.min(total_tiles - first_tile);
        params.first_tile = first_tile as u32;
        params.n_tiles = n_tiles as u32;
        let matmul = MatMul {
            a: weights,
            b: input,
            out: products,
            bias: None,
            addend: None,
            activation: UnaryOp::Identity,
            params: MatMulParams {
                alpha: 1.,
                rows: window.out_channels,
                cols: params.n_tiles,
                depth: window.in_channels,
                a_strides: [window.in_channels, 1],
                b_strides: [params.n_tiles, 1],
                batch_shape: [TRANSFORMED_LEN as u32, 1, 1],
                a_batch_strides: [weights_len as u32, 0, 0],
                b_batch_strides: [window.in_channels * params.n_tiles, 0, 0],
            },
        };
        let input_grid = Grid::Elements([n_tiles, in_channels, 1]);
        let output_grid = Grid::Elements([n_tiles, out_channels, 1]);
        let output_buffers = [products, bias, addend, op.out];
        // Safety: `input` and `products` have 36 elements for each position in the grids, and
        // are kept alive by `pool`. Kernels only access parts of tiles which are inside the
        // images. The caller ensures that the other buffers are valid.
        unsafe {
            WINOGRAD_INPUT.dispatch(commands, 0, [op.input, input], &params, input_grid)?;
            commands.matmul(&matmul, pool)?;
            WINOGRAD_OUTPUT.dispatch(
                commands,
                output_variant,
                output_buffers,
                &params,
                output_grid,
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::use_winograd;
    use crate::device::{Buffer, BufferSlice, Conv};
    use crate::elementwise::UnaryOp;
    use crate::interface::WindowParams;

    #[derive(Debug)]
    struct EmptyBuffer;

    impl Buffer for EmptyBuffer {
        fn byte_len(&self) -> usize {
            0
        }
    }

    #[test]
    fn test_use_winograd() {
        struct Case {
            channels: [u32; 2],
            size: u32,
            kernel_w: u32,
            groups: u32,
            stride: u32,
            expected: bool,
        }

        let default = Case {
            channels: [64, 64],
            size: 56,
            kernel_w: 3,
            groups: 1,
            stride: 1,
            expected: false,
        };
        let cases = [
            Case {
                expected: true,
                ..default
            },
            // Unsupported parameters.
            Case {
                kernel_w: 4,
                ..default
            },
            Case {
                groups: 2,
                ..default
            },
            Case {
                stride: 2,
                ..default
            },
            // Cases where transforming the weights is too expensive.
            Case {
                channels: [512, 512],
                size: 16,
                ..default
            },
            Case { size: 0, ..default },
            // Cases where transforming the input and output is too expensive.
            Case {
                channels: [16, 16],
                size: 512,
                ..default
            },
            Case {
                channels: [64, 1],
                size: 512,
                ..default
            },
        ];
        for Case {
            channels: [in_channels, out_channels],
            size,
            kernel_w,
            groups,
            stride,
            expected,
        } in cases
        {
            let buffer = BufferSlice {
                buffer: &EmptyBuffer,
                byte_offset: 0,
            };
            let op = Conv {
                input: buffer,
                weights: buffer,
                out: buffer,
                bias: None,
                addend: None,
                activation: UnaryOp::Identity,
                batch: 1,
                groups,
                params: WindowParams {
                    in_channels,
                    out_channels,
                    out_h: size,
                    out_w: size,
                    kernel_h: 3,
                    kernel_w,
                    stride_y: stride,
                    stride_x: stride,
                    dilation_y: 1,
                    dilation_x: 1,
                    ..Default::default()
                },
            };
            assert_eq!(
                use_winograd(&op),
                expected,
                "{in_channels} -> {out_channels}, size {size}"
            );
        }
    }
}
