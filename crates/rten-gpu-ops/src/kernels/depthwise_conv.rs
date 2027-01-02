//! Depthwise convolutions.

use rten_gpu_kernel::grid::{BlockDim, Coord};
use rten_gpu_kernel::{
    Fields, KernelBuilder, KernelTemplate, Param, Recorder, Size, Slots, Stored, Varying, inputs,
    params,
};

use super::old_elementwise::{apply_unary, load_args};
use super::params::WindowParams;
use crate::options::{N_ARGS, UnaryOp};

/// Height and width of the tiles that each thread computes in depthwise convolutions.
pub(crate) const DEPTHWISE_TILE: [usize; 2] = [2, 4];

/// Size of the largest kernel for which depthwise convolutions use tiles.
pub(crate) const DEPTHWISE_MAX_TILED_KERNEL: usize = 7;

inputs! {
    /// Inputs of [`DepthwiseConv`].
    pub(crate) struct DepthwiseConvInputs<T> {
        pub a: T,
        pub weights: T,
        pub bias: Option<T>,
    }
}

params! {
    /// Parameters for [`DepthwiseConv`].
    pub(crate) struct DepthwiseConvParams {
        pub window: WindowParams,

        /// Additional parameters used by some activations. See [`UnaryOp::args`].
        pub args: [f32; N_ARGS],
    }
}

/// The height and width of images.
type ImageSize = [Size; 2];

/// Return the sizes and strides of the rows and columns of an image.
pub(super) fn image_dims([height, width]: ImageSize) -> [[Size; 2]; 2] {
    [[height, width], [width, 1.into()]]
}

/// Return the position of an element of a window in an input image.
///
/// `params` contains the stride, dilation and padding. See [`window_y`] and [`window_x`]. This wraps
/// if the position is less than zero.
pub(super) fn window_position<'r>(
    r: &'r Recorder,
    out: Varying<'r, u32>,
    kernel: Varying<'r, u32>,
    params: [Param<u32>; 3],
) -> Varying<'r, u32> {
    let [stride, dilation, padding] = params.map(|param| r.param(param));
    out * stride + kernel * dilation - padding
}

/// Return the parameters for [`window_position`] in the Y dimension.
pub(super) fn window_y(p: Fields<WindowParams>) -> [Param<u32>; 3] {
    [p.stride_y, p.dilation_y, p.pad_top]
}

/// Return the parameters for [`window_position`] in the X dimension.
pub(super) fn window_x(p: Fields<WindowParams>) -> [Param<u32>; 3] {
    [p.stride_x, p.dilation_x, p.pad_left]
}

/// Apply a convolution where each output channel has one input channel.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DepthwiseConv {
    /// Height and width of the kernel, if each thread computes several outputs. The strides
    /// and dilations must be one in that case.
    pub tiled_kernel: Option<usize>,
    pub has_bias: bool,
    pub activation: UnaryOp<()>,
}

impl KernelTemplate for DepthwiseConv {
    const NAME: &'static str = "conv_depthwise";
    type Inputs = DepthwiseConvInputs;
    type Params = DepthwiseConvParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let in_size = [p.window.in_h, p.window.in_w].map(Size::from);
        let [out_h, out_w] = [p.window.out_h, p.window.out_w].map(Size::from);
        let ([kernel_h, kernel_w], [grid_w, grid_h], [tile_h, tile_w]) = match self.tiled_kernel {
            Some(size) => (
                [Size::from(size as u32); 2],
                [Size::LAUNCH; 2],
                DEPTHWISE_TILE,
            ),
            None => (
                [p.window.kernel_h, p.window.kernel_w].map(Size::from),
                [out_w, out_h],
                [1, 1],
            ),
        };
        let [in_channels, out_channels] = [p.window.in_channels, p.window.out_channels];
        let grid = k.grid([grid_w, grid_h, out_channels.into(), Size::LAUNCH]);
        let [x, y, channel, batch] = grid.coords();

        let in_len = in_size[0] * in_size[1];
        let [rows, cols] = image_dims(in_size);
        let a = grid.indexed_input(
            inputs.a,
            &[(batch, in_len * in_channels)],
            [[in_channels.into(), in_len], rows, cols],
        );
        let weights = grid.indexed_input(
            inputs.weights,
            &[(channel, kernel_h * kernel_w)],
            image_dims([kernel_h, kernel_w]),
        );
        let bias = grid.input(inputs.bias, [0, 0, 1, 0]);

        let out_len = out_h * out_w;
        let out = grid.block_output(
            &[(channel, out_len), (batch, out_len * out_channels)],
            [
                BlockDim::tiled(y, tile_h as u32, out_h, out_w),
                BlockDim::tiled(x, tile_w as u32, out_w, 1),
            ],
        );

        let activation = load_args(r, self.activation, p.args);
        out.store(|c| {
            // The number of output channels is a multiple of the number of input channels.
            let in_channel = channel.position(r) * r.param(in_channels) / r.param(out_channels);
            let load = |y, x| a.load_or([in_channel, y, x], 0.0);
            // Return a function which finishes computing the elements of a block.
            let finish = |sums: Vec<Vec<Varying<'r, f32>>>| {
                move |[y, x]: [usize; 2]| {
                    let mut sum = sums[y][x];
                    if self.has_bias {
                        sum = sum + bias.load(c);
                    }
                    apply_unary(activation, sum)
                }
            };

            let Some(size) = self.tiled_kernel else {
                let sum = r.sum_over(r.size_value(kernel_h), |ky| {
                    let in_y = window_position(r, y.position(r), ky, window_y(p.window));
                    r.sum_over(r.size_value(kernel_w), |kx| {
                        let in_x = window_position(r, x.position(r), kx, window_x(p.window));
                        load(in_y, in_x) * weights.load_clamped([ky, kx])
                    })
                });
                return finish(vec![vec![sum]]);
            };

            let index = |i: usize| r.constant(i as u32).to_varying();
            let first =
                |coord: Coord, len: usize, pad| coord.position(r) * index(len) - r.param(pad);
            let first_y = first(y, tile_h, p.window.pad_top);
            let first_x = first(x, tile_w, p.window.pad_left);

            // Process one row of the input at a time, to limit how many values are used at once.
            let mut kernel_rows: Vec<Vec<_>> = Vec::new();
            let mut sums = vec![vec![None; tile_w]; tile_h];
            for in_y in 0..tile_h + size - 1 {
                let input_y = first_y + index(in_y);
                let row: Vec<_> = (0..tile_w + size - 1)
                    .map(|in_x| load(input_y, first_x + index(in_x)))
                    .collect();
                if in_y < size {
                    let load_weight = |x| weights.load_clamped([index(in_y), index(x)]);
                    kernel_rows.push((0..size).map(load_weight).collect());
                }
                for (out_y, sums) in sums.iter_mut().enumerate() {
                    let kernel_row = in_y.checked_sub(out_y).and_then(|y| kernel_rows.get(y));
                    for (kernel_x, weight) in kernel_row.into_iter().flatten().enumerate() {
                        for (out_x, sum) in sums.iter_mut().enumerate() {
                            let x = row[out_x + kernel_x];
                            *sum = Some(match *sum {
                                Some(sum) => x.mul_add(*weight, sum),
                                None => x * *weight,
                            });
                        }
                    }
                }
            }
            let sums = sums.into_iter().map(|row| {
                let row = row.into_iter();
                row.map(|sum| sum.expect("kernel is empty")).collect()
            });
            finish(sums.collect())
        })
    }
}
