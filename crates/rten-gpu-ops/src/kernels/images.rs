//! Operations on batches of images.

use rten_gpu_kernel::args::InputSlot;
use rten_gpu_kernel::grid::{BlockDim, Coord, Grid, IndexedInput};
use rten_gpu_kernel::{
    Fields, KernelBuilder, KernelTemplate, Output, Param, Recorder, Size, Slots, Stored, Varying,
    inputs, params,
};

use super::elementwise::{UnaryInputs, apply_unary, load_args};
use crate::elementwise::{N_ARGS, UnaryOp};
use crate::ops::{DEPTHWISE_TILE, PoolOp};
use crate::params::WindowParams;

inputs! {
    /// Inputs of [`Col2Im`].
    pub(crate) struct Col2ImInputs<T> {
        pub a: T,
        pub bias: Option<T>,
    }

    /// Inputs of [`DepthwiseConv`].
    pub(crate) struct DepthwiseConvInputs<T> {
        pub a: T,
        pub weights: T,
        pub bias: Option<T>,
    }

    /// Inputs of [`GridSample`].
    pub(crate) struct GridSampleInputs<T> {
        pub a: T,
        pub coords: T,
    }
}

params! {
    /// Parameters for [`DepthwiseConv`].
    pub(crate) struct DepthwiseConvParams {
        pub window: WindowParams,

        /// Additional parameters used by some activations. See [`UnaryOp::args`].
        pub args: [f32; N_ARGS],
    }

    /// The input coordinate for output coordinate `i` is `i * scale + offset`.
    pub(crate) struct ResizeParams {
        pub in_h: u32,
        pub in_w: u32,
        pub out_h: u32,
        pub out_w: u32,
        pub scale_y: f32,
        pub scale_x: f32,
        pub offset_y: f32,
        pub offset_x: f32,

        /// Coefficient for cubic interpolation. See [`Interpolation::Cubic`].
        pub cubic_coeff: f32,
    }

    pub(crate) struct GridSampleParams {
        pub channels: u32,
        pub in_h: u32,
        pub in_w: u32,
        pub out_h: u32,
        pub out_w: u32,

        /// Values which convert a coordinate in `[0, 1]` to a position in pixels.
        pub scale_y: f32,
        pub scale_x: f32,
        pub offset: f32,
    }
}

/// The height and width of images.
type ImageSize = [Size; 2];

/// Return the sizes and strides of the rows and columns of an image.
pub(super) fn image_dims([height, width]: ImageSize) -> [[Size; 2]; 2] {
    [[height, width], [width, 1.into()]]
}

/// Declare the input of a kernel which loads the pixels of images. `image` is the dimension of the
/// grid which contains the index of the image.
fn image_input<'r>(
    slot: InputSlot,
    grid: Grid<'r, 3>,
    image: Coord,
    size: ImageSize,
) -> IndexedInput<'r, f32, 2> {
    grid.indexed_input(slot, &[(image, size[0] * size[1])], image_dims(size))
}

/// Declare the output of a kernel which computes the pixels of images. The first two dimensions
/// of the grid are X and Y.
fn image_output<'r>(grid: Grid<'r, 3>, [height, width]: ImageSize) -> Output<'r> {
    grid.output([1.into(), width, height * width])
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

/// Copy the elements in each position of a window to the columns of a matrix.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Im2Col;

impl KernelTemplate for Im2Col {
    const NAME: &'static str = "im2col";
    type Inputs = UnaryInputs;
    type Params = WindowParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let in_size = [p.in_h, p.in_w].map(Size::from);
        let [out_h, out_w] = [p.out_h, p.out_w].map(Size::from);
        let [kernel_h, kernel_w] = [p.kernel_h, p.kernel_w].map(Size::from);
        let [rows, cols] = [kernel_h * kernel_w, out_h * out_w];
        let grid = k.grid([cols, rows, Size::LAUNCH]);
        let [col, row, image] = grid.coords();
        let a = image_input(inputs.a, grid, image, in_size);
        let out = grid.output([1.into(), cols, rows * cols]);

        out.store(|_| {
            let [row, col] = [row, col].map(|coord| coord.position(r));
            let [out_w, kernel_w] = [out_w, kernel_w].map(|size| r.size_value(size));
            let y = window_position(r, col / out_w, row / kernel_w, window_y(p));
            let x = window_position(r, col % out_w, row % kernel_w, window_x(p));
            a.load_or([y, x], 0.0)
        })
    }
}

/// Add the columns of a matrix to each position of a window in the output. This is the
/// opposite of [`Im2Col`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Col2Im {
    pub has_bias: bool,
}

impl KernelTemplate for Col2Im {
    const NAME: &'static str = "col2im";
    type Inputs = Col2ImInputs;
    type Params = WindowParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let [in_h, in_w] = [p.in_h, p.in_w].map(Size::from);
        let [out_h, out_w] = [p.out_h, p.out_w].map(Size::from);
        let [kernel_h, kernel_w] = [p.kernel_h, p.kernel_w].map(Size::from);
        let channels = p.out_channels;
        let grid = k.grid([out_w, out_h, channels.into(), Size::LAUNCH]);
        let [x, y, channel, batch] = grid.coords();
        let kernel_stride = kernel_h * kernel_w * in_h * in_w;
        let a = grid.indexed_input(
            inputs.a,
            &[(channel, kernel_stride), (batch, kernel_stride * channels)],
            [
                [kernel_h, kernel_w * in_h * in_w],
                [kernel_w, in_h * in_w],
                [in_h, in_w],
                [in_w, 1.into()],
            ],
        );
        let bias = grid.input(inputs.bias, [0, 0, 1, 0]);
        let out_len = out_h * out_w;
        let out = grid.output([1.into(), out_w, out_len, out_len * channels]);

        out.store(|c| {
            // Return the last input which contributes to the output, the position in the kernel where
            // it does, and an upper bound for the number of inputs.
            let find_inputs = |out: Coord, pad, stride, kernel_len| {
                let [pad, stride] = [pad, stride].map(|param| r.param(param));
                let position = out.position(r) + pad;
                let count = (r.size_value(kernel_len) + stride - r.constant(1)) / stride;
                let last = position / stride;
                (last, position - last * stride, stride, count)
            };
            let (last_y, first_ky, stride_y, count_y) =
                find_inputs(y, p.pad_top, p.stride_y, kernel_h);
            let (last_x, first_kx, stride_x, count_x) =
                find_inputs(x, p.pad_left, p.stride_x, kernel_w);
            let mut sum = r.sum_over(count_y, |i| {
                let [kernel_y, in_y] = [first_ky + i * stride_y, last_y - i];
                r.sum_over(count_x, |j| {
                    a.load_or([kernel_y, first_kx + j * stride_x, in_y, last_x - j], 0.0)
                })
            });
            if self.has_bias {
                sum = sum + bias.load(c);
            }
            sum
        })
    }
}

/// Compute the maximum or average of each position of a window. The dilations must be one.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Pool {
    pub op: PoolOp,
}

impl KernelTemplate for Pool {
    const NAME: &'static str = "pool";
    type Inputs = UnaryInputs;
    type Params = WindowParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let in_size = [p.in_h, p.in_w].map(Size::from);
        let out_size = [p.out_h, p.out_w].map(Size::from);
        let kernel_size = [p.kernel_h, p.kernel_w].map(Size::from);
        let grid = k.grid([out_size[1], out_size[0], Size::LAUNCH]);
        let [out_x, out_y, image] = grid.coords();
        let a = image_input(inputs.a, grid, image, in_size);
        let out = image_output(grid, out_size);

        out.store(|_| {
            // Return the first position in a dimension, starting from the padding.
            let start = |out: Coord, stride| out.position(r) * r.param(stride);
            let start_y = start(out_y, p.stride_y);
            let start_x = start(out_x, p.stride_x);
            let [pad_y, pad_x] = [p.pad_top, p.pad_left].map(|param| r.param(param));
            let (first_y, first_x) = (start_y - pad_y, start_x - pad_x);
            let [count_y, count_x] = kernel_size.map(|size| r.size_value(size));
            let sum = || {
                r.sum_over(count_y, |ky| {
                    let y = first_y + ky;
                    r.sum_over(count_x, |kx| a.load_or([y, first_x + kx], 0.0))
                })
            };
            match self.op {
                PoolOp::Max => r.max_over(count_y, |ky| {
                    let y = first_y + ky;
                    r.max_over(count_x, |kx| a.load_or([y, first_x + kx], f32::MIN))
                }),
                PoolOp::Average => {
                    // Return the number of positions in a dimension that are inside the input.
                    let count_inside = |start: Varying<'r, u32>, count, pad, size: Size| {
                        let end = (start + count).min(pad + r.size_value(size));
                        let start = start.lt(pad).select(pad, start);
                        (end - start).to_f32()
                    };
                    let rows = count_inside(start_y, count_y, pad_y, in_size[0]);
                    let cols = count_inside(start_x, count_x, pad_x, in_size[1]);
                    sum() / (rows * cols)
                }
                PoolOp::AverageWithPadding => sum() / (count_y * count_x).to_f32(),
            }
        })
    }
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
        let [kernel_h, kernel_w] = match self.tiled_kernel {
            Some(size) => [Size::from(size as u32); 2],
            None => [p.window.kernel_h, p.window.kernel_w].map(Size::from),
        };
        let [in_channels, out_channels] = [p.window.in_channels, p.window.out_channels];
        let [grid_w, grid_h] = match self.tiled_kernel {
            Some(_) => [Size::LAUNCH; 2],
            None => [out_w, out_h],
        };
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

        let [tile_h, tile_w] = match self.tiled_kernel {
            Some(_) => DEPTHWISE_TILE,
            None => [1, 1],
        };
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

/// Interpolate between two values.
fn lerp<'r>(
    a: Varying<'r, f32>,
    b: Varying<'r, f32>,
    weight: Varying<'r, f32>,
) -> Varying<'r, f32> {
    a * (1.0 - weight) + b * weight
}

/// Compute the sum of `values` multiplied by `weights`.
fn weighted_sum<'r, const N: usize>(
    values: [Varying<'r, f32>; N],
    weights: [Varying<'r, f32>; N],
) -> Varying<'r, f32> {
    std::iter::zip(values, weights)
        .map(|(value, weight)| value * weight)
        .reduce(|sum, x| sum + x)
        .unwrap()
}

/// Resize images using bilinear or bicubic interpolation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Resize {
    pub cubic: bool,
}

impl KernelTemplate for Resize {
    const NAME: &'static str = "resize";
    type Inputs = UnaryInputs;
    type Params = ResizeParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let in_size = [p.in_h, p.in_w].map(Size::from);
        let out_size = [p.out_h, p.out_w].map(Size::from);
        let grid = k.grid([out_size[1], out_size[0], Size::LAUNCH]);
        let [x, y, image] = grid.coords();
        let a = image_input(inputs.a, grid, image, in_size);
        let out = image_output(grid, out_size);

        if self.cubic {
            return out.store(|_| {
                let coeff = r.param(p.cubic_coeff);
                // Return the input positions to combine, and their weights.
                let samples = |out: Coord, size: Size, scale, offset| {
                    let [scale, offset] = [scale, offset].map(|param| r.param(param));
                    let max = (r.size_value(size) - r.constant(1)).to_f32();
                    let position = out.position(r).to_f32() * scale + offset;
                    let start = position.floor();
                    let frac = position - start;
                    let positions = [-1.0, 0.0, 1.0, 2.0]
                        .map(|offset| (start + offset).max(0.0).min(max).to_u32());

                    // Weights for positions which are at most 1 away, and between 1 and 2 away.
                    let near = |dist: Varying<'r, f32>| {
                        let [two, three] = [2.0, 3.0].map(|x| r.constant(x));
                        (dist * (coeff + two) - (coeff + three)) * dist * dist + 1.0
                    };
                    let far =
                        |dist: Varying<'r, f32>| (((dist - 5.0) * dist + 8.0) * dist - 4.0) * coeff;
                    let weights = [
                        far(frac + 1.0),
                        near(frac),
                        near(1.0 - frac),
                        far(2.0 - frac),
                    ];
                    (positions, weights)
                };
                let (ys, y_weights) = samples(y, in_size[0], p.scale_y, p.offset_y);
                let (xs, x_weights) = samples(x, in_size[1], p.scale_x, p.offset_x);
                let rows = ys.map(|y| weighted_sum(xs.map(|x| a.load_clamped([y, x])), x_weights));
                weighted_sum(rows, y_weights)
            });
        }

        out.store(|_| {
            // Return the input positions to interpolate between, and the weight of the second one.
            let positions = |out: Coord, size: Size, scale, offset| {
                let [scale, offset] = [scale, offset].map(|param| r.param(param));
                let max = (r.size_value(size) - r.constant(1)).to_f32();
                let position = out.position(r).to_f32() * scale + offset;
                let position = position.max(0.0).min(max);
                let start = position.to_u32();
                ([start, start + 1], position - start.to_f32())
            };
            let ([y0, y1], weight_y) = positions(y, in_size[0], p.scale_y, p.offset_y);
            let ([x0, x1], weight_x) = positions(x, in_size[1], p.scale_x, p.offset_x);
            let load_row = |y| lerp(a.load_clamped([y, x0]), a.load_clamped([y, x1]), weight_x);
            lerp(load_row(y0), load_row(y1), weight_y)
        })
    }
}

/// Sample images at positions in `coords`, using bilinear interpolation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GridSample;

impl KernelTemplate for GridSample {
    const NAME: &'static str = "grid_sample";
    type Inputs = GridSampleInputs;
    type Params = GridSampleParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let in_size = [p.in_h, p.in_w].map(Size::from);
        let [out_h, out_w] = [p.out_h, p.out_w].map(Size::from);
        let channels = p.channels;
        let grid = k.grid([out_w, out_h, channels.into(), Size::LAUNCH]);
        let [x, y, channel, batch] = grid.coords();
        let in_len = in_size[0] * in_size[1];
        let a = grid.indexed_input(
            inputs.a,
            &[(channel, in_len), (batch, in_len * channels)],
            image_dims(in_size),
        );
        let coords: IndexedInput<f32, 1> = grid.indexed_input(
            inputs.coords,
            &[(x, 2.into()), (y, out_w * 2), (batch, out_h * out_w * 2)],
            [[2.into(), 1.into()]],
        );
        let out_len = out_h * out_w;
        let out = grid.output([1.into(), out_w, out_len, out_len * channels]);

        out.store(|_| {
            // Return the position and weight of the pixel before a coordinate.
            let position = |index: u32, scale, size: Size| {
                let coord = coords.load_clamped([r.constant(index).to_varying()]);
                let [scale, offset] = [scale, p.offset].map(|param| r.param(param));
                let position = (coord + 1.0) * 0.5 * scale + offset;
                // Limit this to a range that includes positions where all pixels are outside.
                let end = r.size_value(size).to_f32() + r.constant(1.0);
                let position = position.max(-2.0).min(end);
                let start = position.floor();
                (start.to_u32(), position - start)
            };
            let (x, weight_x) = position(0, p.scale_x, in_size[1]);
            let (y, weight_y) = position(1, p.scale_y, in_size[0]);
            let load_row = |y| {
                let [left, right] = [x, x + 1].map(|x| a.load_or([y, x], 0.0));
                left + (right - left) * weight_x
            };
            let [top, bottom] = [y, y + 1].map(load_row);
            top + (bottom - top) * weight_y
        })
    }
}
