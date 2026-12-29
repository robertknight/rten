//! Operations on batches of images.

use rten_gpu::{TileOp, params};
use rten_tile::{
    BlockDim, Coord, Grid, IndexedInput, KernelBuilder, Output, Recorder, Size, Stored, Tile,
};

use super::elementwise::{apply_unary, op_args};
use crate::elementwise::{N_ARGS, UnaryFn};
use crate::kernels::{DEPTHWISE_TILE, PoolOp};
use crate::params::WindowParams;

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

/// Return the parameters that contain a height and width.
pub(super) fn image_size(r: &Recorder, names: [&'static str; 2]) -> ImageSize {
    names.map(|name| r.param(name).into())
}

/// Return the sizes and strides of the rows and columns of an image.
pub(super) fn image_dims([height, width]: ImageSize) -> [[Size; 2]; 2] {
    [[height, width], [width, 1.into()]]
}

/// Declare the input of a kernel which loads the pixels of images. `image` is the dimension of the
/// grid which contains the index of the image.
fn image_input<'r>(grid: Grid<'r, 3>, image: Coord, size: ImageSize) -> IndexedInput<'r, f32, 2> {
    grid.indexed_input("a", &[(image, size[0] * size[1])], image_dims(size))
}

/// Declare the output of a kernel which computes the pixels of images. The first two dimensions
/// of the grid are X and Y.
fn image_output<'r>(grid: Grid<'r, 3>, [height, width]: ImageSize) -> Output<'r> {
    grid.output("result", [1.into(), width, height * width])
}

/// Return the position of an element of a window in an input image.
///
/// This wraps if the position is less than zero.
pub(super) fn window_position<'r>(
    r: &'r Recorder,
    out: Tile<'r, u32>,
    kernel: Tile<'r, u32>,
    [stride, dilation, padding]: [&'static str; 3],
) -> Tile<'r, u32> {
    let [stride, dilation, padding] =
        [stride, dilation, padding].map(|name| r.size_value(r.param(name)));
    out * stride + kernel * dilation - padding
}

/// Names of parameters in [`WindowParams`] for [`window_position`].
const WINDOW_Y: [&str; 3] = ["stride_y", "dilation_y", "pad_top"];
const WINDOW_X: [&str; 3] = ["stride_x", "dilation_x", "pad_left"];

/// Names of the same parameters for kernels where the [`WindowParams`] field is named `window`.
pub(super) const NESTED_WINDOW_Y: [&str; 3] =
    ["window.stride_y", "window.dilation_y", "window.pad_top"];
pub(super) const NESTED_WINDOW_X: [&str; 3] =
    ["window.stride_x", "window.dilation_x", "window.pad_left"];

/// Copy the elements in each position of a window to the columns of a matrix.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Im2Col;

impl TileOp for Im2Col {
    const NAME: &'static str = "im2col";
    type Params = WindowParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let in_size = image_size(r, ["in_h", "in_w"]);
        let [out_h, out_w] = image_size(r, ["out_h", "out_w"]);
        let [kernel_h, kernel_w] = image_size(r, ["kernel_h", "kernel_w"]);
        let [rows, cols] = [kernel_h * kernel_w, out_h * out_w];
        let grid = k.grid([cols, rows, Size::LAUNCH]);
        let [col, row, image] = grid.coords();
        let a = image_input(grid, image, in_size);
        let out = grid.output("result", [1.into(), cols, rows * cols]);

        out.store(|_| {
            let [row, col] = [row, col].map(|coord| coord.position(r));
            let [out_w, kernel_w] = [out_w, kernel_w].map(|size| r.size_value(size));
            let y = window_position(r, col / out_w, row / kernel_w, WINDOW_Y);
            let x = window_position(r, col % out_w, row % kernel_w, WINDOW_X);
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

impl TileOp for Col2Im {
    const NAME: &'static str = "col2im";
    type Params = WindowParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let [in_h, in_w] = image_size(r, ["in_h", "in_w"]);
        let [out_h, out_w] = image_size(r, ["out_h", "out_w"]);
        let [kernel_h, kernel_w] = image_size(r, ["kernel_h", "kernel_w"]);
        let channels = r.param("out_channels");
        let grid = k.grid([out_w, out_h, channels.into(), Size::LAUNCH]);
        let [x, y, channel, batch] = grid.coords();
        let kernel_stride = kernel_h * kernel_w * in_h * in_w;
        let a = grid.indexed_input(
            "a",
            &[(channel, kernel_stride), (batch, kernel_stride * channels)],
            [
                [kernel_h, kernel_w * in_h * in_w],
                [kernel_w, in_h * in_w],
                [in_h, in_w],
                [in_w, 1.into()],
            ],
        );
        let bias = grid.input("bias", [0, 0, 1, 0]);
        let out_len = out_h * out_w;
        let out = grid.output("result", [1.into(), out_w, out_len, out_len * channels]);

        out.store(|c| {
            // Return the last input which contributes to the output, the position in the kernel where
            // it does, and an upper bound for the number of inputs.
            let find_inputs = |out: Coord, pad, stride, kernel_len| {
                let [pad, stride] = [pad, stride].map(|name| r.size_value(r.param(name)));
                let position = out.position(r) + pad;
                let count = (r.size_value(kernel_len) + stride - r.constant(1)) / stride;
                let last = position / stride;
                (last, position - last * stride, stride, count)
            };
            let (last_y, first_ky, stride_y, count_y) =
                find_inputs(y, "pad_top", "stride_y", kernel_h);
            let (last_x, first_kx, stride_x, count_x) =
                find_inputs(x, "pad_left", "stride_x", kernel_w);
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

impl TileOp for Pool {
    const NAME: &'static str = "pool";
    type Params = WindowParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let in_size = image_size(r, ["in_h", "in_w"]);
        let out_size = image_size(r, ["out_h", "out_w"]);
        let kernel_size = image_size(r, ["kernel_h", "kernel_w"]);
        let grid = k.grid([out_size[1], out_size[0], Size::LAUNCH]);
        let [out_x, out_y, image] = grid.coords();
        let a = image_input(grid, image, in_size);
        let out = image_output(grid, out_size);

        out.store(|_| {
            // Return the first position in a dimension, starting from the padding.
            let start = |out: Coord, stride| out.position(r) * r.size_value(r.param(stride));
            let start_y = start(out_y, "stride_y");
            let start_x = start(out_x, "stride_x");
            let [pad_y, pad_x] = ["pad_top", "pad_left"].map(|name| r.size_value(r.param(name)));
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
                    let count_inside = |start: Tile<'r, u32>, count, pad, size: Size| {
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
    pub activation: UnaryFn,
}

impl TileOp for DepthwiseConv {
    const NAME: &'static str = "conv_depthwise";
    type Params = DepthwiseConvParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let in_size = image_size(r, ["window.in_h", "window.in_w"]);
        let [out_h, out_w] = image_size(r, ["window.out_h", "window.out_w"]);
        let [kernel_h, kernel_w] = match self.tiled_kernel {
            Some(size) => [Size::from(size as u32); 2],
            None => image_size(r, ["window.kernel_h", "window.kernel_w"]),
        };
        let [in_channels, out_channels] =
            ["window.in_channels", "window.out_channels"].map(|name| r.param(name));
        let [grid_w, grid_h] = match self.tiled_kernel {
            Some(_) => [Size::LAUNCH; 2],
            None => [out_w, out_h],
        };
        let grid = k.grid([grid_w, grid_h, out_channels.into(), Size::LAUNCH]);
        let [x, y, channel, batch] = grid.coords();

        let in_len = in_size[0] * in_size[1];
        let [rows, cols] = image_dims(in_size);
        let a = grid.indexed_input(
            "a",
            &[(batch, in_len * in_channels)],
            [[in_channels.into(), in_len], rows, cols],
        );
        let weights = grid.indexed_input(
            "weights",
            &[(channel, kernel_h * kernel_w)],
            image_dims([kernel_h, kernel_w]),
        );
        let bias = grid.input("bias", [0, 0, 1, 0]);

        let [tile_h, tile_w] = match self.tiled_kernel {
            Some(_) => DEPTHWISE_TILE,
            None => [1, 1],
        };
        let out_len = out_h * out_w;
        let out = grid.block_output(
            "result",
            &[(channel, out_len), (batch, out_len * out_channels)],
            [
                BlockDim::tiled(y, tile_h as u32, out_h, out_w),
                BlockDim::tiled(x, tile_w as u32, out_w, 1),
            ],
        );

        let args = op_args(r);
        out.store(|c| {
            // The number of output channels is a multiple of the number of input channels.
            let in_channel =
                channel.position(r) * r.size_value(in_channels) / r.size_value(out_channels);
            let load = |y, x| a.load_or([in_channel, y, x], 0.0);
            // Return a function which finishes computing the elements of a block.
            let finish = |sums: Vec<Vec<Tile<'r, f32>>>| {
                move |[y, x]: [usize; 2]| {
                    let mut sum = sums[y][x];
                    if self.has_bias {
                        sum = sum + bias.load(c);
                    }
                    apply_unary(self.activation, sum, args)
                }
            };

            let Some(size) = self.tiled_kernel else {
                let sum = r.sum_over(r.size_value(kernel_h), |ky| {
                    let in_y = window_position(r, y.position(r), ky, NESTED_WINDOW_Y);
                    r.sum_over(r.size_value(kernel_w), |kx| {
                        let in_x = window_position(r, x.position(r), kx, NESTED_WINDOW_X);
                        load(in_y, in_x) * weights.load_clamped([ky, kx])
                    })
                });
                return finish(vec![vec![sum]]);
            };

            let index = |i: usize| r.constant(i as u32).to_tile();
            let first = |coord: Coord, len: usize, pad| {
                coord.position(r) * index(len) - r.size_value(r.param(pad))
            };
            let first_y = first(y, tile_h, "window.pad_top");
            let first_x = first(x, tile_w, "window.pad_left");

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
fn lerp<'r>(a: Tile<'r, f32>, b: Tile<'r, f32>, weight: Tile<'r, f32>) -> Tile<'r, f32> {
    a * (1.0 - weight) + b * weight
}

/// Resize images using bilinear interpolation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ResizeLinear;

impl TileOp for ResizeLinear {
    const NAME: &'static str = "resize_linear";
    type Params = ResizeParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let in_size = image_size(r, ["in_h", "in_w"]);
        let out_size = image_size(r, ["out_h", "out_w"]);
        let grid = k.grid([out_size[1], out_size[0], Size::LAUNCH]);
        let [x, y, image] = grid.coords();
        let a = image_input(grid, image, in_size);
        let out = image_output(grid, out_size);

        out.store(|_| {
            // Return the input positions to interpolate between, and the weight of the second one.
            let positions = |out: Coord, size: Size, scale, offset| {
                let [scale, offset] = [scale, offset].map(|name| r.float_param(r.param(name)));
                let max = (r.size_value(size) - r.constant(1)).to_f32();
                let position = out.position(r).to_f32() * scale + offset;
                let position = position.max(0.0).min(max);
                let start = position.to_u32();
                ([start, start + 1], position - start.to_f32())
            };
            let ([y0, y1], weight_y) = positions(y, in_size[0], "scale_y", "offset_y");
            let ([x0, x1], weight_x) = positions(x, in_size[1], "scale_x", "offset_x");
            let load_row = |y| lerp(a.load_clamped([y, x0]), a.load_clamped([y, x1]), weight_x);
            lerp(load_row(y0), load_row(y1), weight_y)
        })
    }
}

/// Sample images at positions in `coords`, using bilinear interpolation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GridSample;

impl TileOp for GridSample {
    const NAME: &'static str = "grid_sample";
    type Params = GridSampleParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let in_size = image_size(r, ["in_h", "in_w"]);
        let [out_h, out_w] = image_size(r, ["out_h", "out_w"]);
        let channels = r.param("channels");
        let grid = k.grid([out_w, out_h, channels.into(), Size::LAUNCH]);
        let [x, y, channel, batch] = grid.coords();
        let in_len = in_size[0] * in_size[1];
        let a = grid.indexed_input(
            "a",
            &[(channel, in_len), (batch, in_len * channels)],
            image_dims(in_size),
        );
        let coords: IndexedInput<f32, 1> = grid.indexed_input(
            "coords",
            &[(x, 2.into()), (y, out_w * 2), (batch, out_h * out_w * 2)],
            [[2.into(), 1.into()]],
        );
        let out_len = out_h * out_w;
        let out = grid.output("result", [1.into(), out_w, out_len, out_len * channels]);

        out.store(|_| {
            // Return the position and weight of the pixel before a coordinate.
            let position = |index: u32, scale, size: Size| {
                let coord = coords.load_clamped([r.constant(index).to_tile()]);
                let [scale, offset] = [scale, "offset"].map(|name| r.float_param(r.param(name)));
                let position = (coord + 1.0) * 0.5 * scale + offset;
                // Limit this to a range that includes positions where all pixels are outside.
                let end = r.size_value(size).to_f32() + r.constant(1.0);
                let position = position.max(-2.0).min(end);
                let start = position.floor();
                (start.to_u32(), position - start)
            };
            let (x, weight_x) = position(0, "scale_x", in_size[1]);
            let (y, weight_y) = position(1, "scale_y", in_size[0]);
            let load_row = |y| {
                let [left, right] = [x, x + 1].map(|x| a.load_or([y, x], 0.0));
                left + (right - left) * weight_x
            };
            let [top, bottom] = [y, y + 1].map(load_row);
            top + (bottom - top) * weight_y
        })
    }
}
