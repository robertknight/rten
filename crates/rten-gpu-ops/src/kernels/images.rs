//! Operations on batches of images, using kernels which are written using [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{Builder, Expr, Fields, Input, KernelTemplate, Slots, inputs, params};

use super::dims::clamp_position;
use super::params::WindowParams;
use crate::options::PoolOp;

inputs! {
    /// Input of kernels which only use images.
    pub(crate) struct ImageInputs<T> {
        pub a: T,
    }

    /// Inputs of [`Col2Im`].
    pub(crate) struct Col2ImInputs<T> {
        pub a: T,
        pub bias: Option<T>,
    }

    /// Inputs of [`GridSample`].
    pub(crate) struct GridSampleInputs<T> {
        pub a: T,
        pub coords: T,
    }
}

params! {
    /// The values in [`WindowParams`] that the kernels in this module use.
    pub(crate) struct ImageWindowParams {
        pub out_channels: u32,
        pub in_h: u32,
        pub in_w: u32,
        pub out_h: u32,
        pub out_w: u32,
        pub kernel_h: u32,
        pub kernel_w: u32,
        pub stride_y: u32,
        pub stride_x: u32,
        pub dilation_y: u32,
        pub dilation_x: u32,
        pub pad_top: u32,
        pub pad_left: u32,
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

        /// Coefficient for cubic interpolation. See [`Interpolation::Cubic`](crate::Interpolation::Cubic).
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

impl From<&WindowParams> for ImageWindowParams {
    fn from(params: &WindowParams) -> ImageWindowParams {
        let &WindowParams {
            in_channels: _,
            out_channels,
            in_h,
            in_w,
            out_h,
            out_w,
            kernel_h,
            kernel_w,
            stride_y,
            stride_x,
            dilation_y,
            dilation_x,
            pad_top,
            pad_left,
        } = params;
        ImageWindowParams {
            out_channels,
            in_h,
            in_w,
            out_h,
            out_w,
            kernel_h,
            kernel_w,
            stride_y,
            stride_x,
            dilation_y,
            dilation_x,
            pad_top,
            pad_left,
        }
    }
}

/// Return the position of an element of a window in an input image, which can be outside of it.
///
/// `params` contains the stride, dilation and padding. See [`window_y`] and [`window_x`].
pub(super) fn window_position<'k>(
    out: Expr<'k, u32>,
    kernel: Expr<'k, u32>,
    [stride, dilation, padding]: [Expr<'k, u32>; 3],
) -> Expr<'k, i32> {
    (out * stride + kernel * dilation).to_i32() - padding.to_i32()
}

/// Return the parameters for [`window_position`] in the Y dimension.
fn window_y<'k>(p: Fields<'k, ImageWindowParams>) -> [Expr<'k, u32>; 3] {
    [p.stride_y, p.dilation_y, p.pad_top]
}

/// Return the parameters for [`window_position`] in the X dimension.
fn window_x<'k>(p: Fields<'k, ImageWindowParams>) -> [Expr<'k, u32>; 3] {
    [p.stride_x, p.dilation_x, p.pad_left]
}

/// Return an element of `input`, or zero if `is_inside` is false.
///
/// The index must be valid in both cases. This can be faster than loading the element and discarding
/// it.
///
/// This declares variables whose names start with `name`, which must not be used already.
pub(super) fn load_or_zero<'k>(
    k: Builder<'k>,
    name: &str,
    input: Input<'k>,
    index: Expr<'k, u32>,
    is_inside: Expr<'k, bool>,
) -> Expr<'k, f32> {
    let pixel = k.var(name, 0.0);
    k.if_(is_inside, || pixel.set(k.let_("loaded", input.load(index))));
    k.let_(&format!("{name}_value"), pixel.get())
}

/// Copy the elements in each position of a window to the columns of a matrix.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Im2Col;

impl KernelTemplate for Im2Col {
    const NAME: &'static str = "im2col";
    type Inputs = ImageInputs;
    type Params = ImageWindowParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<ImageInputs>,
        p: Fields<'k, ImageWindowParams>,
    ) {
        let a = k.input(inputs.a);
        let output = k.output();
        let [col, row, image] = k.thread_position(["col", "row", "image"]);

        let position = window_position(col / p.out_w, row / p.kernel_w, window_y(p));
        let (y, is_y_inside) = clamp_position(k, "y", position, p.in_h);
        let position = window_position(col % p.out_w, row % p.kernel_w, window_x(p));
        let (x, is_x_inside) = clamp_position(k, "x", position, p.in_w);
        let value = k.let_("value", a.load((image * p.in_h + y) * p.in_w + x));

        let [rows, cols] = [p.kernel_h * p.kernel_w, p.out_h * p.out_w];
        output.store(
            (image * rows + row) * cols + col,
            is_y_inside.and(is_x_inside).select(value, 0.0),
        );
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
    type Params = ImageWindowParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<Col2ImInputs>,
        p: Fields<'k, ImageWindowParams>,
    ) {
        let a = k.input(inputs.a);
        let bias = self.has_bias.then(|| k.input(inputs.bias));
        let output = k.output();
        let [out_x, out_y, image] = k.thread_position(["out_x", "out_y", "image"]);

        // An input contributes to the output if `input * stride + kernel` is equal to the output's
        // position including padding. The kernel positions where this is possible are `stride` apart.
        let padded_y = k.let_("padded_y", out_y + p.pad_top);
        let padded_x = k.let_("padded_x", out_x + p.pad_left);
        let input_position = |padded: Expr<'k, u32>, kernel: Expr<'k, u32>, stride| {
            (padded / stride).to_i32() - (kernel / stride).to_i32()
        };
        let sum = k.var("sum", 0.0);
        k.for_step(
            "kernel_y",
            padded_y % p.stride_y,
            p.kernel_h,
            p.stride_y,
            |kernel_y| {
                let position = input_position(padded_y, kernel_y, p.stride_y);
                let (y, is_inside) = clamp_position(k, "y", position, p.in_h);
                k.if_(is_inside, || {
                    k.for_step(
                        "kernel_x",
                        padded_x % p.stride_x,
                        p.kernel_w,
                        p.stride_x,
                        |kernel_x| {
                            let position = input_position(padded_x, kernel_x, p.stride_x);
                            let (x, is_inside) = clamp_position(k, "x", position, p.in_w);
                            k.if_(is_inside, || {
                                let row = (image * p.kernel_h + kernel_y) * p.kernel_w + kernel_x;
                                let value =
                                    k.let_("value", a.load((row * p.in_h + y) * p.in_w + x));
                                sum.add_assign(value);
                            });
                        },
                    );
                });
            },
        );
        if let Some(bias) = bias {
            sum.add_assign(k.let_("bias_value", bias.load(image % p.out_channels)));
        }
        output.store((image * p.out_h + out_y) * p.out_w + out_x, sum);
    }
}

/// Compute the maximum or average of each position of a window. The dilations must be one.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Pool {
    pub op: PoolOp,
}

impl KernelTemplate for Pool {
    const NAME: &'static str = "pool";
    type Inputs = ImageInputs;
    type Params = ImageWindowParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<ImageInputs>,
        p: Fields<'k, ImageWindowParams>,
    ) {
        let a = k.input(inputs.a);
        let output = k.output();
        let [out_x, out_y, image] = k.thread_position(["out_x", "out_y", "image"]);

        let initial = match self.op {
            PoolOp::Max => f32::MIN,
            PoolOp::Average | PoolOp::AverageWithPadding => 0.0,
        };
        let result = k.var("result", initial);
        // Number of positions which are inside the input.
        let count = (self.op == PoolOp::Average).then(|| k.var("count", 0.0));
        k.for_("kernel_y", p.kernel_h, |kernel_y| {
            let position = window_position(out_y, kernel_y, window_y(p));
            let (y, is_inside) = clamp_position(k, "y", position, p.in_h);
            k.if_(is_inside, || {
                k.for_("kernel_x", p.kernel_w, |kernel_x| {
                    let position = window_position(out_x, kernel_x, window_x(p));
                    let (x, is_inside) = clamp_position(k, "x", position, p.in_w);
                    k.if_(is_inside, || {
                        let value = k.let_("value", a.load((image * p.in_h + y) * p.in_w + x));
                        match self.op {
                            PoolOp::Max => result.max_assign(value),
                            PoolOp::Average | PoolOp::AverageWithPadding => {
                                result.add_assign(value)
                            }
                        }
                        if let Some(count) = count {
                            count.add_assign(1.0);
                        }
                    });
                });
            });
        });
        let result = k.let_("combined", result.get());
        let result = match self.op {
            PoolOp::Max => result,
            PoolOp::Average => {
                let count = count.expect("should have counted positions");
                result / k.let_("n_inside", count.get())
            }
            PoolOp::AverageWithPadding => result / (p.kernel_h * p.kernel_w).to_f32(),
        };
        output.store((image * p.out_h + out_y) * p.out_w + out_x, result);
    }
}

/// Compute the sum of `values` multiplied by `weights`.
fn weighted_sum<'k>(
    values: impl IntoIterator<Item = Expr<'k, f32>>,
    weights: &[Expr<'k, f32>],
) -> Expr<'k, f32> {
    std::iter::zip(values, weights)
        .map(|(value, weight)| value * *weight)
        .reduce(|sum, x| sum + x)
        .expect("should have at least one value")
}

/// Resize images using bilinear or bicubic interpolation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Resize {
    pub cubic: bool,
}

impl KernelTemplate for Resize {
    const NAME: &'static str = "resize";
    type Inputs = ImageInputs;
    type Params = ResizeParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<ImageInputs>, p: Fields<'k, ResizeParams>) {
        let a = k.input(inputs.a);
        let output = k.output();
        let [out_x, out_y, image] = k.thread_position(["out_x", "out_y", "image"]);

        // Return the input positions to combine along one dimension, and their weights.
        let samples = |out: Expr<'k, u32>, size: Expr<'k, u32>, scale, offset| {
            let max = (size.to_i32() - 1).to_f32();
            let position = out.to_f32() * scale + offset;
            let (positions, weights) = if self.cubic {
                let position = k.let_unique("position", position);
                let (positions, weights) = cubic_samples(k, position, max, p.cubic_coeff);
                (positions.to_vec(), weights.to_vec())
            } else {
                let position = k.let_unique("position", position.max(0.0).min(max));
                let start = k.let_unique("start", position.to_i32());
                let weight = k.let_unique("weight", position - start.to_f32());
                (vec![start, start + 1], vec![1.0 - weight, weight])
            };
            let positions: Vec<_> = (positions.into_iter())
                .map(|position| position.clamp_index(size))
                .collect();
            (positions, weights)
        };
        let (ys, y_weights) = samples(out_y, p.in_h, p.scale_y, p.offset_y);
        let (xs, x_weights) = samples(out_x, p.in_w, p.scale_x, p.offset_x);

        let xs: Vec<_> = (xs.into_iter()).map(|x| k.let_unique("x", x)).collect();
        let rows: Vec<_> = (ys.into_iter())
            .map(|y| {
                let start = k.let_unique("row_start", (image * p.in_h + y) * p.in_w);
                let values: Vec<_> = (xs.iter())
                    .map(|x| k.let_unique("value", a.load(start + *x)))
                    .collect();
                k.let_unique("row", weighted_sum(values, &x_weights))
            })
            .collect();
        output.store(
            (image * p.out_h + out_y) * p.out_w + out_x,
            weighted_sum(rows, &y_weights),
        );
    }
}

/// Return the input positions to combine for cubic interpolation, and their weights.
///
/// `max` is the last position in the input and `coeff` is described by [`Interpolation::Cubic`](crate::Interpolation::Cubic).
fn cubic_samples<'k>(
    k: Builder<'k>,
    position: Expr<'k, f32>,
    max: Expr<'k, f32>,
    coeff: Expr<'k, f32>,
) -> ([Expr<'k, i32>; 4], [Expr<'k, f32>; 4]) {
    let start = k.let_unique("start", position.floor());
    let frac = k.let_unique("frac", position - start);
    let positions = [-1.0, 0.0, 1.0, 2.0].map(|offset| (start + offset).max(0.0).min(max).to_i32());

    // Weights for positions which are at most 1 away, and between 1 and 2 away.
    let near = |dist: Expr<'k, f32>| ((dist - 1.0) * coeff + dist * 2.0 - 3.0) * dist * dist + 1.0;
    let far = |dist: Expr<'k, f32>| (((dist - 5.0) * dist + 8.0) * dist - 4.0) * coeff;
    let weights = [
        far(frac + 1.0),
        near(frac),
        near(1.0 - frac),
        far(2.0 - frac),
    ];
    (
        positions,
        weights.map(|weight| k.let_unique("weight", weight)),
    )
}

/// Sample images at positions in `coords`, using bilinear interpolation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GridSample;

impl KernelTemplate for GridSample {
    const NAME: &'static str = "grid_sample";
    type Inputs = GridSampleInputs;
    type Params = GridSampleParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<GridSampleInputs>,
        p: Fields<'k, GridSampleParams>,
    ) {
        let a = k.input(inputs.a);
        let coords = k.input(inputs.coords);
        let output = k.output();
        let [out_x, out_y, image] = k.thread_position(["out_x", "out_y", "image"]);

        let batch = k.let_("batch", image / p.channels);
        let coord_index = k.let_(
            "coord_index",
            ((batch * p.out_h + out_y) * p.out_w + out_x) * 2,
        );
        let coord_x = k.let_("coord_x", coords.load(coord_index));
        let coord_y = k.let_("coord_y", coords.load(coord_index + 1));

        // Return the position of the pixel before a coordinate, and the weight of the next one.
        let position = |coord: Expr<'k, f32>, scale, size: Expr<'k, u32>| {
            let position = (coord + 1.0) * 0.5 * scale + p.offset;
            // Limit this to a range that includes positions where all pixels are outside.
            let position = position.max(-2.0).min(size.to_f32() + 1.0);
            let position = k.let_unique("position", position);
            let start = k.let_unique("start", position.floor());
            (start.to_i32(), k.let_unique("weight", position - start))
        };
        let (start_x, weight_x) = position(coord_x, p.scale_x, p.in_w);
        let (start_y, weight_y) = position(coord_y, p.scale_y, p.in_h);

        let xs = [start_x, start_x + 1].map(|x| clamp_position(k, "x", x, p.in_w));
        let ys = [start_y, start_y + 1].map(|y| clamp_position(k, "y", y, p.in_h));
        let load_row = |name, (y, is_y_inside): (Expr<'k, u32>, Expr<'k, bool>)| {
            let load = |side, (x, is_x_inside): (Expr<'k, u32>, Expr<'k, bool>)| {
                let index = (image * p.in_h + y) * p.in_w + x;
                let is_inside = is_y_inside.and(is_x_inside);
                load_or_zero(k, &format!("{name}_{side}"), a, index, is_inside)
            };
            let [left, right] = [load("left", xs[0]), load("right", xs[1])];
            k.let_(name, left + (right - left) * weight_x)
        };
        let [top, bottom] = [load_row("top", ys[0]), load_row("bottom", ys[1])];
        output.store(
            (image * p.out_h + out_y) * p.out_w + out_x,
            top + (bottom - top) * weight_y,
        );
    }
}
