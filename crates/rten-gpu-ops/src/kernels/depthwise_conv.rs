//! Depthwise convolutions, using a kernel which is written using [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{Builder, Expr, Fields, KernelTemplate, Slots, inputs, params};

use super::dims::clamp_position;
use super::images::{load_or_zero, window_position};
use super::math::apply_unary;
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
    /// Parameters for [`DepthwiseConv`]. See [`WindowParams`].
    pub(crate) struct DepthwiseConvParams {
        pub in_channels: u32,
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

        /// Additional parameters used by some activations. See [`UnaryOp::args`].
        pub args: [f32; N_ARGS],
    }
}

impl DepthwiseConvParams {
    pub fn new(window: &WindowParams, args: [f32; N_ARGS]) -> DepthwiseConvParams {
        let &WindowParams {
            in_channels,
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
        } = window;
        DepthwiseConvParams {
            in_channels,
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
            args,
        }
    }
}

/// Apply a convolution where each output channel has one input channel.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DepthwiseConv {
    /// Height and width of the kernel, if each thread computes a [tile](DEPTHWISE_TILE) of the
    /// output. The strides and dilations must be one in that case.
    pub tiled_kernel: Option<usize>,
    pub has_bias: bool,
    pub activation: UnaryOp<()>,
}

impl KernelTemplate for DepthwiseConv {
    const NAME: &'static str = "conv_depthwise";
    type Inputs = DepthwiseConvInputs;
    type Params = DepthwiseConvParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<DepthwiseConvInputs>,
        p: Fields<'k, DepthwiseConvParams>,
    ) {
        let a = k.input(inputs.a);
        let weights = k.input(inputs.weights);
        let bias = self.has_bias.then(|| k.input(inputs.bias));
        let output = k.output();
        let [x, y, image] = k.thread_position(["x", "y", "image"]);

        let batch = k.let_("batch", image / p.out_channels);
        let channel = k.let_("channel", image % p.out_channels);
        // The number of output channels is a multiple of the number of input channels.
        let in_channel = channel / (p.out_channels / p.in_channels);
        let in_image = k.let_("in_image", batch * p.in_channels + in_channel);
        let bias = bias.map(|bias| k.let_("bias_value", bias.load(channel)));

        // Add the bias to an element of the output, apply the activation and store it.
        let finish = |out_y: Expr<'k, u32>, out_x: Expr<'k, u32>, sum: Expr<'k, f32>| {
            let sum = match bias {
                Some(bias) => k.let_("biased", sum + bias),
                None => sum,
            };
            let value = apply_unary(k, self.activation.with_args(p.args), sum);
            output.store((image * p.out_h + out_y) * p.out_w + out_x, value);
        };

        let Some(size) = self.tiled_kernel else {
            let sum = k.var("sum", 0.0);
            k.for_("kernel_y", p.kernel_h, |kernel_y| {
                let params = [p.stride_y, p.dilation_y, p.pad_top];
                let position = window_position(y, kernel_y, params);
                let (in_y, is_inside) = clamp_position(k, "in_y", position, p.in_h);
                k.if_(is_inside, || {
                    k.for_("kernel_x", p.kernel_w, |kernel_x| {
                        let params = [p.stride_x, p.dilation_x, p.pad_left];
                        let position = window_position(x, kernel_x, params);
                        let (in_x, is_inside) = clamp_position(k, "in_x", position, p.in_w);
                        k.if_(is_inside, || {
                            let index = (in_image * p.in_h + in_y) * p.in_w + in_x;
                            let pixel = k.let_("pixel", a.load(index));
                            let index = (channel * p.kernel_h + kernel_y) * p.kernel_w + kernel_x;
                            let weight = k.let_("weight", weights.load(index));
                            sum.add_assign(pixel * weight);
                        });
                    });
                });
            });
            finish(y, x, k.let_("total", sum.get()));
            return;
        };

        let [tile_h, tile_w] = DEPTHWISE_TILE;
        let size_u32 = size as u32;
        let first_weight = k.let_("first_weight", channel * (size_u32 * size_u32));
        let sums: Vec<Vec<_>> = (0..tile_h)
            .map(|y| {
                let sum = |x| k.var(&format!("sum_{y}_{x}"), 0.0);
                (0..tile_w).map(sum).collect()
            })
            .collect();

        // Return the input position that corresponds to the start of the tile.
        let first = |name, tile: Expr<'k, u32>, len: usize, padding: Expr<'k, u32>| {
            k.let_(name, (tile * len as u32).to_i32() - padding.to_i32())
        };
        let first_y = first("first_y", y, tile_h, p.pad_top);
        let first_x = first("first_x", x, tile_w, p.pad_left);
        let xs: Vec<_> = (0..tile_w + size - 1)
            .map(|i| clamp_position(k, "in_x", first_x + i as i32, p.in_w))
            .collect();

        // Process one row of the input at a time, to limit how many values are used at once.
        let mut kernel_rows: Vec<Vec<_>> = Vec::new();
        for row in 0..tile_h + size - 1 {
            let (in_y, is_y_inside) = clamp_position(k, "in_y", first_y + row as i32, p.in_h);
            let row_start = k.let_unique("row_start", (in_image * p.in_h + in_y) * p.in_w);
            let pixels: Vec<_> = (xs.iter().enumerate())
                .map(|(i, &(in_x, is_x_inside))| {
                    let is_inside = is_y_inside.and(is_x_inside);
                    load_or_zero(
                        k,
                        &format!("pixel_{row}_{i}"),
                        a,
                        row_start + in_x,
                        is_inside,
                    )
                })
                .collect();
            if row < size {
                let load_weight = |i| {
                    let index = first_weight + (row * size + i) as u32;
                    k.let_(&format!("weight_{row}_{i}"), weights.load(index))
                };
                kernel_rows.push((0..size).map(load_weight).collect());
            }
            for (out_y, sums) in sums.iter().enumerate() {
                let kernel_row = row.checked_sub(out_y).and_then(|y| kernel_rows.get(y));
                for (kernel_x, weight) in kernel_row.into_iter().flatten().enumerate() {
                    for (out_x, sum) in sums.iter().enumerate() {
                        sum.add_assign(pixels[out_x + kernel_x] * *weight);
                    }
                }
            }
        }

        // Store the tile using a loop, as there can only be one store for each output.
        let tile = k.array("tile", (tile_h * tile_w) as u32);
        for (i, sum) in sums.into_iter().flatten().enumerate() {
            tile.store(i as u32, sum);
        }
        k.for_("tile_y", tile_h as u32, |tile_y| {
            let out_y = k.let_("out_y", y * tile_h as u32 + tile_y);
            k.if_(out_y.less_than(p.out_h), || {
                k.for_("tile_x", tile_w as u32, |tile_x| {
                    let out_x = k.let_("out_x", x * tile_w as u32 + tile_x);
                    k.if_(out_x.less_than(p.out_w), || {
                        let sum = k.let_("sum", tile.load(tile_y * tile_w as u32 + tile_x));
                        finish(out_y, out_x, sum);
                    });
                });
            });
        });
    }
}
