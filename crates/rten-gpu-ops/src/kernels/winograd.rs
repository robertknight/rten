//! Steps of Winograd convolutions, using kernels which are written using [`rten_gpu_kernel_ng`].
//!
//! See [`crate::algorithms::winograd`].

use rten_gpu_kernel_ng::{ArrayRef, Builder, Expr, Fields, KernelTemplate, Slots, inputs, params};

use super::dims::clamp_position;
use super::images::load_or_zero;
use super::math::apply_unary;
use crate::options::{N_ARGS, UnaryOp};

inputs! {
    /// Input of [`WinogradWeights`].
    pub(crate) struct WinogradWeightsInputs<T> {
        pub weights: T,
    }

    /// Input of [`WinogradInput`].
    pub(crate) struct WinogradInputInputs<T> {
        pub image: T,
    }

    /// Inputs of [`WinogradOutput`].
    pub(crate) struct WinogradOutputInputs<T> {
        pub products: T,
        pub bias: Option<T>,
        pub addend: Option<T>,
    }
}

params! {
    /// Parameters for the steps of a Winograd convolution.
    ///
    /// The output is divided into tiles, which are ordered by batch, row and column.
    pub(crate) struct WinogradParams {
        pub in_channels: u32,
        pub out_channels: u32,
        pub in_h: u32,
        pub in_w: u32,
        pub out_h: u32,
        pub out_w: u32,
        pub pad_top: u32,
        pub pad_left: u32,

        /// Number of tiles in each dimension of an image.
        pub tiles_h: u32,
        pub tiles_w: u32,

        /// Range of tiles to process. This consists of whole rows of tiles.
        pub first_tile: u32,
        pub n_tiles: u32,

        /// Additional parameters used by some activations. See [`UnaryOp::args`].
        pub args: [f32; N_ARGS],
    }
}

/// Size of tiles after they are transformed.
const SIZE: usize = 6;

/// Size of tiles in the output.
const OUT_SIZE: usize = 4;

/// Number of elements in a tile after it is transformed.
const TRANSFORMED_LEN: u32 = (SIZE * SIZE) as u32;

type Floats<'k> = Expr<'k, f32>;

/// Apply a transform to the columns of a matrix, and then the rows.
///
/// Returns a private array containing the rows of the result. The elements returned by `load` must be
/// variables.
fn transform_2d<'k, const N: usize, const M: usize>(
    k: Builder<'k>,
    load: impl Fn([usize; 2]) -> Floats<'k>,
    transform: impl Fn(Builder<'k>, [Floats<'k>; N]) -> [Floats<'k>; M],
) -> ArrayRef<'k> {
    let cols: [_; N] = std::array::from_fn(|x| {
        let col = transform(k, std::array::from_fn(|y| load([y, x])));
        let mut y = 0..;
        col.map(|value| k.let_(&format!("col_{}_{x}", y.next().unwrap()), value))
    });
    let rows: [_; M] = std::array::from_fn(|y| transform(k, std::array::from_fn(|x| cols[x][y])));
    let result = k.array("transformed", (M * M) as u32);
    for (i, value) in rows.into_iter().flatten().enumerate() {
        result.store(i as u32, value);
    }
    result
}

fn transform_weights<'k>(k: Builder<'k>, [a, b, c]: [Floats<'k>; 3]) -> [Floats<'k>; SIZE] {
    let even = k.let_unique("even", a / 24.0 + c / 6.0);
    [
        a / 4.0,
        -(a + b + c) / 6.0,
        -(a - b + c) / 6.0,
        even + b / 12.0,
        even - b / 12.0,
        c,
    ]
}

fn transform_input<'k>(
    k: Builder<'k>,
    [d0, d1, d2, d3, d4, d5]: [Floats<'k>; SIZE],
) -> [Floats<'k>; SIZE] {
    let a = k.let_unique("a", d4 - d2 * 4.0);
    let b = k.let_unique("b", d3 - d1 * 4.0);
    let c = k.let_unique("c", d4 - d2);
    let d = k.let_unique("d", (d3 - d1) * 2.0);
    [
        d0 * 4.0 - d2 * 5.0 + d4,
        a + b,
        a - b,
        c + d,
        c - d,
        d1 * 4.0 - d3 * 5.0 + d5,
    ]
}

fn transform_output<'k>(
    k: Builder<'k>,
    [m0, m1, m2, m3, m4, m5]: [Floats<'k>; SIZE],
) -> [Floats<'k>; OUT_SIZE] {
    let a = k.let_unique("a", m1 + m2);
    let b = k.let_unique("b", m1 - m2);
    let c = k.let_unique("c", m3 + m4);
    let d = k.let_unique("d", m3 - m4);
    [m0 + a + c, b + d * 2.0, a + c * 4.0, b + d * 8.0 + m5]
}

/// Return the row and column of a tile in its image, and the image's position in the batch.
fn tile_position<'k>(
    k: Builder<'k>,
    tile: Expr<'k, u32>,
    p: Fields<'k, WinogradParams>,
) -> [Expr<'k, u32>; 3] {
    let tile = k.let_("batch_tile", tile + p.first_tile);
    let row = k.let_("batch_row", tile / p.tiles_w);
    [
        k.let_("tile_y", row % p.tiles_h),
        k.let_("tile_x", tile % p.tiles_w),
        k.let_("batch", row / p.tiles_h),
    ]
}

/// Transform the weights. Each thread computes one element of each matrix in the output.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WinogradWeights;

impl KernelTemplate for WinogradWeights {
    const NAME: &'static str = "winograd_weights";
    type Inputs = WinogradWeightsInputs;
    type Params = WinogradParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<WinogradWeightsInputs>,
        p: Fields<'k, WinogradParams>,
    ) {
        let weights = k.input(inputs.weights);
        let output = k.output();
        let [in_channel, out_channel] = k.thread_position(["in_channel", "out_channel"]);

        let kernel = k.let_("kernel", out_channel * p.in_channels + in_channel);
        let load = |[y, x]: [usize; 2]| {
            let weight = weights.load(kernel * 9 + (y * 3 + x) as u32);
            k.let_(&format!("weight_{y}_{x}"), weight)
        };
        let transformed = transform_2d(k, load, transform_weights);
        k.for_("i", TRANSFORMED_LEN, |i| {
            let value = k.let_("value", transformed.load(i));
            let row = i * p.out_channels + out_channel;
            output.store(row * p.in_channels + in_channel, value);
        });
    }
}

/// Transform tiles of the input. Each thread computes one element of each matrix in the output.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WinogradInput;

impl KernelTemplate for WinogradInput {
    const NAME: &'static str = "winograd_input";
    type Inputs = WinogradInputInputs;
    type Params = WinogradParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<WinogradInputInputs>,
        p: Fields<'k, WinogradParams>,
    ) {
        let image = k.input(inputs.image);
        let output = k.output();
        let [tile, channel] = k.thread_position(["tile", "channel"]);
        let [tile_y, tile_x, batch] = tile_position(k, tile, p);

        let positions = |name, tile: Expr<'k, u32>, padding: Expr<'k, u32>, size| {
            let first = (tile * OUT_SIZE as u32).to_i32() - padding.to_i32();
            let first = k.let_(&format!("first_{name}"), first);
            let position = |i| clamp_position(k, name, first + i as i32, size);
            std::array::from_fn::<_, SIZE, _>(position)
        };
        let ys = positions("y", tile_y, p.pad_top, p.in_h);
        let xs = positions("x", tile_x, p.pad_left, p.in_w);
        let in_image = k.let_("in_image", batch * p.in_channels + channel);
        let load = |[row, col]: [usize; 2]| {
            let ((y, is_y_inside), (x, is_x_inside)) = (ys[row], xs[col]);
            let index = (in_image * p.in_h + y) * p.in_w + x;
            let is_inside = is_y_inside.and(is_x_inside);
            load_or_zero(k, &format!("pixel_{row}_{col}"), image, index, is_inside)
        };
        let transformed = transform_2d(k, load, transform_input);
        k.for_("i", TRANSFORMED_LEN, |i| {
            let value = k.let_("value", transformed.load(i));
            let row = i * p.in_channels + channel;
            output.store(row * p.n_tiles + tile, value);
        });
    }
}

/// Transform tiles of the output, then add a bias and `addend` and apply an activation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WinogradOutput {
    pub has_bias: bool,
    pub has_addend: bool,
    pub activation: UnaryOp<()>,
}

impl KernelTemplate for WinogradOutput {
    const NAME: &'static str = "winograd_output";
    type Inputs = WinogradOutputInputs;
    type Params = WinogradParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<WinogradOutputInputs>,
        p: Fields<'k, WinogradParams>,
    ) {
        let products = k.input(inputs.products);
        let bias = self.has_bias.then(|| k.input(inputs.bias));
        let addend = self.has_addend.then(|| k.input(inputs.addend));
        let output = k.output();
        let [tile, channel] = k.thread_position(["tile", "channel"]);
        let [tile_y, tile_x, batch] = tile_position(k, tile, p);

        let load = |[y, x]: [usize; 2]| {
            let row = p.out_channels * (y * SIZE + x) as u32 + channel;
            let product = products.load(row * p.n_tiles + tile);
            k.let_(&format!("product_{y}_{x}"), product)
        };
        let transformed = transform_2d(k, load, transform_output);
        let bias = bias.map(|bias| k.let_("bias_value", bias.load(channel)));

        // Store the part of the tile which is inside the image.
        let out_size = OUT_SIZE as u32;
        let out_image = k.let_("out_image", batch * p.out_channels + channel);
        k.for_("y", out_size, |y| {
            let out_y = k.let_("out_y", tile_y * out_size + y);
            k.if_(out_y.less_than(p.out_h), || {
                k.for_("x", out_size, |x| {
                    let out_x = k.let_("out_x", tile_x * out_size + x);
                    k.if_(out_x.less_than(p.out_w), || {
                        let index = (out_image * p.out_h + out_y) * p.out_w + out_x;
                        let mut value = k.let_("value", transformed.load(y * out_size + x));
                        if let Some(bias) = bias {
                            value = k.let_("biased", value + bias);
                        }
                        if let Some(addend) = addend {
                            let addend = k.let_("addend_value", addend.load(index));
                            value = k.let_("sum", value + addend);
                        }
                        let activation = self.activation.with_args(p.args);
                        output.store(index, apply_unary(k, activation, value));
                    });
                });
            });
        });
    }
}
