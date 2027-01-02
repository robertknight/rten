//! Steps of Winograd convolutions.
//!
//! See [`crate::algorithms::winograd`].

use rten_gpu_kernel::grid::BlockDim;
use rten_gpu_kernel::{
    Fields, KernelBuilder, KernelTemplate, Size, Slots, Stored, Varying, inputs, params,
};

use super::depthwise_conv::image_dims;
use super::old_elementwise::{apply_unary, load_args};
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

type Floats<'r> = Varying<'r, f32>;

/// Apply a transform to the columns of a matrix, and then the rows.
fn transform_2d<'r, const N: usize, const M: usize>(
    load: impl Fn([usize; 2]) -> Floats<'r>,
    transform: impl Fn([Floats<'r>; N]) -> [Floats<'r>; M],
) -> [[Floats<'r>; M]; M] {
    let cols: [_; N] = std::array::from_fn(|x| transform(std::array::from_fn(|y| load([y, x]))));
    std::array::from_fn(|y| transform(std::array::from_fn(|x| cols[x][y])))
}

fn transform_weights([a, b, c]: [Floats; 3]) -> [Floats; SIZE] {
    let even = a / 24.0 + c / 6.0;
    [
        a / 4.0,
        -(a + b + c) / 6.0,
        -(a - b + c) / 6.0,
        even + b / 12.0,
        even - b / 12.0,
        c,
    ]
}

fn transform_input([d0, d1, d2, d3, d4, d5]: [Floats; SIZE]) -> [Floats; SIZE] {
    let a = d4 - 4.0 * d2;
    let b = d3 - 4.0 * d1;
    let c = d4 - d2;
    let d = 2.0 * (d3 - d1);
    [
        4.0 * d0 - 5.0 * d2 + d4,
        a + b,
        a - b,
        c + d,
        c - d,
        4.0 * d1 - 5.0 * d3 + d5,
    ]
}

fn transform_output([m0, m1, m2, m3, m4, m5]: [Floats; SIZE]) -> [Floats; OUT_SIZE] {
    let a = m1 + m2;
    let b = m1 - m2;
    let c = m3 + m4;
    let d = m3 - m4;
    [m0 + a + c, b + 2.0 * d, a + 4.0 * c, b + 8.0 * d + m5]
}

/// Transform 3x3 kernels.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WinogradWeights;

impl KernelTemplate for WinogradWeights {
    const NAME: &'static str = "winograd_weights";
    type Inputs = WinogradWeightsInputs;
    type Params = WinogradParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let [in_channels, out_channels] = [p.in_channels, p.out_channels];
        let grid = k.grid([Size::from(in_channels), out_channels.into(), 1.into()]);
        let [in_channel, out_channel, _] = grid.coords();
        let weights = grid.indexed_input(
            inputs.weights,
            &[(in_channel, 9.into()), (out_channel, in_channels * 9)],
            image_dims([3.into(), 3.into()]),
        );
        let matrix_len = in_channels * out_channels;
        let out = grid.block_output(
            &[(in_channel, 1.into()), (out_channel, in_channels.into())],
            matrix_block(matrix_len),
        );
        out.store(|_| {
            let values = transform_2d(
                |position| {
                    weights.load_clamped(position.map(|i| r.constant(i as u32).to_varying()))
                },
                transform_weights,
            );
            move |[y, x]| values[y][x]
        })
    }
}

/// Return the dimensions of an output which contains a matrix for each element of a tile.
fn matrix_block(matrix_len: Size) -> [BlockDim; 2] {
    let size = SIZE as u32;
    [
        BlockDim::new(size, matrix_len * size),
        BlockDim::new(size, matrix_len),
    ]
}

/// Transform tiles of the input.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WinogradInput;

impl KernelTemplate for WinogradInput {
    const NAME: &'static str = "winograd_input";
    type Inputs = WinogradInputInputs;
    type Params = WinogradParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let [channels, height, width, tiles_h, tiles_w, n_tiles] = [
            p.in_channels,
            p.in_h,
            p.in_w,
            p.tiles_h,
            p.tiles_w,
            p.n_tiles,
        ];
        let grid = k.grid([Size::from(n_tiles), channels.into(), 1.into()]);
        let [tile, channel, _] = grid.coords();
        let ([tile_x, tile_y], batch) = grid.split(0, p.first_tile, [tiles_w, tiles_h]);
        let image_len = height * width;
        let image = grid.indexed_input(
            inputs.image,
            &[(channel, image_len), (batch, image_len * channels)],
            image_dims([height.into(), width.into()]),
        );
        let out = grid.block_output(
            &[(tile, 1.into()), (channel, n_tiles.into())],
            matrix_block(channels * n_tiles),
        );
        out.store(|_| {
            let [first_y, first_x] = [(tile_y, p.pad_top), (tile_x, p.pad_left)]
                .map(|(tile, pad)| tile.position(r) * r.constant(OUT_SIZE as u32) - r.param(pad));
            let values = transform_2d(
                |[y, x]| image.load_or([first_y + y as u32, first_x + x as u32], 0.0),
                transform_input,
            );
            move |[y, x]| values[y][x]
        })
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

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let [channels, height, width, tiles_h, tiles_w, n_tiles] = [
            p.out_channels,
            p.out_h,
            p.out_w,
            p.tiles_h,
            p.tiles_w,
            p.n_tiles,
        ];
        let grid = k.grid([Size::from(n_tiles), channels.into(), 1.into()]);
        let [tile, channel, _] = grid.coords();
        let ([tile_x, tile_y], batch) = grid.split(0, p.first_tile, [tiles_w, tiles_h]);
        let matrix_len = channels * n_tiles;
        let products = grid.indexed_input(
            inputs.products,
            &[(tile, 1.into()), (channel, n_tiles.into())],
            image_dims([SIZE as u32, SIZE as u32].map(|size| size.into()))
                .map(|[size, stride]| [size, stride * matrix_len]),
        );
        let bias = grid.input(inputs.bias, [0, 1, 0]);
        let image_len = height * width;
        let image = [(channel, image_len), (batch, image_len * channels)];
        let addend = grid.indexed_input(
            inputs.addend,
            &image,
            image_dims([height.into(), width.into()]),
        );
        let tile_size = OUT_SIZE as u32;
        let out = grid.block_output(
            &image,
            [
                BlockDim::tiled(tile_y, tile_size, height, width),
                BlockDim::tiled(tile_x, tile_size, width, 1),
            ],
        );

        let activation = load_args(r, self.activation, p.args);
        out.store(|c| {
            let values = transform_2d(
                |position| {
                    products.load_clamped(position.map(|i| r.constant(i as u32).to_varying()))
                },
                transform_output,
            );
            let first = [tile_y, tile_x].map(|tile| tile.position(r) * r.constant(tile_size));
            move |[y, x]| {
                let mut value = values[y][x];
                if self.has_bias {
                    value = value + bias.load(c);
                }
                if self.has_addend {
                    value = value + addend.load_or([first[0] + y as u32, first[1] + x as u32], 0.0);
                }
                apply_unary(activation, value)
            }
        })
    }
}
