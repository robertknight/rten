//! Steps of Winograd convolutions.
//!
//! See [`crate::winograd`].

use rten_tile::{BlockDim, Group, Size, Tile};

use super::elementwise::{apply_unary, op_args};
use super::images::image_dims;
use crate::elementwise::UnaryOp;

/// Size of tiles after they are transformed.
const SIZE: usize = 6;

/// Size of tiles in the output.
const OUT_SIZE: usize = 4;

type Floats<'g> = Tile<'g, f32>;

/// Apply a transform to the columns of a matrix, and then the rows.
fn transform_2d<'g, const N: usize, const M: usize>(
    load: impl Fn([usize; 2]) -> Floats<'g>,
    transform: impl Fn([Floats<'g>; N]) -> [Floats<'g>; M],
) -> [[Floats<'g>; M]; M] {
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
pub fn transform_weights_kernel(g: &Group) {
    let [in_channels, out_channels] = ["in_channels", "out_channels"].map(|name| g.param(name));
    let grid = g.grid([Size::from(in_channels), out_channels.into(), 1.into()]);
    let [in_channel, out_channel, _] = grid.coords();
    let weights = grid.indexed_input(
        "weights",
        &[(in_channel, 9.into()), (out_channel, in_channels * 9)],
        image_dims([3.into(), 3.into()]),
    );
    let matrix_len = in_channels * out_channels;
    let out = grid.block_output(
        "result",
        &[(in_channel, 1.into()), (out_channel, in_channels.into())],
        matrix_block(matrix_len),
    );
    grid.for_each(|c| {
        let values = transform_2d(
            |position| weights.load_clamped(position.map(|i| g.constant(i as u32).to_tile())),
            transform_weights,
        );
        out.store(c, |[y, x]| values[y][x]);
    });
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
pub fn transform_input_kernel(g: &Group) {
    let [channels, height, width, tiles_h, tiles_w, n_tiles] = [
        "in_channels",
        "in_h",
        "in_w",
        "tiles_h",
        "tiles_w",
        "n_tiles",
    ]
    .map(|name| g.param(name));
    let grid = g.grid([Size::from(n_tiles), channels.into(), 1.into()]);
    let [tile, channel, _] = grid.coords();
    let ([tile_x, tile_y], batch) = grid.split(0, g.param("first_tile"), [tiles_w, tiles_h]);
    let image_len = height * width;
    let image = grid.indexed_input(
        "image",
        &[(channel, image_len), (batch, image_len * channels)],
        image_dims([height.into(), width.into()]),
    );
    let out = grid.block_output(
        "result",
        &[(tile, 1.into()), (channel, n_tiles.into())],
        matrix_block(channels * n_tiles),
    );
    grid.for_each(|c| {
        let [first_y, first_x] = [(tile_y, "pad_top"), (tile_x, "pad_left")].map(|(tile, pad)| {
            tile.position(g) * g.constant(OUT_SIZE as u32) - g.size_value(g.param(pad))
        });
        let values = transform_2d(
            |[y, x]| image.load_or([first_y + y as u32, first_x + x as u32], 0.0),
            transform_input,
        );
        out.store(c, |[y, x]| values[y][x]);
    });
}

/// Transform tiles of the output, then add a bias and `addend` and apply an activation.
pub fn transform_output_kernel(g: &Group, has_bias: bool, has_addend: bool, activation: UnaryOp) {
    let [channels, height, width, tiles_h, tiles_w, n_tiles] = [
        "out_channels",
        "out_h",
        "out_w",
        "tiles_h",
        "tiles_w",
        "n_tiles",
    ]
    .map(|name| g.param(name));
    let grid = g.grid([Size::from(n_tiles), channels.into(), 1.into()]);
    let [tile, channel, _] = grid.coords();
    let ([tile_x, tile_y], batch) = grid.split(0, g.param("first_tile"), [tiles_w, tiles_h]);
    let matrix_len = channels * n_tiles;
    let products = grid.indexed_input(
        "products",
        &[(tile, 1.into()), (channel, n_tiles.into())],
        image_dims([SIZE as u32, SIZE as u32].map(|size| size.into()))
            .map(|[size, stride]| [size, stride * matrix_len]),
    );
    let bias = grid.input("bias", [0, 1, 0]);
    let image_len = height * width;
    let image = [(channel, image_len), (batch, image_len * channels)];
    let addend = grid.indexed_input("addend", &image, image_dims([height.into(), width.into()]));
    let tile_size = OUT_SIZE as u32;
    let out = grid.block_output(
        "result",
        &image,
        [
            BlockDim::tiled(tile_y, tile_size, height, width),
            BlockDim::tiled(tile_x, tile_size, width, 1),
        ],
    );

    let args = op_args(g);
    grid.for_each(|c| {
        let values = transform_2d(
            |position| products.load_clamped(position.map(|i| g.constant(i as u32).to_tile())),
            transform_output,
        );
        let first = [tile_y, tile_x].map(|tile| tile.position(g) * g.constant(tile_size));
        out.store(c, |[y, x]| {
            let mut value = values[y][x];
            if has_bias {
                value = value + bias.load(c);
            }
            if has_addend {
                value = value + addend.load_or([first[0] + y as u32, first[1] + x as u32], 0.0);
            }
            apply_unary(activation, value, args)
        });
    });
}
