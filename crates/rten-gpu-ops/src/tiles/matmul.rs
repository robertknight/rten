//! Matrix multiplication.

use rten_gpu::{TileOp, params};
use rten_tile::{Group, MatrixLayout, Size, Stride};

use super::elementwise::{apply_unary, op_args};
use crate::elementwise::{N_ARGS, UnaryFn};
use crate::kernels::MAX_DIMS;
use crate::params::MatMulParams;

params! {
    /// Parameters for matrix multiplications which are written using rten-tile.
    pub(crate) struct TileMatMulParams {
        pub matmul: MatMulParams,

        /// Additional parameters used by some activations. See [`UnaryOp::args`].
        pub args: [f32; N_ARGS],
    }

    /// Parameters for the operations after a matrix multiplication.
    pub(crate) struct MatMulOutputParams {
        pub rows: u32,
        pub cols: u32,

        /// Additional parameters used by some activations. See [`UnaryOp::args`].
        pub args: [f32; N_ARGS],
    }
}

/// Implementations of matrix multiplication for different types of GPU.
#[derive(Copy, Clone, Debug, PartialEq)]
// These are not the default for any GPU yet.
#[cfg_attr(not(all(test, feature = "test-gpu")), expect(dead_code))]
pub enum TileMatMul {
    /// Uses matrix instructions which multiply 8x8 blocks. This is only supported by Metal.
    Blocks,

    /// Copies tiles of the inputs to memory which is shared by a group of threads.
    Shared,
}

impl TileMatMul {
    /// Return the best size of tile for an output with a given number of rows and columns.
    pub(crate) fn tile_size(self, rows: usize, cols: usize) -> TileSize {
        match self {
            // Blocks can only be loaded efficiently if the tile is not larger than the output.
            Self::Blocks => TileSize::Blocks([rows, cols].map(|size| match size {
                0..16 => 1,
                16..32 => 2,
                _ => 4,
            })),
            Self::Shared => TileSize::Shared {
                rows: if rows <= 64 { 64 } else { 128 },
            },
        }
    }
}

/// Size of the tiles that the output of a matrix multiplication is divided into.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TileSize {
    /// Number of rows and columns of blocks.
    Blocks([usize; 2]),

    /// Number of rows, which is 64 or 128.
    Shared { rows: usize },
}

impl TileSize {
    #[cfg(all(test, feature = "test-gpu", target_os = "macos"))]
    pub const ALL: [TileSize; 11] = [
        Self::Shared { rows: 64 },
        Self::Shared { rows: 128 },
        Self::Blocks([1, 1]),
        Self::Blocks([1, 2]),
        Self::Blocks([1, 4]),
        Self::Blocks([2, 1]),
        Self::Blocks([2, 2]),
        Self::Blocks([2, 4]),
        Self::Blocks([4, 1]),
        Self::Blocks([4, 2]),
        Self::Blocks([4, 4]),
    ];

    /// Return the number of columns of the left operand to process at a time.
    fn depth_step(self) -> usize {
        match self {
            Self::Blocks(_) => 8,
            Self::Shared { .. } => 32,
        }
    }

    pub fn layout(self) -> MatrixLayout {
        match self {
            Self::Blocks(blocks) => MatrixLayout::Blocks { blocks },
            // These sizes were chosen by measuring the speed on an NVIDIA GPU. Both use 256
            // threads. Using fewer is slower even if some threads have no rows to compute,
            // because each thread loads more elements, one after another.
            Self::Shared { rows } => MatrixLayout::Threads {
                tile: [rows, 64],
                thread_tile: [rows / 16, 4],
            },
        }
    }
}

/// Bias which is added to the output of a matrix multiplication.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BiasType {
    None,

    /// Contains an element for each row.
    Rows,

    /// Contains an element for each column.
    Columns,
}

/// Compute `activation(a @ b * alpha + bias + addend)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TiledMatMul {
    pub tile: TileSize,

    /// Whether the elements of each column, and of each row, are contiguous in each input.
    pub a_contiguous: [bool; 2],
    pub b_contiguous: [bool; 2],
    pub bias: BiasType,
    pub has_addend: bool,
    pub activation: UnaryFn,
}

impl TileOp for TiledMatMul {
    const NAME: &'static str = "matmul_tiles";
    type Params = TileMatMulParams;

    fn record(&self, g: &Group) {
        let [rows, cols, depth] =
            ["matmul.rows", "matmul.cols", "matmul.depth"].map(|name| g.param(name));
        let batch_shape = g.param_array::<{ MAX_DIMS - 2 }>("matmul.batch_shape");
        let grid = g.matrices([rows, cols], batch_shape, self.tile.layout());

        let strides = |name, contiguous: [bool; 2]| {
            let params = g.param_array::<2>(name);
            [0, 1].map(|dim| match contiguous[dim] {
                true => Stride::One,
                false => Stride::Param(params[dim]),
            })
        };
        let a = grid.left_input(
            "a",
            depth,
            strides("matmul.a_strides", self.a_contiguous),
            g.param_array::<{ MAX_DIMS - 2 }>("matmul.a_batch_strides"),
        );
        let b = grid.right_input(
            "b",
            depth,
            strides("matmul.b_strides", self.b_contiguous),
            g.param_array::<{ MAX_DIMS - 2 }>("matmul.b_batch_strides"),
        );
        let bias = match self.bias {
            BiasType::Rows => grid.row_input("bias"),
            BiasType::None | BiasType::Columns => grid.column_input("bias"),
        };
        let addend = grid.input("addend");
        let out = grid.output("result");

        let steps = grid.depth_steps(depth, self.tile.depth_step());
        let product = steps.sum(|step| {
            let a = step.pack_left(|c| a.load(c));
            let b = step.pack_right(|c| b.load(c));
            a.matmul(b)
        });

        let alpha = g.float_param(g.param("matmul.alpha"));
        let args = op_args(g);
        grid.for_each(|c| {
            let mut x = product.load(c) * alpha;
            if self.bias != BiasType::None {
                x = x + bias.load(c);
            }
            if self.has_addend {
                x = x + addend.load(c);
            }
            out.store(c, apply_unary(self.activation, x, args));
        });
    }
}

/// Compute `activation(products + bias + addend)`, where `products` is the result of a matrix
/// multiplication.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MatMulOutput {
    pub bias: BiasType,
    pub has_addend: bool,
    pub activation: UnaryFn,
}

impl TileOp for MatMulOutput {
    const NAME: &'static str = "matmul_output";
    type Params = MatMulOutputParams;

    fn record(&self, g: &Group) {
        let [rows, cols] = ["rows", "cols"].map(|name| g.param(name));
        let grid = g.grid([cols.into(), rows.into(), Size::LAUNCH]);
        let strides = [1.into(), cols.into(), rows * cols];
        let products = grid.input("products", strides);
        let bias_strides = match self.bias {
            BiasType::Rows => [0, 1, 0],
            BiasType::None | BiasType::Columns => [1, 0, 0],
        };
        let bias = grid.input("bias", bias_strides);
        let addend = grid.input("addend", strides);
        let out = grid.output("result", strides);
        let args = op_args(g);
        grid.for_each(|c| {
            let mut x = products.load(c);
            if self.bias != BiasType::None {
                x = x + bias.load(c);
            }
            if self.has_addend {
                x = x + addend.load(c);
            }
            out.store(c, apply_unary(self.activation, x, args));
        });
    }
}
