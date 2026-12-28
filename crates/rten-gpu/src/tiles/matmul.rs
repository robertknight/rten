//! Matrix multiplication.

use rten_tile::{Group, MatrixLayout, Size, Stride};

use super::elementwise::{apply_unary, op_args};
use crate::elementwise::UnaryOp;
use crate::kernels::MAX_DIMS;

/// Implementations of matrix multiplication for different types of GPU.
#[derive(Copy, Clone, Debug, PartialEq)]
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
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum TileSize {
    /// Number of rows and columns of blocks.
    Blocks([usize; 2]),

    /// Number of rows, which is 64 or 128.
    Shared { rows: usize },
}

impl TileSize {
    /// All sizes, in the order used to identify variants.
    const ALL: [TileSize; 11] = [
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
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum BiasType {
    None,

    /// Contains an element for each row.
    Rows,

    /// Contains an element for each column.
    Columns,
}

/// Variants of matrix multiplication.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct MatMulOp {
    pub tile: TileSize,

    /// Whether the elements of each column, and of each row, are contiguous in each input.
    pub a_contiguous: [bool; 2],
    pub b_contiguous: [bool; 2],
    pub bias: BiasType,
    pub has_addend: bool,
    pub activation: UnaryOp,
}

impl MatMulOp {
    /// Return variants which include each layout, bias and activation.
    #[cfg(feature = "testing")]
    pub fn all() -> impl Iterator<Item = MatMulOp> {
        let n_tiles = TileSize::ALL.len() as i32;
        let n_activations = UnaryOp::ALL.len() as i32;
        // The lowest 7 bits contain the flags and type of bias, which has 3 values.
        let without_activation =
            (0..n_tiles).flat_map(|tile| (0..3 << 5).map(move |i| i | tile << 8));
        let activations = (0..n_activations).map(|i| i << 12);
        without_activation
            .chain(activations)
            .map(MatMulOp::from_code)
    }

    /// Return the value that identifies this variant.
    pub fn code(self) -> i32 {
        let Self {
            tile,
            a_contiguous: [a_cols, a_rows],
            b_contiguous: [b_cols, b_rows],
            bias,
            has_addend,
            activation,
        } = self;
        let flags = [a_cols, a_rows, b_cols, b_rows, has_addend];
        let flags = flags.into_iter().enumerate();
        let tile = TileSize::ALL.iter().position(|size| *size == tile);
        let tile = tile.expect("tile size should be in `ALL`") as i32;
        flags.map(|(i, flag)| (flag as i32) << i).sum::<i32>()
            | (bias as i32) << 5
            | tile << 8
            | activation.code() << 12
    }

    /// Return the variant that is identified by a value returned by [`code`](Self::code).
    pub fn from_code(code: i32) -> MatMulOp {
        let flag = |i| code & (1 << i) != 0;
        MatMulOp {
            tile: TileSize::ALL[(code >> 8 & 15) as usize],
            a_contiguous: [flag(0), flag(1)],
            b_contiguous: [flag(2), flag(3)],
            has_addend: flag(4),
            bias: [BiasType::None, BiasType::Rows, BiasType::Columns][(code >> 5 & 3) as usize],
            activation: UnaryOp::ALL[(code >> 12) as usize],
        }
    }
}

/// Compute `activation(a @ b * alpha + bias + addend)`.
pub fn matmul(g: &Group, op: MatMulOp) {
    let [rows, cols, depth] =
        ["matmul.rows", "matmul.cols", "matmul.depth"].map(|name| g.param(name));
    let batch_shape = g.param_array::<{ MAX_DIMS - 2 }>("matmul.batch_shape");
    let grid = g.matrices([rows, cols], batch_shape, op.tile.layout());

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
        strides("matmul.a_strides", op.a_contiguous),
        g.param_array::<{ MAX_DIMS - 2 }>("matmul.a_batch_strides"),
    );
    let b = grid.right_input(
        "b",
        depth,
        strides("matmul.b_strides", op.b_contiguous),
        g.param_array::<{ MAX_DIMS - 2 }>("matmul.b_batch_strides"),
    );
    let bias = match op.bias {
        BiasType::Rows => grid.row_input("bias"),
        BiasType::None | BiasType::Columns => grid.column_input("bias"),
    };
    let addend = grid.input("addend");
    let out = grid.output("result");

    let steps = grid.depth_steps(depth, op.tile.depth_step());
    let product = steps.sum(|step| {
        let a = step.pack_left(|c| a.load(c));
        let b = step.pack_right(|c| b.load(c));
        a.matmul(b)
    });

    let alpha = g.float_param(g.param("matmul.alpha"));
    let args = op_args(g);
    grid.for_each(|c| {
        let mut x = product.load(c) * alpha;
        if op.bias != BiasType::None {
            x = x + bias.load(c);
        }
        if op.has_addend {
            x = x + addend.load(c);
        }
        out.store(c, apply_unary(op.activation, x, args));
    });
}

/// Compute `activation(products + bias + addend)`, where `products` is the result of a matrix
/// multiplication.
pub fn matmul_output(g: &Group, bias_type: BiasType, has_addend: bool, activation: UnaryOp) {
    let [rows, cols] = ["rows", "cols"].map(|name| g.param(name));
    let grid = g.grid([cols.into(), rows.into(), Size::LAUNCH]);
    let strides = [1.into(), cols.into(), rows * cols];
    let products = grid.input("products", strides);
    let bias_strides = match bias_type {
        BiasType::Rows => [0, 1, 0],
        BiasType::None | BiasType::Columns => [1, 0, 0],
    };
    let bias = grid.input("bias", bias_strides);
    let addend = grid.input("addend", strides);
    let out = grid.output("result", strides);
    let args = op_args(g);
    grid.for_each(|c| {
        let mut x = products.load(c);
        if bias_type != BiasType::None {
            x = x + bias.load(c);
        }
        if has_addend {
            x = x + addend.load(c);
        }
        out.store(c, apply_unary(activation, x, args));
    });
}

#[cfg(test)]
mod tests {
    use super::{BiasType, MatMulOp, TileSize};
    use crate::elementwise::UnaryOp;

    #[test]
    fn test_code() {
        let op = MatMulOp {
            tile: TileSize::Shared { rows: 64 },
            a_contiguous: [false, true],
            b_contiguous: [true, false],
            bias: BiasType::Columns,
            has_addend: true,
            activation: UnaryOp::Gelu,
        };
        let other = MatMulOp {
            tile: TileSize::Blocks([4, 2]),
            a_contiguous: [true, false],
            b_contiguous: [false, false],
            bias: BiasType::Rows,
            has_addend: false,
            activation: UnaryOp::Identity,
        };
        for op in [op, other] {
            assert_eq!(MatMulOp::from_code(op.code()), op);
        }
    }
}
