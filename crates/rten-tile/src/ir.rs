//! Representation of recorded kernels.

/// The maximum number of threads in a workgroup.
pub(crate) const MAX_LANES: usize = 1024;

pub(crate) type ValueId = usize;

/// A 32-bit value that is passed to the kernel when it is launched.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Param {
    /// Path of the field in the kernel's parameters, such as `shape` or `shape.dims`.
    pub name: &'static str,

    /// Position in the parameter, if it is an array.
    pub index: Option<usize>,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum Literal {
    F32(f32),
    U32(u32),
    Bool(bool),
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum UnaryOp {
    Neg,
    Abs,
    Ceil,
    Exp,
    Floor,
    Log,

    /// Round to the nearest integer. Ties are rounded to an even one.
    Round,
    Sqrt,
    Tanh,

    /// Convert an integer to a float.
    ToFloat,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Min,
    Max,
    Pow,
    Greater,
    Less,
    Equal,
    And,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum ReduceOp {
    Sum,
    Max,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum Op {
    Literal(Literal),
    Param(Param),
    FloatParam(Param),

    /// The row that the workgroup processes.
    Row,

    /// The matrix that the workgroup computes part of.
    Matrix,

    /// An element of the result of [`Kernel::matmul`].
    Product,
    Unary(UnaryOp, ValueId),
    Binary(BinaryOp, ValueId, ValueId),

    /// Compute `x * y + z` with a single rounding.
    MulAdd(ValueId, ValueId, ValueId),
    Select {
        condition: ValueId,
        if_true: ValueId,
        if_false: ValueId,
    },

    /// Load elements of an input, given its position in [`Kernel::inputs`].
    Load(usize),

    /// The result of the loop with this position in [`Kernel::loops`].
    Reduce(usize),
}

impl Op {
    pub fn operands(&self) -> Vec<ValueId> {
        match *self {
            Op::Literal(_)
            | Op::Param(_)
            | Op::FloatParam(_)
            | Op::Row
            | Op::Matrix
            | Op::Product
            | Op::Load(_)
            | Op::Reduce(_) => vec![],
            Op::Unary(_, x) => vec![x],
            Op::Binary(_, x, y) => vec![x, y],
            Op::MulAdd(x, y, z) => vec![x, y, z],
            Op::Select {
                condition,
                if_true,
                if_false,
            } => vec![condition, if_true, if_false],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Value {
    pub op: Op,

    /// The loop this was computed in, or `None` if it is the same for all threads.
    pub parent: Option<usize>,
}

/// The elements that a loop visits.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum Extent {
    /// Part of the workgroup's row, which has this length.
    Row(Param),

    /// Part of [`Kernel::grid`].
    Grid,

    /// Part of an operand of a matrix multiplication with this depth.
    Operand(Side, Param),

    /// The workgroup's tile of the output matrix.
    MatrixTile,
}

/// An operand of a matrix multiplication.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum Side {
    /// The dimensions are rows of the output and depth.
    Left,

    /// The dimensions are depth and columns of the output.
    Right,
}

/// A dimension of the output matrix.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum Axis {
    Row,
    Column,
}

/// Distance between elements in a dimension.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Stride {
    /// Elements are contiguous. This allows faster loads than a parameter whose value is one.
    One,
    Param(Param),
}

/// How the threads of a workgroup divide a tile of a matrix.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum MatrixLayout {
    /// Each thread computes a tile of size `thread_tile`. Both sizes are numbers of rows and
    /// columns.
    Threads {
        tile: [usize; 2],
        thread_tile: [usize; 2],
    },

    /// One subgroup computes a tile that consists of 8x8 blocks, using matrix instructions.
    /// `blocks` is the number of rows and columns of blocks.
    ///
    /// This is only supported by Metal.
    Blocks { blocks: [usize; 2] },
}

/// Number of rows and columns in the blocks used by [`MatrixLayout::Blocks`].
pub(crate) const BLOCK: usize = 8;

/// Number of threads in the subgroups used by [`MatrixLayout::Blocks`].
const SUBGROUP_SIZE: usize = 32;

impl MatrixLayout {
    /// Return the number of rows and columns that each workgroup computes.
    pub fn tile(self) -> [usize; 2] {
        match self {
            MatrixLayout::Threads { tile, .. } => tile,
            MatrixLayout::Blocks { blocks } => blocks.map(|n| n * BLOCK),
        }
    }

    /// Return the number of threads in each workgroup.
    pub fn threads(self) -> usize {
        match self {
            MatrixLayout::Threads {
                tile: [rows, cols],
                thread_tile: [thread_rows, thread_cols],
            } => (rows / thread_rows) * (cols / thread_cols),
            MatrixLayout::Blocks { .. } => SUBGROUP_SIZE,
        }
    }
}

/// A batch of output matrices, which are divided into tiles.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Matrices {
    pub rows: Param,
    pub cols: Param,

    /// Shape of the batch, innermost dimension first.
    pub batch_shape: Vec<Param>,
    pub layout: MatrixLayout,
}

/// A matrix multiplication whose result is a tile of the output matrix.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MatMul {
    pub depth: Param,

    /// Number of columns of the left operand to process at a time.
    pub depth_step: usize,

    /// Loops which compute the elements of each operand.
    pub left: usize,
    pub right: usize,
}

/// How the elements of a buffer are accessed.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Access {
    /// Rows without gaps between elements.
    Rows {
        row_len: Param,

        /// Index of the first element in the workgroup's row.
        start: ValueId,
    },

    /// Rows which are broadcast or have gaps between elements.
    StridedRows {
        row_len: Param,
        start: ValueId,

        /// Distance between elements in a row.
        stride: Param,

        /// Sizes and strides of the dimensions before the last one, innermost first.
        outer: Vec<[Param; 2]>,
    },

    /// One contiguous row that every workgroup uses.
    SharedRow { row_len: Param },

    /// Elements of [`Kernel::grid`], with the stride of each dimension.
    Grid { strides: Vec<Param> },

    /// An operand of a matrix multiplication.
    Operand {
        side: Side,
        depth: Param,

        /// Index of the first element in the matrix.
        start: ValueId,

        /// Strides of the rows and columns.
        strides: [Stride; 2],

        /// Sizes and strides of batch dimensions, innermost first.
        batch: Vec<[Param; 2]>,
    },

    /// A contiguous batch of matrices with the same shape as the output.
    Matrix { start: ValueId },

    /// One element for each row or column of the output, which is the same for all matrices.
    Vector(Axis),

    /// One element for each row.
    RowValue,

    /// One element for each row, from a buffer with `count` elements which are repeated.
    RepeatedValue { count: Param, index: ValueId },
}

impl Access {
    /// Return the elements that this can be used to access in a loop.
    pub fn extent(&self) -> Option<Extent> {
        match self {
            Access::Rows { row_len, .. }
            | Access::StridedRows { row_len, .. }
            | Access::SharedRow { row_len } => Some(Extent::Row(*row_len)),
            Access::Grid { .. } => Some(Extent::Grid),
            Access::Operand { side, depth, .. } => Some(Extent::Operand(*side, *depth)),
            Access::Matrix { .. } | Access::Vector(_) => Some(Extent::MatrixTile),
            Access::RowValue | Access::RepeatedValue { .. } => None,
        }
    }

    /// Return the index of the first element that the workgroup's row or matrix uses, if it
    /// depends on this.
    pub fn start(&self) -> Option<ValueId> {
        match self {
            Access::Rows { start, .. }
            | Access::StridedRows { start, .. }
            | Access::Operand { start, .. }
            | Access::Matrix { start } => Some(*start),
            Access::RepeatedValue { index, .. } => Some(*index),
            Access::SharedRow { .. }
            | Access::Grid { .. }
            | Access::Vector(_)
            | Access::RowValue => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Buffer {
    pub name: &'static str,
    pub access: Access,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum LoopBody {
    Reduce(ReduceOp, ValueId),
    Store(ValueId),

    /// Compute an operand of [`Kernel::matmul`].
    Operand(ValueId),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Loop {
    pub extent: Extent,
    pub body: LoopBody,
}

/// A recorded kernel.
///
/// Values are stored in the order they were created, so operands precede the values that use
/// them.
#[derive(Clone, Debug, PartialEq)]
pub struct Kernel {
    pub(crate) values: Vec<Value>,
    pub(crate) inputs: Vec<Buffer>,
    pub(crate) output: Buffer,
    pub(crate) loops: Vec<Loop>,

    /// The value that is stored for each row, if the output's access is `RowValue`.
    pub(crate) row_value: Option<ValueId>,

    /// Shape of the grid of elements that the kernel computes, innermost first. This is
    /// `None` if each workgroup computes a row or matrix tile.
    pub(crate) grid: Option<Vec<Param>>,

    /// The matrices that the kernel computes, if each workgroup computes a tile of a matrix.
    pub(crate) matrices: Option<Matrices>,
    pub(crate) matmul: Option<MatMul>,
}
