//! Representation of recorded kernels.

use crate::args::Identifier;
use crate::args::params::Param;
use crate::kernel::Kernel;
use crate::size::Size;

/// The maximum number of threads in a workgroup.
pub(crate) const MAX_THREADS: usize = 1024;

/// Identifies a [`Value`]. This is its position in [`Kernel::values`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ValueId(pub usize);

/// Identifies a [`Loop`]. This is its position in [`Kernel::loops`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LoopId(pub usize);

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum Literal {
    F32(f32),
    I32(i32),
    U32(u32),
    Bool(bool),
}

impl Literal {
    pub fn value_type(self) -> ValueType {
        match self {
            Literal::F32(_) => ValueType::F32,
            Literal::I32(_) => ValueType::I32,
            Literal::U32(_) => ValueType::U32,
            Literal::Bool(_) => ValueType::Bool,
        }
    }
}

/// An operator with one operand. Operands are floats unless specified otherwise.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum UnaryOp {
    Neg,
    Abs,
    Ceil,
    Exp,
    Floor,

    /// Compute the natural logarithm.
    Log,

    /// Round to the nearest integer. Ties are rounded to an even one.
    Round,
    Sqrt,
    Tanh,

    /// Convert an integer to a float.
    ToFloat,

    /// Convert a float or signed integer to an unsigned one. Floats are rounded towards zero.
    /// Negative values wrap.
    ToUint,

    /// Convert an unsigned integer to a signed one. Values which are too large wrap.
    ToInt,
}

/// An operator with two operands.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,

    /// Compute the remainder of dividing unsigned integers.
    Rem,

    /// Compute the minimum of floats. The result is not specified if either is NaN.
    Min,

    /// Compute the maximum of floats. The result is not specified if either is NaN.
    Max,

    /// Compute the first float to the power of the second. The result is not specified if the first
    /// is negative.
    Pow,
    Greater,
    Less,
    Equal,

    /// Compute the logical "and" of booleans.
    And,
}

/// An operator which combines the values from each iteration of a loop.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum ReduceOp {
    /// Add floats.
    Sum,

    /// Multiply floats.
    Product,

    /// Compute the maximum of floats.
    Max,

    /// Compute the minimum of unsigned integers.
    Min,
}

impl ReduceOp {
    /// Return the initial value of a reduction.
    pub fn identity(self) -> Literal {
        match self {
            Self::Sum => Literal::F32(0.),
            Self::Product => Literal::F32(1.),
            Self::Max => Literal::F32(f32::MIN),
            Self::Min => Literal::U32(u32::MAX),
        }
    }
}

/// An operation which computes a [`Value`].
///
/// Operands are given by their [`ValueId`]. Values are described below as they are for one element,
/// although kernels can compute several elements at once using vectors.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Op {
    /// Create a constant.
    Literal(Literal),

    /// Calculate a size or stride from constants and the kernel's `u32` parameters.
    ///
    /// This is boxed because it is much larger than other operations.
    Size(Box<Size>),

    /// Get the value of an `f32` parameter.
    FloatParam(Param<f32>),

    /// Get the index of the row that the workgroup computes, in kernels which compute
    /// [`Kind::Rows`].
    RowIndex,

    /// Get the position of the current element in the workgroup's row.
    RowPosition,

    /// Get the index in the batch of the matrix that the workgroup computes part of, in kernels
    /// which compute [`Kind::Matrices`].
    MatrixIndex,

    /// Get the position of the current element in a dimension of [`Kind::Grid`]. Dimension zero is
    /// the innermost.
    GridPosition(usize),

    /// Get the position of the current element in a dimension of a matrix. The matrix is the output,
    /// or an operand of a matrix multiplication.
    MatrixPosition(Axis),

    /// Get the integer that a loop over an [`Extent::Range`] is currently visiting.
    RangeIndex(LoopId),

    /// Get the current element of the matrix that [`Matrices::matmul`] computes.
    Product,

    /// Get the current element of the matrix that [`Matrices::scores`] computes.
    Scores,

    /// Apply an operator to one value.
    Unary(UnaryOp, ValueId),

    /// Apply an operator to two values, which have the same type.
    Binary(BinaryOp, ValueId, ValueId),

    /// Compute `x * y + z` for floats, with a single rounding.
    MulAdd(ValueId, ValueId, ValueId),

    /// Choose between two values of the same type, using a boolean.
    Select {
        condition: ValueId,
        if_true: ValueId,
        if_false: ValueId,
    },

    /// Load the current element of an input, given the input's position in [`Kernel::inputs`].
    ///
    /// The input's [`Access`] determines where this is in the buffer.
    Load(usize),

    /// Load an element of an input from an index that the kernel computes.
    ///
    /// The index must be inside the buffer.
    LoadAt {
        /// Position of the input in [`Kernel::inputs`].
        input: usize,

        /// Index of the element in the buffer.
        index: ValueId,
    },

    /// Load an element of an input from an index that the kernel computes, or use a default value
    /// if a condition is false.
    ///
    /// The index must be inside the buffer if the condition is true.
    LoadOr {
        /// Position of the input in [`Kernel::inputs`].
        input: usize,

        /// Index of the element in the buffer.
        index: ValueId,
        condition: ValueId,
        default: ValueId,
    },

    /// Run a loop which combines values from the workgroup's whole row into one. All threads in the
    /// workgroup get the same value.
    ReduceRow(LoopId),

    /// Run a loop over an [`Extent::Range`] which combines values into one. Each thread computes a
    /// separate value.
    ReduceRange(LoopId),
}

impl Op {
    pub fn operands(&self) -> Vec<ValueId> {
        match *self {
            Op::Literal(_)
            | Op::Size(_)
            | Op::FloatParam(_)
            | Op::RowIndex
            | Op::RowPosition
            | Op::MatrixIndex
            | Op::GridPosition(_)
            | Op::MatrixPosition(_)
            | Op::RangeIndex(_)
            | Op::Product
            | Op::Scores
            | Op::Load(_)
            | Op::ReduceRow(_)
            | Op::ReduceRange(_) => vec![],
            Op::LoadAt { index, .. } => vec![index],
            Op::LoadOr {
                index,
                condition,
                default,
                ..
            } => vec![condition, default, index],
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

    /// The loop this was computed in, or `None` if it was computed outside any loop.
    pub parent: Option<LoopId>,
}

/// The elements that a loop visits.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum Extent {
    /// Part of the workgroup's row, which has this length.
    Row(Param<u32>),

    /// Part of [`Kind::Grid`].
    Grid,

    /// Integers less than a value. Each thread visits all of these.
    Range(ValueId),

    /// Part of an operand of a matrix multiplication, whose rows and columns are these axes.
    Operand([Axis; 2]),

    /// The workgroup's tile of the output matrix.
    MatrixTile,
}

/// A dimension of a matrix.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum Axis {
    /// Rows of the output.
    Row,

    /// Columns of the output.
    Column,

    /// The depth of [`Matrices::matmul`], which has this size.
    Depth(Param<u32>),

    /// The depth of [`Matrices::scores`], which has this size.
    ScoreDepth(Param<u32>),
}

/// Distance between elements in a dimension.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Stride {
    /// Elements are contiguous. This allows faster loads than [`Stride::Param`]. Launches fail if
    /// the parameter is not one.
    Contiguous(Param<u32>),
    Param(Param<u32>),
}

impl Stride {
    pub(crate) fn is_contiguous(self) -> bool {
        matches!(self, Self::Contiguous(_))
    }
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

    /// Subgroups compute a tile that consists of 8x8 blocks, using matrix instructions.
    ///
    /// This is only supported by Metal.
    Blocks {
        /// Number of rows and columns of blocks.
        blocks: [usize; 2],

        /// Number of subgroups. Each computes the whole tile for part of the depth. Using
        /// several allows more threads to run at once if the output is small.
        subgroups: usize,

        /// Only support matrices which can be divided into whole blocks. This makes kernels
        /// faster. Launches fail if the output is smaller than a tile, or if the depth is not a
        /// multiple of the size of a block.
        whole: bool,
    },

    /// Each thread computes `thread_cols` columns of one row, for part of the depth.
    ///
    /// This is for matrices with few rows. Each element of the right operand is used few times,
    /// so many threads are needed to load them fast enough.
    SplitDepth {
        /// Number of columns that each workgroup computes.
        cols: usize,
        thread_cols: usize,

        /// Number of threads that the depth is divided between.
        parts: usize,
    },
}

/// Number of rows and columns in the blocks used by [`MatrixLayout::Blocks`].
pub(crate) const BLOCK: usize = 8;

/// Number of threads in the subgroups used by [`MatrixLayout::Blocks`].
pub(crate) const SUBGROUP_SIZE: usize = 32;

impl MatrixLayout {
    /// Return the number of rows and columns that each workgroup computes.
    pub fn tile(self) -> [usize; 2] {
        match self {
            MatrixLayout::Threads { tile, .. } => tile,
            MatrixLayout::Blocks { blocks, .. } => blocks.map(|n| n * BLOCK),
            MatrixLayout::SplitDepth { cols, .. } => [1, cols],
        }
    }

    /// Return the number of rows and columns of the tile that each thread computes, or computes
    /// part of the depth for.
    ///
    /// Panics if subgroups compute the tile.
    pub(crate) fn thread_tile(self) -> [usize; 2] {
        match self {
            MatrixLayout::Threads { thread_tile, .. } => thread_tile,
            MatrixLayout::SplitDepth { thread_cols, .. } => [1, thread_cols],
            MatrixLayout::Blocks { .. } => panic!("threads don't compute tiles"),
        }
    }

    /// Return the number of parts that threads divide the columns of the tile into.
    ///
    /// Panics if subgroups compute the tile.
    pub(crate) fn threads_per_row(self) -> usize {
        self.tile()[1] / self.thread_tile()[1]
    }

    /// Return the number of threads in each workgroup.
    pub(crate) fn threads(self) -> usize {
        match self {
            MatrixLayout::Threads {
                tile: [rows, cols],
                thread_tile: [thread_rows, thread_cols],
            } => (rows / thread_rows) * (cols / thread_cols),
            MatrixLayout::Blocks { subgroups, .. } => subgroups * SUBGROUP_SIZE,
            MatrixLayout::SplitDepth {
                cols,
                thread_cols,
                parts,
            } => cols / thread_cols * parts,
        }
    }
}

/// A batch of output matrices, which are divided into tiles.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Matrices {
    pub rows: Param<u32>,
    pub cols: Param<u32>,

    /// Shape of the batch, innermost dimension first.
    pub batch_shape: Vec<Param<u32>>,
    pub layout: MatrixLayout,

    /// Computes a tile of the output matrix.
    pub matmul: Option<MatMul>,

    /// Computes values that the left operand of `matmul` is calculated from.
    pub scores: Option<MatMul>,
}

impl Matrices {
    /// Return the matrix multiplications that the kernel can use.
    pub fn matmuls(&self) -> impl Iterator<Item = &MatMul> {
        self.matmul.iter().chain(&self.scores)
    }
}

/// A matrix multiplication.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MatMul {
    pub depth: Param<u32>,

    /// Number of columns of the left operand to process at a time.
    pub depth_step: usize,

    /// Loops which compute the elements of each operand.
    pub left: LoopId,
    pub right: LoopId,
}

/// The position of an element in a dimension of a grid, or in part of one.
///
/// See [`Grid::coords`](crate::grid::Grid::coords) and [`Grid::split`](crate::grid::Grid::split).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Coord {
    #[doc(hidden)]
    Grid(usize),
    #[doc(hidden)]
    Part { split: usize, part: usize },
}

/// A dimension of the grid which contains part of a space with several dimensions.
///
/// See [`Grid::split`](crate::grid::Grid::split).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Split {
    pub dim: usize,
    pub first: Param<u32>,

    /// Sizes of all dimensions except the last one, innermost first.
    pub shape: Vec<Param<u32>>,
}

/// A dimension of the blocks in a [`BlockOutput`](crate::grid::BlockOutput).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BlockDim {
    /// Position of the block, if this dimension is divided between threads.
    pub(crate) coord: Option<Coord>,

    /// Number of elements in each block.
    pub(crate) len: u32,

    /// Number of elements in the output.
    pub(crate) size: Size,
    pub(crate) stride: Size,
}

/// How the elements of a buffer are accessed.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Access {
    /// Rows without gaps between elements.
    Rows {
        row_len: Param<u32>,

        /// Index of the first element in the workgroup's row.
        start: ValueId,
    },

    /// Rows which are broadcast or have gaps between elements.
    StridedRows {
        row_len: Param<u32>,
        start: ValueId,

        /// Distance between elements in a row.
        stride: Param<u32>,

        /// Sizes and strides of the dimensions before the last one, innermost first.
        outer: Vec<[Param<u32>; 2]>,
    },

    /// One contiguous row that every workgroup uses.
    SharedRow { row_len: Param<u32> },

    /// Elements of [`Kind::Grid`], with the stride of each dimension.
    Grid { strides: Vec<Size> },

    /// Elements whose positions are computed by the kernel.
    Indexed {
        /// Coordinates in the grid, and the stride for each.
        outer: Vec<(Coord, Size)>,

        /// Sizes and strides of batch dimensions, innermost first, if the kernel computes
        /// matrices.
        batch: Vec<[Param<u32>; 2]>,

        /// Sizes and strides of the dimensions that the kernel computes positions in.
        dims: Vec<[Size; 2]>,
    },

    /// A block of elements for each position in the grid.
    Block {
        /// Coordinates in the grid, and the stride for each.
        outer: Vec<(Coord, Size)>,
        block: Vec<BlockDim>,
    },

    /// An operand of a matrix multiplication.
    Operand {
        /// The dimensions of the matrix.
        axes: [Axis; 2],

        /// Index of the first element in the matrix.
        start: ValueId,

        /// Strides of the rows and columns.
        strides: [Stride; 2],

        /// Sizes and strides of batch dimensions, innermost first.
        batch: Vec<[Param<u32>; 2]>,
    },

    /// A contiguous batch of matrices with the same shape as the output.
    Matrix { start: ValueId },

    /// One element for each row or column of the output, which is the same for all matrices.
    Vector(Axis),

    /// One element for each row.
    RowValue,

    /// One element for each row, from a buffer with `count` elements which are repeated.
    RepeatedValue { count: Param<u32>, index: ValueId },
}

impl Access {
    /// Return the elements that this can be used to access in a loop.
    pub fn extent(&self) -> Option<Extent> {
        match self {
            Access::Rows { row_len, .. }
            | Access::StridedRows { row_len, .. }
            | Access::SharedRow { row_len } => Some(Extent::Row(*row_len)),
            Access::Grid { .. } | Access::Indexed { .. } | Access::Block { .. } => {
                Some(Extent::Grid)
            }
            Access::Operand { axes, .. } => Some(Extent::Operand(*axes)),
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
            | Access::Indexed { .. }
            | Access::Block { .. }
            | Access::Vector(_)
            | Access::RowValue => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Buffer {
    pub name: Identifier,
    pub element: ElementType,

    /// How the kernel loads elements, if this is an input.
    pub loads: Option<Loads>,
    pub access: Access,
}

/// Types of elements in buffers.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ElementType {
    F32,
    I32,
}

/// How a kernel loads elements of an input.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum Loads {
    /// Elements are only loaded after checking that they are inside the input.
    Checked,

    /// Each launch loads elements, so the input can't be empty.
    Always,
}

/// A value which is stored in the output.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StoreValue {
    /// Index of the element in the buffer, if it isn't given by the output's access.
    pub index: Option<ValueId>,

    /// Don't store the value if this is false.
    pub condition: Option<ValueId>,
    pub value: ValueId,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum LoopBody {
    Reduce(ReduceOp, ValueId),
    Store(Vec<StoreValue>),

    /// Compute an operand of a matrix multiplication.
    Operand(ValueId),

    /// Compute the left operand of [`Matrices::matmul`] by applying a softmax to each row.
    Softmax {
        value: ValueId,

        /// Use zeros for rows where all values are negative infinity, instead of NaNs.
        flush_nans: bool,
    },
}

impl LoopBody {
    /// Return the values computed in each iteration that the loop uses.
    pub fn values(&self) -> Vec<ValueId> {
        match self {
            LoopBody::Reduce(_, value)
            | LoopBody::Operand(value)
            | LoopBody::Softmax { value, .. } => vec![*value],
            LoopBody::Store(stores) => (stores.iter())
                .flat_map(|store| [store.index, store.condition, Some(store.value)])
                .flatten()
                .collect(),
        }
    }

    /// Return how a reduction combines values, and the value computed in each iteration.
    pub fn reduction(&self) -> (ReduceOp, ValueId) {
        match *self {
            LoopBody::Reduce(op, value) => (op, value),
            LoopBody::Store(_) | LoopBody::Operand(_) | LoopBody::Softmax { .. } => {
                unreachable!("loop is not a reduction")
            }
        }
    }

    /// Return the value computed for each element of an operand.
    pub fn operand(&self) -> ValueId {
        match *self {
            LoopBody::Operand(value) | LoopBody::Softmax { value, .. } => value,
            LoopBody::Reduce(..) | LoopBody::Store(_) => unreachable!("loop is not an operand"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Loop {
    /// The loop which contains this one.
    pub parent: Option<LoopId>,
    pub extent: Extent,
    pub body: LoopBody,
}

/// What a kernel computes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Kind {
    /// Each workgroup computes a row.
    Rows,

    /// Threads compute the elements of a grid independently.
    Grid {
        /// Size of each dimension, innermost first.
        shape: Vec<Size>,
        splits: Vec<Split>,
    },

    /// Each workgroup computes a tile of a matrix.
    Matrices(Matrices),
}

/// Types of values in kernels.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum ValueType {
    F32,
    I32,
    U32,
    Bool,
}

impl Kernel {
    /// Return the ID of each entry in [`Kernel::values`].
    pub(crate) fn value_ids(&self) -> impl DoubleEndedIterator<Item = ValueId> + use<> {
        (0..self.values.len()).map(ValueId)
    }

    /// Return the ID of each entry in [`Kernel::loops`].
    pub(crate) fn loop_ids(&self) -> impl Iterator<Item = LoopId> + use<> {
        (0..self.loops.len()).map(LoopId)
    }

    /// Return true if several threads can store to the same element of the output.
    ///
    /// Stores must be atomic in this case.
    pub(crate) fn has_atomic_output(&self) -> bool {
        matches!(self.output.access, Access::Indexed { .. })
    }

    /// Return the shape of the grid that the kernel computes.
    ///
    /// Panics if it computes something else.
    pub(crate) fn grid_shape(&self) -> &[Size] {
        match &self.kind {
            Kind::Grid { shape, .. } => shape,
            Kind::Rows | Kind::Matrices(_) => panic!("kernel doesn't compute a grid"),
        }
    }

    /// Return the matrices that the kernel computes.
    ///
    /// Panics if it computes something else.
    pub(crate) fn matrices(&self) -> &Matrices {
        match &self.kind {
            Kind::Matrices(matrices) => matrices,
            Kind::Rows | Kind::Grid { .. } => panic!("kernel doesn't compute matrices"),
        }
    }

    /// Return the matrix multiplication that computes the output, if there is one.
    pub(crate) fn matmul(&self) -> Option<&MatMul> {
        match &self.kind {
            Kind::Matrices(matrices) => matrices.matmul.as_ref(),
            Kind::Rows | Kind::Grid { .. } => None,
        }
    }

    /// Return the matrix multiplication that computes the output if the kernel uses its result.
    pub(crate) fn used_matmul(&self) -> Option<&MatMul> {
        let is_used = self.values.iter().any(|value| value.op == Op::Product);
        self.matmul().filter(|_| is_used)
    }

    /// Return true if the left operand of a matrix multiplication is computed by a softmax.
    pub(crate) fn is_softmax(&self, matmul: &MatMul) -> bool {
        matches!(self.loops[matmul.left.0].body, LoopBody::Softmax { .. })
    }

    /// Return the size of the arrays that a workgroup uses to share vectors of the left and right
    /// operands, if each thread computes a tile.
    ///
    /// Panics if the kernel has no matrix multiplication.
    pub(crate) fn operand_vecs(&self) -> [usize; 2] {
        let matrices = self.matrices();
        let [rows, cols] = matrices.layout.tile();
        // Scores have the same number of columns as the tile.
        let depth = (matrices.matmuls().map(|matmul| matmul.depth_step)).max();
        let depth = depth.expect("kernel has no matmul");
        [rows * depth / 4, cols * depth / 4]
    }

    /// Return the dimensions of the matrix multiplication operand that a loop computes.
    ///
    /// Panics if it computes something else.
    pub(crate) fn operand_axes(&self, loop_id: LoopId) -> [Axis; 2] {
        match self.loops[loop_id.0].extent {
            Extent::Operand(axes) => axes,
            _ => panic!("loop is not an operand"),
        }
    }

    /// Return the dimension that is contiguous in a buffer that an operand loads from, or `None` if
    /// there isn't one. If there are several buffers like this, the first is used.
    pub(crate) fn contiguous_dim(&self, loop_id: LoopId) -> Option<usize> {
        self.values.iter().find_map(|value| match value.op {
            Op::Load(index) if value.parent == Some(loop_id) => match &self.inputs[index].access {
                Access::Operand { strides, .. } => {
                    strides.iter().position(|stride| stride.is_contiguous())
                }
                _ => None,
            },
            _ => None,
        })
    }

    /// Return the matrix multiplication that computes scores for a softmax, if there is one.
    pub(crate) fn scores(&self) -> Option<&MatMul> {
        match &self.kind {
            Kind::Matrices(matrices) => matrices.scores.as_ref(),
            Kind::Rows | Kind::Grid { .. } => None,
        }
    }

    pub(crate) fn value_type(&self, id: ValueId) -> ValueType {
        match &self.values[id.0].op {
            Op::Literal(literal) => literal.value_type(),
            Op::Size(_)
            | Op::RowIndex
            | Op::RowPosition
            | Op::MatrixIndex
            | Op::GridPosition(_)
            | Op::MatrixPosition(_)
            | Op::RangeIndex(_) => ValueType::U32,
            Op::FloatParam(_) | Op::Product | Op::Scores | Op::MulAdd(..) => ValueType::F32,
            Op::ReduceRow(loop_id) | Op::ReduceRange(loop_id) => {
                let (op, _) = self.loops[loop_id.0].body.reduction();
                op.identity().value_type()
            }
            Op::Unary(UnaryOp::ToUint, _) => ValueType::U32,
            Op::Unary(UnaryOp::ToInt, _) => ValueType::I32,
            Op::Unary(..) => ValueType::F32,
            Op::Binary(op, x, _) => match op {
                BinaryOp::Greater | BinaryOp::Less | BinaryOp::Equal | BinaryOp::And => {
                    ValueType::Bool
                }
                _ => self.value_type(*x),
            },
            Op::Select { if_true, .. } => self.value_type(*if_true),
            Op::Load(input) | Op::LoadAt { input, .. } | Op::LoadOr { input, .. } => {
                match self.inputs[*input].element {
                    ElementType::F32 => ValueType::F32,
                    ElementType::I32 => ValueType::I32,
                }
            }
        }
    }

    /// Return the loops where each value is used. `None` means outside of all loops.
    ///
    /// Values which don't affect the output have no uses.
    pub(crate) fn find_uses(&self) -> Vec<Vec<Option<LoopId>>> {
        // Start from the end so that uses by unused values are ignored.
        let mut uses: Vec<Vec<Option<LoopId>>> = vec![Vec::new(); self.values.len()];
        for loop_id in self.loop_ids() {
            let body = &self.loops[loop_id.0].body;
            if let LoopBody::Store(_) = body {
                for id in body.values() {
                    uses[id.0].push(Some(loop_id));
                }
                if let Some(start) = self.output.access.start() {
                    uses[start.0].push(Some(loop_id));
                }
            }
        }
        if let Some(id) = self.row_value {
            uses[id.0].push(None);
        }
        for id in self.value_ids().rev() {
            if uses[id.0].is_empty() {
                continue;
            }
            let value = &self.values[id.0];
            for operand in value.op.operands() {
                uses[operand.0].push(value.parent);
            }
            match value.op {
                Op::Load(index) => {
                    if let Some(start) = self.inputs[index].access.start() {
                        uses[start.0].push(value.parent);
                    }
                }
                Op::ReduceRow(loop_id) | Op::ReduceRange(loop_id) => {
                    if let Extent::Range(count) = self.loops[loop_id.0].extent {
                        uses[count.0].push(value.parent);
                    }
                    let (_, id) = self.loops[loop_id.0].body.reduction();
                    uses[id.0].push(Some(loop_id));
                }
                Op::Product | Op::Scores => {
                    let matmul = match value.op {
                        Op::Product => self.matmul(),
                        _ => self.scores(),
                    };
                    let matmul = matmul.expect("kernel has no matmul");
                    for loop_id in [matmul.left, matmul.right] {
                        let id = self.loops[loop_id.0].body.operand();
                        uses[id.0].push(Some(loop_id));
                    }
                }
                _ => {}
            }
        }
        uses
    }

    /// Return the sizes that the kernel divides integers by.
    ///
    /// Panics if integers are divided by a value which is not a size or a non-zero constant.
    pub(crate) fn find_nonzero_sizes(&self) -> Vec<Size> {
        let uses = self.find_uses();
        let mut sizes = Vec::new();
        for value in &self.values {
            let Op::Binary(BinaryOp::Div | BinaryOp::Rem, x, divisor) = value.op else {
                continue;
            };
            if self.value_type(x) != ValueType::U32 {
                continue;
            }
            match &self.values[divisor.0].op {
                Op::Literal(Literal::U32(value)) if *value != 0 => {}
                Op::Size(size) => {
                    if !uses[divisor.0].is_empty() && !sizes.contains(&**size) {
                        sizes.push(**size);
                    }
                }
                _ => panic!("integers can only be divided by sizes and non-zero constants"),
            }
        }
        sizes
    }

    /// Return true if an [`Op::LoadOr`] shouldn't use a branch.
    ///
    /// If its condition is false, the first element is loaded and then replaced.
    /// This is faster in loops, but slower for kernels which load many separate elements.
    pub(crate) fn is_branch_free(&self, load: &Value) -> bool {
        load.parent.is_some_and(|parent| {
            let extent = self.loops[parent.0].extent;
            matches!(extent, Extent::Range(_) | Extent::Operand(_))
        })
    }

    /// Remove the inputs that the kernel never loads, and set [`Buffer::loads`] for the others.
    pub(crate) fn remove_unused_inputs(&mut self) {
        // New index of each input.
        let mut indices = Vec::new();
        let inputs = std::mem::take(&mut self.inputs);
        let slots = std::mem::take(&mut self.input_slots);
        for (index, (mut input, slot)) in std::iter::zip(inputs, slots).enumerate() {
            indices.push(self.inputs.len());
            input.loads = self.find_loads(index);
            if input.loads.is_some() {
                self.inputs.push(input);
                self.input_slots.push(slot);
            }
        }
        for value in &mut self.values {
            if let Op::Load(input) | Op::LoadAt { input, .. } | Op::LoadOr { input, .. } =
                &mut value.op
            {
                *input = indices[*input];
            }
        }
    }

    /// Return how elements of an input are loaded, or `None` if they aren't.
    fn find_loads(&self, index: usize) -> Option<Loads> {
        let mut loads = None;
        for value in &self.values {
            match value.op {
                Op::Load(input) | Op::LoadAt { input, .. } if input == index => {
                    return Some(Loads::Always);
                }
                Op::LoadOr { input, .. } if input == index => {
                    if self.is_branch_free(value) {
                        return Some(Loads::Always);
                    }
                    loads = Some(Loads::Checked);
                }
                _ => {}
            }
        }
        loads
    }
}
