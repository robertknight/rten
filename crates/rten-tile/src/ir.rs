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
            Access::RowValue | Access::RepeatedValue { .. } => None,
        }
    }

    /// Return the index of the first element that the workgroup uses, if it depends on the row.
    pub fn row_start(&self) -> Option<ValueId> {
        match self {
            Access::Rows { start, .. } | Access::StridedRows { start, .. } => Some(*start),
            Access::RepeatedValue { index, .. } => Some(*index),
            Access::SharedRow { .. } | Access::Grid { .. } | Access::RowValue => None,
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
    /// `None` if each workgroup computes a row.
    pub(crate) grid: Option<Vec<Param>>,
}
