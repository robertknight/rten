//! Representation of recorded kernels.

/// The maximum number of threads in a workgroup.
pub(crate) const MAX_LANES: usize = 1024;

pub(crate) type ValueId = usize;

/// A `u32` that is passed to the kernel when it is launched.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Param {
    pub(crate) name: &'static str,

    /// Position in the parameter, if it is an array.
    pub(crate) index: Option<usize>,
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
    Exp,
    Log,
    Sqrt,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Greater,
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

    /// The row that the workgroup processes.
    Row,
    Unary(UnaryOp, ValueId),
    Binary(BinaryOp, ValueId, ValueId),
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
            Op::Literal(_) | Op::Param(_) | Op::Row | Op::Load(_) | Op::Reduce(_) => vec![],
            Op::Unary(_, x) => vec![x],
            Op::Binary(_, x, y) => vec![x, y],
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

/// Dimensions of an input which is broadcast or has gaps between elements.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Strides {
    /// Sizes and strides of the dimensions before the last one, innermost first.
    pub outer: Vec<[Param; 2]>,

    /// Distance between elements in a row.
    pub stride: Param,
}

/// An input that is divided into rows.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Input {
    pub name: &'static str,
    pub row_len: Param,

    /// `None` if the input is contiguous.
    pub strides: Option<Strides>,

    /// Index of the first element in the workgroup's row.
    pub start: ValueId,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Output {
    pub name: &'static str,
    pub row_len: Param,
    pub start: ValueId,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum LoopBody {
    Reduce(ReduceOp, ValueId),
    Store(ValueId),
}

/// Visits all elements in a row.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Loop {
    pub row_len: Param,
    pub body: LoopBody,
}

/// A recorded kernel.
///
/// Values are stored in the order they were created, so operands precede the values that use
/// them.
#[derive(Clone, Debug, PartialEq)]
pub struct Kernel {
    pub(crate) values: Vec<Value>,
    pub(crate) inputs: Vec<Input>,
    pub(crate) output: Output,
    pub(crate) loops: Vec<Loop>,
}
