//! Representation of recorded kernels.

/// Identifies a [`Buffer`] by its position in the kernel's list.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct BufferId(pub usize);

/// Identifies a [`SharedArray`] by its position in the kernel's list.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct SharedId(pub usize);

/// Identifies an [`Array`] by its position in the kernel's list.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct ArrayId(pub usize);

/// Identifies an [`ExprKind`] by its position in the kernel's list.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct ExprId(pub usize);

/// Identifies a local variable by its position in the kernel's list.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct VarId(pub usize);

/// Type of the elements in a buffer, and of other values that are stored in memory.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ElementType {
    F32,
    I32,
}

#[derive(Clone, Debug)]
pub(crate) struct Buffer {
    pub name: String,
    pub ty: ElementType,
    pub is_output: bool,

    /// Whether stores to this output are atomic, so that several threads can store to the same
    /// element.
    pub is_atomic: bool,

    /// Whether there is a statement which stores to this buffer.
    pub is_stored: bool,
}

/// An array which is shared by the threads in a group.
#[derive(Clone, Debug)]
pub(crate) struct SharedArray {
    pub name: String,
    pub ty: ElementType,
    pub len: u32,

    /// How the array has been used since the last barrier.
    pub usage: SharedUsage,
}

/// How a shared array may have been used.
#[derive(Clone, Debug, Default)]
pub(crate) struct SharedUsage {
    pub is_loaded: bool,

    /// The [`Stmt::StoreShared`] statements which stored to the array.
    pub stores: Vec<usize>,
}

/// An array of floats where each thread has its own copy.
#[derive(Clone, Debug)]
pub(crate) struct Array {
    pub var: VarId,
    pub len: u32,
}

/// An expression, which has no side effects and doesn't access memory.
#[derive(Clone, Debug)]
pub(crate) enum ExprKind {
    /// A variable declared by the kernel's arguments, such as the position of the thread, or the
    /// variable of a loop.
    Index(VarId),

    /// An integer variable declared by [`Stmt::LetInteger`], and its value.
    Named(VarId, ExprId),

    /// The number of threads in each group.
    GroupSize,

    /// An integer parameter, given its position in the kernel's list.
    Param(usize),

    /// A float parameter, given its position in the kernel's list.
    FloatParam(usize),

    Constant(f32),
    Integer(u32),
    SignedInteger(i32),

    /// A variable declared by [`Stmt::Let`], [`Stmt::LetElement`] or [`Stmt::Var`].
    ///
    /// For a mutable variable, this is only used in the statement that it was created for, because
    /// the value can change afterwards.
    Var(VarId, ElementType),
    Add(ExprId, ExprId),
    Sub(ExprId, ExprId),
    Mul(ExprId, ExprId),
    Div(ExprId, ExprId),

    /// Divide two integers, rounding down. The divisor is the same in all threads.
    DivInteger(ExprId, ExprId),

    /// Compute the remainder of dividing two integers. The divisor is the same in all threads.
    RemInteger(ExprId, ExprId),

    /// Add two `i32` values, wrapping if the result overflows.
    AddSigned(ExprId, ExprId),

    /// Subtract two `i32` values, wrapping if the result overflows.
    SubSigned(ExprId, ExprId),

    /// Return `min(value as u32, size - 1)`, given an `i32` value. The size is the same in all threads
    /// and is not zero.
    ClampIndex {
        value: ExprId,
        size: ExprId,
    },

    /// Apply a function to a float.
    Function(Function, ExprId),

    /// Apply a function to two floats.
    BinaryFunction(BinaryFunction, ExprId, ExprId),

    /// Return `x * y + z`, which is only rounded once.
    MulAdd(ExprId, ExprId, ExprId),

    /// Convert an integer to the nearest float.
    ToFloat(ExprId),

    /// Convert a `u32` to an `i32` with the same bits, or a condition to one if it is true and zero
    /// otherwise.
    ToSigned(ExprId),

    /// Round a float towards zero and convert it to an `i32`.
    RoundToSigned(ExprId),

    /// Compare two `u32` values.
    Compare(CompareOp, ExprId, ExprId),

    /// Compare two floats or two `i32` values. The result is false if one of them is NaN.
    CompareValues(CompareOp, ExprId, ExprId),

    /// Return true if two conditions are both true.
    And(ExprId, ExprId),

    /// Return true if at least one of two conditions is true.
    Or(ExprId, ExprId),

    /// Return true if a condition is false.
    Not(ExprId),

    /// Return the first float or `i32` if a condition is true, or the second one otherwise.
    Select {
        condition: ExprId,
        if_true: ExprId,
        if_false: ExprId,
    },
}

/// A function of a float.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum Function {
    /// The absolute value.
    Abs,
    Ceil,
    Exp,
    Floor,

    /// The natural logarithm.
    Ln,
    Neg,

    /// Round to the nearest integer. Ties are rounded to an even one.
    Round,
    Sqrt,
    Tanh,
}

/// A function of two floats.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum BinaryFunction {
    Max,
    Min,
    Pow,
}

/// Type of a parameter.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum ParamType {
    Float,
    Integer,
}

/// A field of the struct that contains a kernel's parameters.
#[derive(Clone, Debug)]
pub(crate) struct ParamField {
    pub name: String,
    pub ty: ParamType,

    /// The number of elements if this is an array.
    pub len: Option<usize>,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum CompareOp {
    Equal,
    Greater,
    Less,
}

/// A value whose result depends on when it is read.
#[derive(Copy, Clone, Debug)]
pub(crate) enum Source {
    Buffer {
        buffer: BufferId,
        index: ExprId,
    },
    Shared {
        array: SharedId,
        index: ExprId,
    },
    Array {
        array: ArrayId,
        index: ExprId,
    },
    Var(VarId),

    /// A combination of a value from each thread in the subgroup.
    SubgroupReduce(ReduceOp, ExprId),
}

/// An operator which combines several values. Integers only support [`Min`](Self::Min) and
/// [`Max`](Self::Max).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum ReduceOp {
    Sum,
    Product,

    /// Compute the minimum. The result is not specified if any value is NaN.
    Min,

    /// Compute the maximum. The result is not specified if any value is NaN.
    Max,
}

/// A statement in the body of a kernel. Each one generates one statement.
#[derive(Clone, Debug)]
pub(crate) enum Stmt {
    /// Declare a constant variable.
    Let {
        var: VarId,
        ty: ElementType,
        value: Source,
    },

    /// Declare a constant variable which contains a `u32`.
    LetInteger {
        var: VarId,
        value: ExprId,
    },

    /// Declare a constant variable which contains the result of a float or `i32` expression.
    LetElement {
        var: VarId,
        ty: ElementType,
        value: ExprId,
    },

    /// Declare a mutable variable.
    Var {
        var: VarId,
        ty: ElementType,
        initial: ExprId,
    },
    Assign {
        var: VarId,
        value: ExprId,
    },

    /// Combine the value of a variable with another value.
    Update {
        var: VarId,
        ty: ElementType,
        op: ReduceOp,
        value: ExprId,
    },
    Store {
        buffer: BufferId,
        index: ExprId,
        value: ExprId,
    },

    /// Declare an array where all elements are zero.
    Array(ArrayId),

    /// Replace an element of an array.
    StoreArray {
        array: ArrayId,
        index: ExprId,
        value: ExprId,
    },

    /// Add to an element of an array.
    AddAssignArray {
        array: ArrayId,
        index: ExprId,
        value: ExprId,
    },

    /// Declare a shared array.
    Shared(SharedId),
    StoreShared {
        /// Identifies this statement.
        id: usize,
        array: SharedId,
        index: ExprId,
        value: ExprId,
    },

    /// Wait until all threads in the group reach this statement.
    Barrier,
    If {
        condition: ExprId,
        body: Vec<Stmt>,
    },

    /// Run statements for values of `index` which are less than `end`.
    For {
        index: VarId,
        end: ExprId,

        /// The values of `index` to use, or `None` for all integers starting from zero.
        steps: Option<Steps>,
        body: Vec<Stmt>,
    },
}

/// The first value of a loop variable, and the amount which is added after each iteration.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Steps {
    pub start: ExprId,
    pub step: ExprId,
}

/// Variables containing the position of a thread in the subgroups of its group.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SubgroupVars {
    pub index: VarId,
    pub lane: VarId,
    pub count: VarId,
}

/// What the positions in a kernel's grid are.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum GridKind {
    Threads,
    Groups,
}
