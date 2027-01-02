//! Representation of recorded kernels.

/// Identifies a [`Buffer`] by its position in the kernel's list.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct BufferId(pub usize);

/// Identifies a [`SharedArray`] by its position in the kernel's list.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct SharedId(pub usize);

/// Identifies an [`ExprKind`] by its position in the kernel's list.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct ExprId(pub usize);

/// Identifies a local variable by its position in the kernel's list.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct VarId(pub usize);

/// A buffer of floats.
#[derive(Debug)]
pub(crate) struct Buffer {
    pub name: String,
    pub is_output: bool,

    /// Whether there is a statement which stores to this buffer.
    pub is_stored: bool,
}

/// An array of floats which is shared by the threads in a group.
#[derive(Debug)]
pub(crate) struct SharedArray {
    pub name: String,
    pub len: u32,

    /// How the array has been used since the last barrier.
    pub usage: SharedUsage,
}

/// Later values are more restrictive.
#[derive(Copy, Clone, Debug, PartialEq, PartialOrd)]
pub(crate) enum SharedUsage {
    Unused,
    Loaded,
    Stored,
}

/// An expression, which has no side effects and doesn't access memory.
#[derive(Debug)]
pub(crate) enum ExprKind {
    /// A variable declared by the kernel's arguments, such as the position of the thread, or the
    /// variable of a loop.
    Index(VarId),

    /// The number of threads in each group.
    GroupSize,

    /// A parameter, given its position in the kernel's list.
    Param(usize),

    Constant(f32),

    /// A variable declared by [`Stmt::Let`] or [`Stmt::Var`].
    ///
    /// For a mutable variable, this is only used in the statement that it was created for, because
    /// the value can change afterwards.
    Var(VarId),
    Add(ExprId, ExprId),
    Sub(ExprId, ExprId),
    Mul(ExprId, ExprId),
    Div(ExprId, ExprId),

    /// Compute the exponential function of a float.
    Exp(ExprId),

    /// Compare an integer with a constant.
    Compare(CompareOp, ExprId, u32),
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum CompareOp {
    Equal,
    Greater,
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
    Var(VarId),

    /// A combination of a value from each thread in the subgroup.
    SubgroupReduce(ReduceOp, ExprId),
}

/// An operator which combines several floats.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum ReduceOp {
    Sum,

    /// Compute the maximum. The result is not specified if any value is NaN.
    Max,
}

/// A statement in the body of a kernel. Each one generates one statement.
#[derive(Debug)]
pub(crate) enum Stmt {
    /// Declare a constant variable.
    Let {
        var: VarId,
        value: Source,
    },

    /// Declare a mutable variable.
    Var {
        var: VarId,
        initial: ExprId,
    },
    Assign {
        var: VarId,
        value: ExprId,
    },

    /// Combine the value of a variable with another value.
    Update {
        var: VarId,
        op: ReduceOp,
        value: ExprId,
    },
    Store {
        buffer: BufferId,
        index: ExprId,
        value: ExprId,
    },

    /// Declare a shared array.
    Shared(SharedId),
    StoreShared {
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
