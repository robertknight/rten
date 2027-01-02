//! Representation of recorded kernels.

/// Identifies a [`Buffer`] by its position in the kernel's list.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct BufferId(pub usize);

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

/// An expression, which has no side effects and doesn't access memory or mutable variables.
#[derive(Debug)]
pub(crate) enum ExprKind {
    /// The position of the thread in a dimension of the grid, or the variable of a loop.
    Index(VarId),

    /// A parameter, given its position in the kernel's list.
    Param(usize),

    /// A constant variable declared by [`Stmt::Let`].
    Var(VarId),
    Add(ExprId, ExprId),
    Mul(ExprId, ExprId),
}

/// A value whose result depends on when it is read.
#[derive(Copy, Clone, Debug)]
pub(crate) enum Source {
    Buffer { buffer: BufferId, index: ExprId },
    Var(VarId),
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
        initial: f32,
    },
    Assign {
        var: VarId,
        value: ExprId,
    },
    AddAssign {
        var: VarId,
        value: ExprId,
    },
    Store {
        buffer: BufferId,
        index: ExprId,
        value: ExprId,
    },

    /// Run statements for each value of `index` from zero to `count - 1`.
    For {
        index: VarId,
        count: ExprId,
        body: Vec<Stmt>,
    },
}
