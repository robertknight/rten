//! Representation of recorded kernels.

/// Identifies a [`Buffer`] by its position in the kernel's list.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct BufferId(pub usize);

/// Identifies an [`ExprKind`] by its position in the kernel's list.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct ExprId(pub usize);

/// A buffer of floats.
#[derive(Debug)]
pub(crate) struct Buffer {
    pub name: String,
    pub is_output: bool,
}

/// An expression, which has no side effects and doesn't access memory.
#[derive(Debug)]
pub(crate) enum ExprKind {
    /// The position of the thread in a dimension of the grid.
    ThreadPosition(usize),

    /// A parameter, given its position in the kernel's list.
    Param(usize),

    /// A variable declared by an earlier statement.
    Var(String),
    Add(ExprId, ExprId),
    Mul(ExprId, ExprId),
}

/// A statement in the body of a kernel. Each one generates one statement.
#[derive(Debug)]
pub(crate) enum Stmt {
    /// Declare a variable containing an element of a buffer.
    Load {
        var: String,
        buffer: BufferId,
        index: ExprId,
    },
    Store {
        buffer: BufferId,
        index: ExprId,
        value: ExprId,
    },
}
