//! Types used to write kernels.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::ops::Mul;

use crate::ir::{Buffer, BufferId, ExprId, ExprKind, Stmt};
use crate::kernel::Kernel;

/// Prevents values from being used in a different kernel than the one which created them.
///
/// This makes `'k` invariant, so that the lifetimes of two kernels are never compatible.
type Brand<'k> = PhantomData<fn(&'k ()) -> &'k ()>;

/// Records the operations in a kernel.
#[derive(Copy, Clone)]
pub struct Builder<'k> {
    kernel: &'k RefCell<Kernel>,
    brand: Brand<'k>,
}

impl<'k> Builder<'k> {
    pub(crate) fn new(kernel: &'k RefCell<Kernel>) -> Builder<'k> {
        Builder {
            kernel,
            brand: PhantomData,
        }
    }

    /// Declare a buffer that the kernel reads.
    ///
    /// Panics if `name` is already used or is not an identifier.
    pub fn input(self, name: &str) -> Input<'k> {
        Input {
            id: self.add_buffer(name, false),
            brand: PhantomData,
        }
    }

    /// Declare a buffer that the kernel writes.
    ///
    /// Panics if `name` is already used or is not an identifier.
    pub fn output(self, name: &str) -> Output<'k> {
        Output {
            id: self.add_buffer(name, true),
            builder: self,
        }
    }

    /// Return the position of the thread in the launch, as a variable with the given name.
    ///
    /// Panics if this was already called, or if `name` is already used or is not an identifier.
    pub fn thread_position(self, name: &str) -> Expr<'k, u32> {
        let mut kernel = self.kernel.borrow_mut();
        let name = kernel.declare(name);
        let previous = kernel.thread_position.replace(name);
        assert!(previous.is_none(), "thread position is already declared");
        drop(kernel);
        self.expr(ExprKind::ThreadPosition)
    }

    /// Declare a variable which contains a loaded element.
    ///
    /// Panics if `name` is already used or is not an identifier.
    pub fn let_(self, name: &str, value: Load<'k>) -> Expr<'k, f32> {
        let mut kernel = self.kernel.borrow_mut();
        let var = kernel.declare(name);
        kernel.body.push(Stmt::Load {
            var: var.clone(),
            buffer: value.buffer,
            index: value.index,
        });
        drop(kernel);
        self.expr(ExprKind::Var(var))
    }

    fn add_buffer(self, name: &str, is_output: bool) -> BufferId {
        let mut kernel = self.kernel.borrow_mut();
        let name = kernel.declare(name);
        kernel.buffers.push(Buffer { name, is_output });
        BufferId(kernel.buffers.len() - 1)
    }

    fn expr<T>(self, kind: ExprKind) -> Expr<'k, T> {
        let mut kernel = self.kernel.borrow_mut();
        kernel.exprs.push(kind);
        Expr {
            id: ExprId(kernel.exprs.len() - 1),
            builder: self,
            ty: PhantomData,
        }
    }
}

/// An expression with a value of type `T` in each thread.
#[derive(Copy, Clone)]
pub struct Expr<'k, T> {
    id: ExprId,
    builder: Builder<'k>,
    ty: PhantomData<T>,
}

impl<'k> Mul for Expr<'k, f32> {
    type Output = Expr<'k, f32>;

    fn mul(self, rhs: Self) -> Self {
        self.builder.expr(ExprKind::Mul(self.id, rhs.id))
    }
}

/// A buffer that the kernel reads.
#[derive(Copy, Clone)]
pub struct Input<'k> {
    id: BufferId,
    brand: Brand<'k>,
}

impl<'k> Input<'k> {
    /// Load an element. Use [`Builder::let_`] to get its value.
    pub fn load(self, index: Expr<'k, u32>) -> Load<'k> {
        Load {
            buffer: self.id,
            index: index.id,
            brand: PhantomData,
        }
    }
}

/// An element to load from a buffer.
///
/// This is not an [`Expr`], because the result can depend on when the load happens. Assigning it to
/// a variable using [`Builder::let_`] makes this explicit.
#[must_use = "elements are only loaded if they are passed to `let_`"]
pub struct Load<'k> {
    buffer: BufferId,
    index: ExprId,
    brand: Brand<'k>,
}

/// A buffer that the kernel writes.
#[derive(Copy, Clone)]
pub struct Output<'k> {
    id: BufferId,
    builder: Builder<'k>,
}

impl<'k> Output<'k> {
    /// Store an element.
    pub fn store(self, index: Expr<'k, u32>, value: Expr<'k, f32>) {
        let mut kernel = self.builder.kernel.borrow_mut();
        kernel.body.push(Stmt::Store {
            buffer: self.id,
            index: index.id,
            value: value.id,
        });
    }
}
