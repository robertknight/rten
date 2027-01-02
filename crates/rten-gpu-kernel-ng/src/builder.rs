//! Types used to write kernels.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::ops::{Add, Mul};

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

    /// Declare an integer that is passed to the kernel when it is launched.
    ///
    /// Panics if `name` is already used or is not an identifier.
    pub fn param(self, name: &str) -> Expr<'k, u32> {
        let mut kernel = self.kernel.borrow_mut();
        let name = kernel.declare(name);
        kernel.params.push(name);
        let index = kernel.params.len() - 1;
        drop(kernel);
        self.expr(ExprKind::Param(index))
    }

    /// Declare variables which contain the thread's position in each dimension of the grid that the
    /// kernel is launched with.
    ///
    /// Kernels which don't call this are launched with a single thread.
    ///
    /// Panics if this was already called, if a name is already used or is not an identifier, or
    /// unless there are between one and three dimensions.
    pub fn thread_position<const N: usize>(self, names: [&str; N]) -> [Expr<'k, u32>; N] {
        assert!((1..=3).contains(&N), "grids have one to three dimensions");
        let mut kernel = self.kernel.borrow_mut();
        assert!(
            kernel.thread_position.is_empty(),
            "thread position is already declared"
        );
        for name in names {
            let name = kernel.declare(name);
            kernel.thread_position.push(name);
        }
        drop(kernel);
        std::array::from_fn(|dim| self.expr(ExprKind::ThreadPosition(dim)))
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

macro_rules! impl_operator {
    ($trait:ident, $method:ident, $ty:ty) => {
        impl<'k> $trait for Expr<'k, $ty> {
            type Output = Expr<'k, $ty>;

            fn $method(self, rhs: Self) -> Self {
                self.builder.expr(ExprKind::$trait(self.id, rhs.id))
            }
        }
    };
}

impl_operator!(Add, add, u32);
impl_operator!(Mul, mul, u32);
impl_operator!(Mul, mul, f32);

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
    ///
    /// Each thread must store to a different element. To make it possible to check this, `index`
    /// must be a sum of thread positions multiplied by strides, and an optional offset. Strides and
    /// offsets are calculated from parameters. [`Kernel::check_launch`] checks their values.
    ///
    /// Panics if `index` doesn't have this form, or if the kernel already stores to this output.
    pub fn store(self, index: Expr<'k, u32>, value: Expr<'k, f32>) {
        let mut kernel = self.builder.kernel.borrow_mut();
        let name = &kernel.buffers[self.id.0].name;
        assert!(
            kernel.is_linear(index.id),
            "index for storing to \"{name}\" is not linear"
        );
        let is_stored = (kernel.body.iter())
            .any(|stmt| matches!(stmt, Stmt::Store { buffer, .. } if *buffer == self.id));
        assert!(!is_stored, "output \"{name}\" is already stored");
        kernel.body.push(Stmt::Store {
            buffer: self.id,
            index: index.id,
            value: value.id,
        });
    }
}
