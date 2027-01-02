//! Types used to write kernels.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::ops::{Add, Mul};

use crate::ir::{Buffer, BufferId, ExprId, ExprKind, GridKind, Source, Steps, Stmt, VarId};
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
    /// Kernels which don't use this or groups are launched with a single thread.
    ///
    /// Panics if this was already called, if the kernel uses groups, if a name is already used or is
    /// not an identifier, or unless there are between one and three dimensions.
    pub fn thread_position<const N: usize>(self, names: [&str; N]) -> [Expr<'k, u32>; N] {
        self.grid_position(names, GridKind::Threads)
    }

    /// Declare variables which contain the position of the thread's group in each dimension of the
    /// grid that the kernel is launched with.
    ///
    /// Panics if this was already called, if the kernel uses [`thread_position`], if a name is
    /// already used or is not an identifier, or unless there are between one and three dimensions.
    ///
    /// [`thread_position`]: Self::thread_position
    pub fn group_position<const N: usize>(self, names: [&str; N]) -> [Expr<'k, u32>; N] {
        self.grid_position(names, GridKind::Groups)
    }

    fn grid_position<const N: usize>(self, names: [&str; N], kind: GridKind) -> [Expr<'k, u32>; N] {
        assert!((1..=3).contains(&N), "grids have one to three dimensions");
        let mut kernel = self.kernel.borrow_mut();
        kernel.set_grid_kind(kind);
        assert!(
            kernel.grid_position.is_empty(),
            "position in the grid is already declared"
        );
        let vars = names.map(|name| {
            let name = kernel.declare(name);
            kernel.add_var(name)
        });
        kernel.grid_position = vars.to_vec();
        drop(kernel);
        vars.map(|var| self.expr(ExprKind::Index(var)))
    }

    /// Declare a variable which contains the thread's position in its group.
    ///
    /// Panics if this was already called, if the kernel uses [`thread_position`], or if `name` is
    /// already used or is not an identifier.
    ///
    /// [`thread_position`]: Self::thread_position
    pub fn local_position(self, name: &str) -> Expr<'k, u32> {
        let mut kernel = self.kernel.borrow_mut();
        kernel.set_grid_kind(GridKind::Groups);
        assert!(
            kernel.local_position.is_none(),
            "local position is already declared"
        );
        let name = kernel.declare(name);
        let var = kernel.add_var(name);
        kernel.local_position = Some(var);
        drop(kernel);
        self.expr(ExprKind::Index(var))
    }

    /// Return the number of threads in each group. This is chosen when the kernel is launched.
    ///
    /// Panics if the kernel uses [`thread_position`](Self::thread_position).
    pub fn group_size(self) -> Expr<'k, u32> {
        let mut kernel = self.kernel.borrow_mut();
        kernel.set_grid_kind(GridKind::Groups);
        kernel.uses_group_size = true;
        drop(kernel);
        self.expr(ExprKind::GroupSize)
    }

    /// Declare a constant variable which contains a loaded value.
    ///
    /// Panics if `name` is already used or is not an identifier.
    pub fn let_(self, name: &str, value: Load<'k>) -> Expr<'k, f32> {
        let mut kernel = self.kernel.borrow_mut();
        match value.source {
            Source::Buffer { index, .. } => kernel.check_expr_scope(index),
            Source::Var(var) => kernel.check_var_scope(var),
        }
        let var = kernel.declare_local(name);
        kernel.body.push(Stmt::Let {
            var,
            value: value.source,
        });
        drop(kernel);
        self.expr(ExprKind::Var(var))
    }

    /// Declare a variable which can be modified.
    ///
    /// Panics if `name` is already used or is not an identifier, or if `initial` is not finite.
    pub fn var(self, name: &str, initial: f32) -> Var<'k> {
        assert!(initial.is_finite(), "initial value is not finite");
        let mut kernel = self.kernel.borrow_mut();
        let var = kernel.declare_local(name);
        kernel.body.push(Stmt::Var { var, initial });
        Var {
            id: var,
            builder: self,
        }
    }

    /// Run a loop, where the variable `name` has each value from zero to `end - 1`.
    ///
    /// `body` is called once, to record the statements in the loop. Variables that it declares can
    /// only be used inside the loop, and their names can be used again afterwards.
    ///
    /// Panics if `name` is already used or is not an identifier.
    pub fn for_(self, name: &str, end: Expr<'k, u32>, body: impl FnOnce(Expr<'k, u32>)) {
        self.add_loop(name, end, None, body);
    }

    /// Run a loop, where the variable `name` starts from `start` and increases by `step` after each
    /// iteration, while it is less than `end`.
    ///
    /// The threads in a group can divide values between them by starting from
    /// [`local_position`](Self::local_position) and using [`group_size`](Self::group_size) as the
    /// step. In this case, each value is only used by one thread in the group.
    ///
    /// See [`for_`](Self::for_) for details of `body`.
    ///
    /// Panics if `name` is already used or is not an identifier, or if `step` is not calculated from
    /// only parameters and the group size.
    pub fn for_step(
        self,
        name: &str,
        start: Expr<'k, u32>,
        end: Expr<'k, u32>,
        step: Expr<'k, u32>,
        body: impl FnOnce(Expr<'k, u32>),
    ) {
        let kernel = self.kernel.borrow();
        kernel.check_expr_scope(start.id);
        assert!(
            kernel.is_uniform(step.id),
            "step for loop \"{name}\" can be different in each thread"
        );
        drop(kernel);
        let steps = Steps {
            start: start.id,
            step: step.id,
        };
        self.add_loop(name, end, Some(steps), body);
    }

    fn add_loop(
        self,
        name: &str,
        end: Expr<'k, u32>,
        steps: Option<Steps>,
        body: impl FnOnce(Expr<'k, u32>),
    ) {
        let mut kernel = self.kernel.borrow_mut();
        kernel.check_expr_scope(end.id);
        let n_outer_vars = kernel.scope.len();
        let index = kernel.declare_local(name);
        let outer_body = std::mem::take(&mut kernel.body);
        drop(kernel);

        body(self.expr(ExprKind::Index(index)));

        let mut kernel = self.kernel.borrow_mut();
        kernel.scope.truncate(n_outer_vars);
        let body = std::mem::replace(&mut kernel.body, outer_body);
        kernel.body.push(Stmt::For {
            index,
            end: end.id,
            steps,
            body,
        });
    }

    fn add_buffer(self, name: &str, is_output: bool) -> BufferId {
        let mut kernel = self.kernel.borrow_mut();
        let name = kernel.declare(name);
        kernel.buffers.push(Buffer {
            name,
            is_output,
            is_stored: false,
        });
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
impl_operator!(Add, add, f32);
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
            source: Source::Buffer {
                buffer: self.id,
                index: index.id,
            },
            brand: PhantomData,
        }
    }
}

/// A value to load from a buffer or a [`Var`].
///
/// This is not an [`Expr`], because the result can depend on when the load happens. Assigning it to
/// a variable using [`Builder::let_`] makes this explicit.
#[must_use = "values are only loaded if they are passed to `let_`"]
pub struct Load<'k> {
    source: Source,
    brand: Brand<'k>,
}

/// A variable which can be modified. Each thread has its own value.
#[derive(Copy, Clone)]
pub struct Var<'k> {
    id: VarId,
    builder: Builder<'k>,
}

impl<'k> Var<'k> {
    /// Load the current value. Use [`Builder::let_`] to get the result.
    pub fn get(self) -> Load<'k> {
        Load {
            source: Source::Var(self.id),
            brand: PhantomData,
        }
    }

    /// Replace the value.
    pub fn set(self, value: Expr<'k, f32>) {
        let mut kernel = self.builder.kernel.borrow_mut();
        kernel.check_var_scope(self.id);
        kernel.check_expr_scope(value.id);
        kernel.body.push(Stmt::Assign {
            var: self.id,
            value: value.id,
        });
    }

    /// Add to the value.
    pub fn add_assign(self, value: Expr<'k, f32>) {
        let mut kernel = self.builder.kernel.borrow_mut();
        kernel.check_var_scope(self.id);
        kernel.check_expr_scope(value.id);
        kernel.body.push(Stmt::AddAssign {
            var: self.id,
            value: value.id,
        });
    }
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
    /// must be a sum of positions and loop variables multiplied by strides, and an optional
    /// offset. Strides and offsets are calculated from parameters and the group size. [`Kernel::check_launch`] checks their values.
    ///
    /// Panics if `index` doesn't have this form, or if the kernel already stores to this output.
    pub fn store(self, index: Expr<'k, u32>, value: Expr<'k, f32>) {
        let mut kernel = self.builder.kernel.borrow_mut();
        kernel.check_expr_scope(index.id);
        kernel.check_expr_scope(value.id);
        let Buffer {
            name, is_stored, ..
        } = &kernel.buffers[self.id.0];
        assert!(
            kernel.is_linear(index.id),
            "index for storing to \"{name}\" is not linear"
        );
        assert!(!is_stored, "output \"{name}\" is already stored");
        kernel.buffers[self.id.0].is_stored = true;
        kernel.body.push(Stmt::Store {
            buffer: self.id,
            index: index.id,
            value: value.id,
        });
    }
}
