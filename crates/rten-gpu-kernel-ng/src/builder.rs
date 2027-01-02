//! Types used to write kernels.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::ops::{Add, Div, Mul, Sub};

use crate::ir::{
    Buffer, BufferId, CompareOp, ExprId, ExprKind, GridKind, ReduceOp, SharedArray, SharedId,
    SharedUsage, Source, Steps, Stmt, SubgroupVars, VarId,
};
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

    /// Declare variables which contain the thread's position in the subgroups of its group.
    ///
    /// Panics if this was already called, if the kernel uses [`thread_position`], or if a name is
    /// already used or is not an identifier.
    ///
    /// [`thread_position`]: Self::thread_position
    pub fn subgroup(self, names: SubgroupNames) -> Subgroup<'k> {
        let mut kernel = self.kernel.borrow_mut();
        kernel.set_grid_kind(GridKind::Groups);
        assert!(kernel.subgroup.is_none(), "subgroup is already declared");
        let [index, lane, count] = [names.index, names.lane, names.count].map(|name| {
            let name = kernel.declare(name);
            kernel.add_var(name)
        });
        kernel.subgroup = Some(SubgroupVars { index, lane, count });
        drop(kernel);
        let [index, lane, count] = [index, lane, count].map(|var| self.expr(ExprKind::Index(var)));
        Subgroup { index, lane, count }
    }

    /// Declare an array which is shared by the threads in a group. Its elements are not
    /// initialized.
    ///
    /// Panics if this is used inside a loop or condition, if the kernel uses
    /// [`thread_position`](Self::thread_position), or if `name` is already used or is not an
    /// identifier.
    pub fn shared_array(self, name: &str, len: u32) -> SharedArrayRef<'k> {
        let mut kernel = self.kernel.borrow_mut();
        kernel.set_grid_kind(GridKind::Groups);
        kernel.check_not_nested("shared arrays");
        let name = kernel.declare(name);
        kernel.shared_arrays.push(SharedArray {
            name,
            len,
            usage: SharedUsage::Unused,
        });
        let id = SharedId(kernel.shared_arrays.len() - 1);
        kernel.body.push(Stmt::Shared(id));
        SharedArrayRef { id, builder: self }
    }

    /// Wait until all threads in the group reach this statement. Values that they stored in shared
    /// arrays can be loaded afterwards.
    ///
    /// Panics if some threads might not reach this, or if the kernel uses
    /// [`thread_position`](Self::thread_position). It can't be used inside loops, or inside
    /// conditions which can be different for threads in the same group.
    pub fn barrier(self) {
        let mut kernel = self.kernel.borrow_mut();
        kernel.set_grid_kind(GridKind::Groups);
        kernel.check_reached_by_group("barriers");
        for array in &mut kernel.shared_arrays {
            array.usage = SharedUsage::Unused;
        }
        kernel.body.push(Stmt::Barrier);
    }

    /// Return the sum of a value from each thread in the subgroup. Use [`let_`](Self::let_) to get the result,
    /// which is the same in all of these threads.
    ///
    /// `let_` panics if some threads might not reach it, in the same way as
    /// [`barrier`](Self::barrier). This panics if the kernel uses
    /// [`thread_position`](Self::thread_position).
    pub fn subgroup_sum(self, value: impl Operand<'k>) -> Load<'k> {
        self.subgroup_reduce(ReduceOp::Sum, value)
    }

    /// Return the maximum of a value from each thread in the subgroup. This has the same
    /// requirements as [`subgroup_sum`](Self::subgroup_sum).
    ///
    /// The result is not specified if any of the values are NaN.
    pub fn subgroup_max(self, value: impl Operand<'k>) -> Load<'k> {
        self.subgroup_reduce(ReduceOp::Max, value)
    }

    pub(crate) fn subgroup_reduce(self, op: ReduceOp, value: impl Operand<'k>) -> Load<'k> {
        let value = value.into_expr(self, Private);
        self.kernel.borrow_mut().set_grid_kind(GridKind::Groups);
        Load {
            source: Source::SubgroupReduce(op, value.id),
            brand: PhantomData,
        }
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
            Source::Shared { array, index } => {
                kernel.check_expr_scope(index);
                kernel.use_shared(array, SharedUsage::Loaded);
            }
            Source::Var(var) => kernel.check_var_scope(var),
            Source::SubgroupReduce(op, value) => {
                kernel.check_expr_scope(value);
                kernel.check_reached_by_group("subgroup reductions");
                if !kernel.subgroup_ops.contains(&op) {
                    kernel.subgroup_ops.push(op);
                }
            }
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
    /// Panics if `name` is already used or is not an identifier.
    pub fn var(self, name: &str, initial: impl Operand<'k>) -> Var<'k> {
        let initial = initial.into_expr(self, Private);
        let mut kernel = self.kernel.borrow_mut();
        kernel.check_expr_scope(initial.id);
        let var = kernel.declare_local(name);
        kernel.body.push(Stmt::Var {
            var,
            initial: initial.id,
        });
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
        let index = kernel.declare_local(name);
        // The step is always the same, so the start determines which values the variable has.
        if steps.is_none_or(|steps| kernel.is_group_uniform(steps.start)) {
            kernel.group_uniform_vars.push(index);
        }
        drop(kernel);
        let body = self.record_block(false, || body(self.expr(ExprKind::Index(index))));

        let mut kernel = self.kernel.borrow_mut();
        // Remove the loop's variable.
        kernel.scope.pop();
        kernel.body.push(Stmt::For {
            index,
            end: end.id,
            steps,
            body,
        });
    }

    /// Run statements if `condition` is true.
    ///
    /// `body` is called once, to record the statements. Variables that it declares can only be used
    /// inside it.
    pub fn if_(self, condition: Expr<'k, bool>, body: impl FnOnce()) {
        let kernel = self.kernel.borrow();
        kernel.check_expr_scope(condition.id);
        let is_group_uniform = kernel.is_group_uniform(condition.id);
        let usage: Vec<_> = (kernel.shared_arrays.iter())
            .map(|array| array.usage)
            .collect();
        drop(kernel);
        let body = self.record_block(is_group_uniform, body);

        let mut kernel = self.kernel.borrow_mut();
        // If the condition is false, barriers in the body have no effect.
        for (array, usage) in kernel.shared_arrays.iter_mut().zip(usage) {
            if usage > array.usage {
                array.usage = usage;
            }
        }
        kernel.body.push(Stmt::If {
            condition: condition.id,
            body,
        });
    }

    /// Return the statements that are recorded by a function.
    ///
    /// `is_group_uniform` is true if either all or none of the threads in a group run the block,
    /// and it only runs once.
    fn record_block(self, is_group_uniform: bool, f: impl FnOnce()) -> Vec<Stmt> {
        let mut kernel = self.kernel.borrow_mut();
        let n_outer_vars = kernel.scope.len();
        let outer_body = std::mem::take(&mut kernel.body);
        kernel.depth += 1;
        kernel.varying_depth += usize::from(!is_group_uniform);
        drop(kernel);

        f();

        let mut kernel = self.kernel.borrow_mut();
        kernel.depth -= 1;
        kernel.varying_depth -= usize::from(!is_group_uniform);
        kernel.scope.truncate(n_outer_vars);
        std::mem::replace(&mut kernel.body, outer_body)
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

use sealed::Private;

mod sealed {
    /// Prevents methods of public traits from being called outside of this crate.
    pub struct Private;
}

/// A float that a statement uses. This can be an expression, a constant or a [`Var`].
///
/// A [`Var`] is read when the statement runs.
pub trait Operand<'k> {
    /// Return an expression which is only valid in the next statement.
    #[doc(hidden)]
    fn into_expr(self, k: Builder<'k>, private: Private) -> Expr<'k, f32>;
}

impl<'k> Operand<'k> for Expr<'k, f32> {
    fn into_expr(self, _: Builder<'k>, _: Private) -> Expr<'k, f32> {
        self
    }
}

impl<'k> Operand<'k> for f32 {
    /// Panics if the value is not finite.
    fn into_expr(self, k: Builder<'k>, _: Private) -> Expr<'k, f32> {
        assert!(self.is_finite(), "constant {self} is not finite");
        k.expr(ExprKind::Constant(self))
    }
}

impl<'k> Operand<'k> for Var<'k> {
    fn into_expr(self, k: Builder<'k>, _: Private) -> Expr<'k, f32> {
        k.expr(ExprKind::Var(self.id))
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
impl_operator!(Sub, sub, f32);
impl_operator!(Mul, mul, u32);
impl_operator!(Mul, mul, f32);
impl_operator!(Div, div, f32);

impl<'k> Expr<'k, f32> {
    /// Compute the exponential function.
    pub fn exp(self) -> Expr<'k, f32> {
        self.builder.expr(ExprKind::Exp(self.id))
    }
}

impl<'k> Expr<'k, u32> {
    /// Return true if this is equal to a constant.
    pub fn equals(self, value: u32) -> Expr<'k, bool> {
        self.compare(CompareOp::Equal, value)
    }

    /// Return true if this is greater than a constant.
    pub fn greater_than(self, value: u32) -> Expr<'k, bool> {
        self.compare(CompareOp::Greater, value)
    }

    fn compare(self, op: CompareOp, value: u32) -> Expr<'k, bool> {
        self.builder.expr(ExprKind::Compare(op, self.id, value))
    }
}

/// Names of the variables declared by [`Builder::subgroup`].
#[derive(Copy, Clone, Debug)]
pub struct SubgroupNames<'a> {
    pub index: &'a str,
    pub lane: &'a str,
    pub count: &'a str,
}

/// The position of a thread in the subgroups of its group.
#[derive(Copy, Clone)]
pub struct Subgroup<'k> {
    /// Position of the subgroup in the group.
    pub index: Expr<'k, u32>,

    /// Position of the thread in the subgroup.
    pub lane: Expr<'k, u32>,

    /// Number of subgroups in the group.
    pub count: Expr<'k, u32>,
}

/// An array which is shared by the threads in a group.
///
/// Between barriers, an array can either be loaded, or be stored by one statement. Each thread must
/// store to different elements, and the index has the same restrictions as for [`Output::store`].
#[derive(Copy, Clone)]
pub struct SharedArrayRef<'k> {
    id: SharedId,
    builder: Builder<'k>,
}

impl<'k> SharedArrayRef<'k> {
    /// Load an element. Use [`Builder::let_`] to get its value, which panics if the array was stored
    /// since the last barrier.
    pub fn load(self, index: Expr<'k, u32>) -> Load<'k> {
        Load {
            source: Source::Shared {
                array: self.id,
                index: index.id,
            },
            brand: PhantomData,
        }
    }

    /// Store an element.
    ///
    /// Panics if the array was already used since the last barrier, or if `index` is not linear.
    pub fn store(self, index: Expr<'k, u32>, value: impl Operand<'k>) {
        let value = value.into_expr(self.builder, Private);
        let mut kernel = self.builder.kernel.borrow_mut();
        kernel.check_expr_scope(index.id);
        kernel.check_expr_scope(value.id);
        assert!(
            kernel.is_linear(index.id),
            "index for storing to \"{}\" is not linear",
            kernel.shared_arrays[self.id.0].name
        );
        kernel.use_shared(self.id, SharedUsage::Stored);
        kernel.body.push(Stmt::StoreShared {
            array: self.id,
            index: index.id,
            value: value.id,
        });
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
            source: Source::Buffer {
                buffer: self.id,
                index: index.id,
            },
            brand: PhantomData,
        }
    }
}

/// A value to load from a buffer, a shared array or a [`Var`], or the result of a subgroup
/// reduction.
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
    pub fn set(self, value: impl Operand<'k>) {
        let value = value.into_expr(self.builder, Private);
        let mut kernel = self.builder.kernel.borrow_mut();
        kernel.check_var_scope(self.id);
        kernel.check_expr_scope(value.id);
        kernel.body.push(Stmt::Assign {
            var: self.id,
            value: value.id,
        });
    }

    /// Add to the value.
    pub fn add_assign(self, value: impl Operand<'k>) {
        self.update(ReduceOp::Sum, value);
    }

    /// Replace the value with the maximum of itself and another value.
    ///
    /// The result is not specified if either is NaN.
    pub fn max_assign(self, value: impl Operand<'k>) {
        self.update(ReduceOp::Max, value);
    }

    pub(crate) fn update(self, op: ReduceOp, value: impl Operand<'k>) {
        let value = value.into_expr(self.builder, Private);
        let mut kernel = self.builder.kernel.borrow_mut();
        kernel.check_var_scope(self.id);
        kernel.check_expr_scope(value.id);
        kernel.body.push(Stmt::Update {
            var: self.id,
            op,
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
    pub fn store(self, index: Expr<'k, u32>, value: impl Operand<'k>) {
        let value = value.into_expr(self.builder, Private);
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
