//! Types used to write kernels.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::ops::{Add, Div, Mul, Neg, Not, Range, Rem, Sub};

use crate::args::InputSlot;
use crate::ir::{
    Array, ArrayId, BinaryFunction, Buffer, BufferId, CompareOp, ElementType, ExprId, ExprKind,
    Function, GridKind, ParamType, ReduceOp, SharedArray, SharedId, SharedUsage, Source, Steps,
    Stmt, SubgroupVars, VarId,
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

    /// Declare a buffer that the kernel reads, which has the same name as the input.
    ///
    /// Panics if the name is already used or is not an identifier.
    pub fn input(self, input: InputSlot) -> Input<'k> {
        self.typed_input(input)
    }

    /// Declare a buffer that the kernel reads, which contains values of type `T`. Otherwise this is
    /// the same as [`input`](Self::input).
    pub fn typed_input<T: Element>(self, input: InputSlot) -> Input<'k, T> {
        self.add_input(input.name())
    }

    /// Declare a buffer that the kernel reads, for tests which don't have a
    /// [`KernelTemplate`](crate::KernelTemplate).
    #[cfg(test)]
    pub(crate) fn named_input(self, name: &str) -> Input<'k> {
        self.add_input(name)
    }

    /// Declare an input in the same way as [`named_input`](Self::named_input), with a given type.
    #[cfg(test)]
    pub(crate) fn named_typed_input<T: Element>(self, name: &str) -> Input<'k, T> {
        self.add_input(name)
    }

    fn add_input<T: Element>(self, name: &str) -> Input<'k, T> {
        Input {
            id: self.add_buffer(name, T::TYPE, false),
            builder: self,
            ty: PhantomData,
        }
    }

    /// Declare the buffer that the kernel writes, which is named `output`.
    ///
    /// Panics if this was already called, or if the name is used for something else.
    pub fn output<T: Element>(self) -> Output<'k, T> {
        self.add_output("output")
    }

    /// Declare the buffer that the kernel writes, like [`output`](Self::output), for kernels where
    /// several threads can store to the same element.
    ///
    /// Use [`output`](Self::output) if each thread stores to a different element.
    pub fn atomic_output<T: Element>(self) -> AtomicOutput<'k, T> {
        self.add_atomic_output("output")
    }

    pub(crate) fn add_atomic_output<T: Element>(self, name: &str) -> AtomicOutput<'k, T> {
        let output = self.add_output(name);
        self.kernel.borrow_mut().buffers[output.id.0].is_atomic = true;
        AtomicOutput { output }
    }

    /// Declare a buffer that the kernel writes, for tests which have several.
    #[cfg(test)]
    pub(crate) fn named_output<T: Element>(self, name: &str) -> Output<'k, T> {
        self.add_output(name)
    }

    fn add_output<T: Element>(self, name: &str) -> Output<'k, T> {
        Output {
            id: self.add_buffer(name, T::TYPE, true),
            builder: self,
            ty: PhantomData,
        }
    }

    /// Declare an integer that is passed to the kernel when it is launched, for tests which don't have
    /// a [`KernelTemplate`](crate::KernelTemplate).
    #[cfg(test)]
    pub(crate) fn param(self, name: &str) -> Expr<'k, u32> {
        let mut params = self.add_param_field(name, ParamType::Integer, None);
        self.expr(ExprKind::Param(params.next().unwrap()))
    }

    /// Add a field to the kernel's parameters. `len` is the number of elements if it is an array.
    ///
    /// Returns the position of each value that the field contains, in the kernel's list.
    pub(crate) fn add_param_field(
        self,
        name: &str,
        ty: ParamType,
        len: Option<usize>,
    ) -> Range<usize> {
        let mut kernel = self.kernel.borrow_mut();
        let start = kernel.params.len();
        kernel.add_param_field(name, ty, len);
        start..kernel.params.len()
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

    /// Declare variables which contain the thread's position in each dimension of its group.
    ///
    /// Panics if this was already called, if the kernel uses [`thread_position`], if a name is
    /// already used or is not an identifier, or unless there are between one and three dimensions.
    /// There can only be one dimension if the kernel uses subgroups or
    /// [`group_size`](Self::group_size).
    ///
    /// [`thread_position`]: Self::thread_position
    pub fn local_position<const N: usize>(self, names: [&str; N]) -> [Expr<'k, u32>; N] {
        assert!((1..=3).contains(&N), "groups have one to three dimensions");
        let mut kernel = self.kernel.borrow_mut();
        kernel.set_grid_kind(GridKind::Groups);
        assert!(
            kernel.local_position.is_empty(),
            "local position is already declared"
        );
        let vars = names.map(|name| {
            let name = kernel.declare(name);
            kernel.add_var(name)
        });
        kernel.local_position = vars.to_vec();
        kernel.check_group_dims();
        drop(kernel);
        vars.map(|var| self.expr(ExprKind::Index(var)))
    }

    /// Only allow the kernel to be launched with a given number of threads in each dimension of a
    /// group. Otherwise it can be launched with any number.
    ///
    /// Panics if this was already called, if the kernel uses
    /// [`thread_position`](Self::thread_position), if a dimension is zero, or if
    /// [`local_position`](Self::local_position) has a different number of dimensions.
    pub fn require_group_size<const N: usize>(self, size: [u32; N]) {
        assert!(!size.contains(&0), "group size is zero");
        let mut kernel = self.kernel.borrow_mut();
        kernel.set_grid_kind(GridKind::Groups);
        let previous = kernel.required_group_size.replace(size.to_vec());
        assert!(previous.is_none(), "group size is already declared");
        kernel.check_group_dims();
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
        kernel.check_group_dims();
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
    pub fn shared_array<T: Element>(self, name: &str, len: u32) -> SharedArrayRef<'k, T> {
        let mut kernel = self.kernel.borrow_mut();
        kernel.set_grid_kind(GridKind::Groups);
        kernel.check_not_nested("shared arrays");
        let name = kernel.declare(name);
        kernel.shared_arrays.push(SharedArray {
            name,
            ty: T::TYPE,
            len,
            usage: SharedUsage::default(),
        });
        let id = SharedId(kernel.shared_arrays.len() - 1);
        kernel.body.push(Stmt::Shared(id));
        SharedArrayRef {
            id,
            builder: self,
            ty: PhantomData,
        }
    }

    /// Wait until all threads in the group reach this statement. Values that they stored in shared
    /// arrays can be loaded afterwards.
    ///
    /// Panics if some threads might not reach this, or if the kernel uses
    /// [`thread_position`](Self::thread_position). It can't be used inside loops or conditions which
    /// can be different for threads in the same group.
    pub fn barrier(self) {
        let mut kernel = self.kernel.borrow_mut();
        kernel.set_grid_kind(GridKind::Groups);
        kernel.check_reached_by_group("barriers");
        kernel.clear_shared_usage();
        kernel.body.push(Stmt::Barrier);
    }

    /// Return the sum of a value from each thread in the subgroup. Use [`let_`](Self::let_) to get the result,
    /// which is the same in all of these threads.
    ///
    /// `let_` panics if some threads might not reach it, in the same way as
    /// [`barrier`](Self::barrier). This panics if the kernel uses
    /// [`thread_position`](Self::thread_position).
    pub fn subgroup_sum(self, value: impl Operand<'k, f32>) -> Load<'k> {
        self.subgroup_reduce(ReduceOp::Sum, value)
    }

    /// Return the product of a value from each thread in the subgroup. This has the same
    /// requirements as [`subgroup_sum`](Self::subgroup_sum).
    pub fn subgroup_product(self, value: impl Operand<'k, f32>) -> Load<'k> {
        self.subgroup_reduce(ReduceOp::Product, value)
    }

    /// Return the minimum of a value from each thread in the subgroup. This has the same
    /// requirements as [`subgroup_sum`](Self::subgroup_sum).
    ///
    /// The result is not specified if any of the values are NaN.
    pub fn subgroup_min<T: Element>(self, value: impl Operand<'k, T>) -> Load<'k, T> {
        self.subgroup_reduce(ReduceOp::Min, value)
    }

    /// Return the maximum of a value from each thread in the subgroup. This has the same
    /// requirements as [`subgroup_sum`](Self::subgroup_sum).
    ///
    /// The result is not specified if any of the values are NaN.
    pub fn subgroup_max<T: Element>(self, value: impl Operand<'k, T>) -> Load<'k, T> {
        self.subgroup_reduce(ReduceOp::Max, value)
    }

    pub(crate) fn subgroup_reduce<T>(
        self,
        op: ReduceOp,
        value: impl Operand<'k, T>,
    ) -> Load<'k, T> {
        let value = value.into_expr(self, Private);
        self.kernel.borrow_mut().set_grid_kind(GridKind::Groups);
        Load {
            source: Source::SubgroupReduce(op, value.id),
            brand: PhantomData,
            ty: PhantomData,
        }
    }

    /// Return the number of threads in each group. This is chosen when the kernel is launched.
    ///
    /// Panics if the kernel uses [`thread_position`](Self::thread_position), or if the group has
    /// several dimensions.
    pub fn group_size(self) -> Expr<'k, u32> {
        let mut kernel = self.kernel.borrow_mut();
        kernel.set_grid_kind(GridKind::Groups);
        kernel.uses_group_size = true;
        kernel.check_group_dims();
        drop(kernel);
        self.expr(ExprKind::GroupSize)
    }

    /// Declare a constant variable which contains a loaded value or the result of an expression.
    ///
    /// Use this for expressions which are used several times. Otherwise they are written in each
    /// statement that uses them.
    ///
    /// Panics if `name` is already used or is not an identifier.
    pub fn let_<V: LetValue<'k>>(self, name: &str, value: V) -> Expr<'k, V::Type> {
        value.declare(self, name, Private)
    }

    /// Declare a variable in the same way as [`let_`](Self::let_), but add a number to the name if it
    /// is already used.
    ///
    /// Use this in functions which a kernel can call several times.
    pub fn let_unique<V: LetValue<'k>>(self, name: &str, value: V) -> Expr<'k, V::Type> {
        let name = self.kernel.borrow().unique_name(name);
        self.let_(&name, value)
    }

    /// Declare a variable which can be modified.
    ///
    /// Panics if `name` is already used or is not an identifier.
    pub fn var<T: Element>(self, name: &str, initial: impl Operand<'k, T>) -> Var<'k, T> {
        let initial = initial.into_expr(self, Private);
        let mut kernel = self.kernel.borrow_mut();
        kernel.check_expr_scope(initial.id);
        let var = kernel.declare_local(name);
        kernel.mutable_vars.push(var);
        kernel.body.push(Stmt::Var {
            var,
            ty: T::TYPE,
            initial: initial.id,
        });
        Var {
            id: var,
            builder: self,
            ty: PhantomData,
        }
    }

    /// Declare an array which can be modified. Each thread has its own copy, where all elements are
    /// initially zero.
    ///
    /// Panics if `name` is already used or is not an identifier.
    pub fn array(self, name: &str, len: u32) -> ArrayRef<'k> {
        let mut kernel = self.kernel.borrow_mut();
        let var = kernel.declare_local(name);
        kernel.arrays.push(Array { var, len });
        let id = ArrayId(kernel.arrays.len() - 1);
        kernel.body.push(Stmt::Array(id));
        ArrayRef { id, builder: self }
    }

    /// Run a loop, where the variable `name` has each value from zero to `end - 1`.
    ///
    /// `body` is called once, to record the statements in the loop. Variables that it declares can
    /// only be used inside the loop, and their names can be used again afterwards.
    ///
    /// Panics if `name` is already used or is not an identifier.
    pub fn for_(self, name: &str, end: impl Operand<'k, u32>, body: impl FnOnce(Expr<'k, u32>)) {
        self.add_loop(name, end.into_expr(self, Private), None, body);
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
    /// only constants, parameters and the group size.
    pub fn for_step(
        self,
        name: &str,
        start: impl Operand<'k, u32>,
        end: impl Operand<'k, u32>,
        step: impl Operand<'k, u32>,
        body: impl FnOnce(Expr<'k, u32>),
    ) {
        let start = start.into_expr(self, Private);
        let end = end.into_expr(self, Private);
        let step = step.into_expr(self, Private);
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
        let has_uniform_start = steps.is_none_or(|steps| kernel.is_group_uniform(steps.start));
        if has_uniform_start {
            kernel.group_uniform_vars.push(index);
        }
        // Whether all threads in the group run the same iterations.
        let is_group_uniform = has_uniform_start && kernel.is_group_uniform(end.id);
        let usage = kernel.shared_usage();
        drop(kernel);
        let body = self.record_block(is_group_uniform, || body(self.expr(ExprKind::Index(index))));

        let mut kernel = self.kernel.borrow_mut();
        // Remove the loop's variable.
        kernel.scope.pop();
        kernel.check_next_iteration(&body);
        // The body might not run.
        kernel.add_shared_usage(usage);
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
        let usage = kernel.shared_usage();
        drop(kernel);
        let body = self.record_block(is_group_uniform, body);

        let mut kernel = self.kernel.borrow_mut();
        // If the condition is false, barriers in the body have no effect.
        kernel.add_shared_usage(usage);
        kernel.body.push(Stmt::If {
            condition: condition.id,
            body,
        });
    }

    /// Return the statements that are recorded by a function.
    ///
    /// `is_group_uniform` is true if all threads in a group run the block the same number of times.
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

    fn add_buffer(self, name: &str, ty: ElementType, is_output: bool) -> BufferId {
        let mut kernel = self.kernel.borrow_mut();
        let name = kernel.declare(name);
        kernel.buffers.push(Buffer {
            name,
            ty,
            is_output,
            is_atomic: false,
            is_stored: false,
        });
        BufferId(kernel.buffers.len() - 1)
    }

    pub(crate) fn expr<T>(self, kind: ExprKind) -> Expr<'k, T> {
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

/// Types of values which can be stored in variables, shared arrays and buffers. These are `f32` and
/// `i32`.
///
/// Integers that are used as indices have the type `u32`. They can be converted to an `i32`. The
/// only way to convert an `i32` to an index is [`Expr::clamp_index`], which limits its value. This
/// is necessary to check indices when a kernel is launched, as values in memory are not known.
pub trait Element: Copy + for<'k> Operand<'k, Self> {
    #[doc(hidden)]
    const TYPE: ElementType;

    /// The lowest finite value.
    const MIN: Self;

    /// The highest finite value.
    const MAX: Self;
}

impl Element for f32 {
    const TYPE: ElementType = ElementType::F32;
    const MIN: f32 = f32::MIN;
    const MAX: f32 = f32::MAX;
}

impl Element for i32 {
    const TYPE: ElementType = ElementType::I32;
    const MIN: i32 = i32::MIN;
    const MAX: i32 = i32::MAX;
}

/// A value of type `T` that a statement uses. This can be an expression, a constant or a [`Var`].
///
/// A [`Var`] is read when the statement runs.
pub trait Operand<'k, T> {
    /// Return an expression which is only valid in the next statement.
    #[doc(hidden)]
    fn into_expr(self, k: Builder<'k>, private: Private) -> Expr<'k, T>;
}

impl<'k, T> Operand<'k, T> for Expr<'k, T> {
    fn into_expr(self, _: Builder<'k>, _: Private) -> Expr<'k, T> {
        self
    }
}

impl<'k> Operand<'k, f32> for f32 {
    /// Panics if the value is not finite.
    fn into_expr(self, k: Builder<'k>, _: Private) -> Expr<'k, f32> {
        assert!(self.is_finite(), "constant {self} is not finite");
        k.expr(ExprKind::Constant(self))
    }
}

impl<'k> Operand<'k, u32> for u32 {
    fn into_expr(self, k: Builder<'k>, _: Private) -> Expr<'k, u32> {
        k.expr(ExprKind::Integer(self))
    }
}

impl<'k> Operand<'k, i32> for i32 {
    fn into_expr(self, k: Builder<'k>, _: Private) -> Expr<'k, i32> {
        k.expr(ExprKind::SignedInteger(self))
    }
}

impl<'k, T: Element> Operand<'k, T> for Var<'k, T> {
    fn into_expr(self, k: Builder<'k>, _: Private) -> Expr<'k, T> {
        k.expr(ExprKind::Var(self.id, T::TYPE))
    }
}

/// An operand which always has the same value in a thread. This can be an expression or a constant,
/// but not a [`Var`].
pub trait Value<'k, T>: Operand<'k, T> {}

impl<'k, T> Value<'k, T> for Expr<'k, T> {}
impl<'k> Value<'k, f32> for f32 {}
impl<'k> Value<'k, u32> for u32 {}
impl<'k> Value<'k, i32> for i32 {}

/// A value that [`Builder::let_`] can assign to a variable. This is a [`Load`] or an expression.
pub trait LetValue<'k> {
    /// Type of the variable.
    type Type;

    /// Declare a variable with a given name.
    #[doc(hidden)]
    fn declare(self, k: Builder<'k>, name: &str, private: Private) -> Expr<'k, Self::Type>;
}

impl<'k, T: Element> LetValue<'k> for Load<'k, T> {
    type Type = T;

    fn declare(self, k: Builder<'k>, name: &str, _: Private) -> Expr<'k, T> {
        let mut kernel = k.kernel.borrow_mut();
        match self.source {
            Source::Buffer { index, .. } => kernel.check_expr_scope(index),
            Source::Shared { array, index } => {
                kernel.check_expr_scope(index);
                kernel.load_shared(array, false);
            }
            Source::Array { array, index } => {
                kernel.check_expr_scope(index);
                kernel.check_var_scope(kernel.arrays[array.0].var);
            }
            Source::Var(var) => kernel.check_var_scope(var),
            Source::SubgroupReduce(op, value) => {
                kernel.check_expr_scope(value);
                kernel.check_reached_by_group("subgroup reductions");
                let op = (op, T::TYPE);
                if !kernel.subgroup_ops.contains(&op) {
                    kernel.subgroup_ops.push(op);
                    kernel.check_group_dims();
                }
            }
        }
        let var = kernel.declare_local(name);
        kernel.body.push(Stmt::Let {
            var,
            ty: T::TYPE,
            value: self.source,
        });
        drop(kernel);
        k.expr(ExprKind::Var(var, T::TYPE))
    }
}

impl<'k> LetValue<'k> for Expr<'k, u32> {
    type Type = u32;

    fn declare(self, k: Builder<'k>, name: &str, _: Private) -> Expr<'k, u32> {
        let mut kernel = k.kernel.borrow_mut();
        kernel.check_expr_scope(self.id);
        let var = kernel.declare_local(name);
        kernel.body.push(Stmt::LetInteger {
            var,
            value: self.id,
        });
        drop(kernel);
        k.expr(ExprKind::Named(var, self.id))
    }
}

impl<'k, T: Element> LetValue<'k> for Expr<'k, T> {
    type Type = T;

    fn declare(self, k: Builder<'k>, name: &str, _: Private) -> Expr<'k, T> {
        let mut kernel = k.kernel.borrow_mut();
        kernel.check_expr_scope(self.id);
        let var = kernel.declare_local(name);
        kernel.body.push(Stmt::LetElement {
            var,
            ty: T::TYPE,
            value: self.id,
        });
        drop(kernel);
        k.expr(ExprKind::Var(var, T::TYPE))
    }
}

/// An expression with a value of type `T` in each thread.
#[derive(Copy, Clone)]
pub struct Expr<'k, T> {
    id: ExprId,
    builder: Builder<'k>,
    ty: PhantomData<T>,
}

macro_rules! impl_float_operator {
    ($trait:ident, $method:ident) => {
        impl<'k, Rhs: Value<'k, f32>> $trait<Rhs> for Expr<'k, f32> {
            type Output = Expr<'k, f32>;

            fn $method(self, rhs: Rhs) -> Self {
                let rhs = rhs.into_expr(self.builder, Private);
                self.builder.expr(ExprKind::$trait(self.id, rhs.id))
            }
        }

        impl<'k> $trait<Expr<'k, f32>> for f32 {
            type Output = Expr<'k, f32>;

            fn $method(self, rhs: Expr<'k, f32>) -> Expr<'k, f32> {
                self.into_expr(rhs.builder, Private).$method(rhs)
            }
        }
    };
}

impl_float_operator!(Add, add);
impl_float_operator!(Sub, sub);
impl_float_operator!(Mul, mul);
impl_float_operator!(Div, div);

macro_rules! impl_integer_operator {
    ($trait:ident, $method:ident) => {
        impl<'k, Rhs: Operand<'k, u32>> $trait<Rhs> for Expr<'k, u32> {
            type Output = Expr<'k, u32>;

            fn $method(self, rhs: Rhs) -> Self {
                let rhs = rhs.into_expr(self.builder, Private);
                self.builder.expr(ExprKind::$trait(self.id, rhs.id))
            }
        }
    };
}

impl_integer_operator!(Add, add);
impl_integer_operator!(Mul, mul);

macro_rules! impl_signed_operator {
    ($trait:ident, $method:ident, $kind:ident) => {
        /// The result wraps if it overflows.
        impl<'k, Rhs: Value<'k, i32>> $trait<Rhs> for Expr<'k, i32> {
            type Output = Expr<'k, i32>;

            fn $method(self, rhs: Rhs) -> Self {
                let rhs = rhs.into_expr(self.builder, Private);
                self.builder.expr(ExprKind::$kind(self.id, rhs.id))
            }
        }
    };
}

impl_signed_operator!(Add, add, AddSigned);
impl_signed_operator!(Sub, sub, SubSigned);

macro_rules! impl_integer_division {
    ($trait:ident, $method:ident, $kind:ident) => {
        /// Launches fail if the divisor is zero.
        impl<'k, Rhs: Operand<'k, u32>> $trait<Rhs> for Expr<'k, u32> {
            type Output = Expr<'k, u32>;

            /// Panics if the divisor is not calculated from only constants, parameters and the
            /// group size.
            fn $method(self, rhs: Rhs) -> Self {
                let rhs = rhs.into_expr(self.builder, Private);
                assert!(
                    self.builder.kernel.borrow().is_uniform(rhs.id),
                    "divisor can be different in each thread"
                );
                self.builder.expr(ExprKind::$kind(self.id, rhs.id))
            }
        }
    };
}

impl_integer_division!(Div, div, DivInteger);
impl_integer_division!(Rem, rem, RemInteger);

impl<'k> Expr<'k, u32> {
    /// Convert to the nearest float.
    pub fn to_f32(self) -> Expr<'k, f32> {
        self.builder.expr(ExprKind::ToFloat(self.id))
    }

    /// Convert to an integer that can be stored. Values above [`i32::MAX`] become negative.
    pub fn to_i32(self) -> Expr<'k, i32> {
        self.builder.expr(ExprKind::ToSigned(self.id))
    }
}

impl<'k> Expr<'k, i32> {
    /// Convert to the nearest float.
    pub fn to_f32(self) -> Expr<'k, f32> {
        self.builder.expr(ExprKind::ToFloat(self.id))
    }

    /// Return true if this is equal to another integer.
    pub fn equals(self, other: impl Value<'k, i32>) -> Expr<'k, bool> {
        self.compare(CompareOp::Equal, other)
    }

    /// Return true if this is greater than another integer.
    pub fn greater_than(self, other: impl Value<'k, i32>) -> Expr<'k, bool> {
        self.compare(CompareOp::Greater, other)
    }

    /// Return true if this is less than another integer.
    pub fn less_than(self, other: impl Value<'k, i32>) -> Expr<'k, bool> {
        self.compare(CompareOp::Less, other)
    }

    fn compare(self, op: CompareOp, other: impl Value<'k, i32>) -> Expr<'k, bool> {
        let other = other.into_expr(self.builder, Private);
        (self.builder).expr(ExprKind::CompareValues(op, self.id, other.id))
    }

    /// Convert a value to an index which is less than `size`.
    ///
    /// Values which are negative or too large are replaced by `size - 1`. The result can't be used
    /// to store to an [`Output`] or shared array, because it might be the same in several threads.
    ///
    /// Launches fail if the size is zero. Panics if the size is not calculated from only constants,
    /// parameters and the group size.
    pub fn clamp_index(self, size: impl Operand<'k, u32>) -> Expr<'k, u32> {
        let size = size.into_expr(self.builder, Private);
        assert!(
            self.builder.kernel.borrow().is_uniform(size.id),
            "size for clamped index can be different in each thread"
        );
        self.builder.expr(ExprKind::ClampIndex {
            value: self.id,
            size: size.id,
        })
    }
}

impl<'k> Expr<'k, f32> {
    /// Compute the absolute value.
    pub fn abs(self) -> Expr<'k, f32> {
        self.function(Function::Abs)
    }

    /// Compute the exponential function.
    pub fn exp(self) -> Expr<'k, f32> {
        self.function(Function::Exp)
    }

    /// Compute the natural logarithm.
    pub fn ln(self) -> Expr<'k, f32> {
        self.function(Function::Ln)
    }

    /// Compute the square root.
    pub fn sqrt(self) -> Expr<'k, f32> {
        self.function(Function::Sqrt)
    }

    /// Round towards zero and convert to an integer.
    ///
    /// The result is not specified if this is NaN or doesn't fit in an `i32`.
    pub fn to_i32(self) -> Expr<'k, i32> {
        self.builder.expr(ExprKind::RoundToSigned(self.id))
    }

    /// Round up to an integer.
    pub fn ceil(self) -> Expr<'k, f32> {
        self.function(Function::Ceil)
    }

    /// Round down to an integer.
    pub fn floor(self) -> Expr<'k, f32> {
        self.function(Function::Floor)
    }

    /// Round to the nearest integer. Ties are rounded to an even one.
    pub fn round(self) -> Expr<'k, f32> {
        self.function(Function::Round)
    }

    /// Compute the hyperbolic tangent.
    pub fn tanh(self) -> Expr<'k, f32> {
        // Some GPUs return NaN for large inputs to the built-in function. The result is one long
        // before this limit.
        self.max(-20.0).min(20.0).function(Function::Tanh)
    }

    /// Return the smaller of two values. The result is not specified if either is NaN.
    pub fn min(self, other: impl Value<'k, f32>) -> Expr<'k, f32> {
        self.binary_function(BinaryFunction::Min, other)
    }

    /// Return the larger of two values. The result is not specified if either is NaN.
    pub fn max(self, other: impl Value<'k, f32>) -> Expr<'k, f32> {
        self.binary_function(BinaryFunction::Max, other)
    }

    /// Compute this to the power `exponent`. The result is not specified if this is negative.
    pub fn pow(self, exponent: impl Value<'k, f32>) -> Expr<'k, f32> {
        self.binary_function(BinaryFunction::Pow, exponent)
    }

    fn binary_function(
        self,
        function: BinaryFunction,
        other: impl Value<'k, f32>,
    ) -> Expr<'k, f32> {
        let other = other.into_expr(self.builder, Private);
        (self.builder).expr(ExprKind::BinaryFunction(function, self.id, other.id))
    }

    /// Compute `self * y + z`, which is only rounded once.
    pub fn mul_add(self, y: impl Value<'k, f32>, z: impl Value<'k, f32>) -> Expr<'k, f32> {
        let y = y.into_expr(self.builder, Private);
        let z = z.into_expr(self.builder, Private);
        (self.builder).expr(ExprKind::MulAdd(self.id, y.id, z.id))
    }

    fn function(self, function: Function) -> Expr<'k, f32> {
        self.builder.expr(ExprKind::Function(function, self.id))
    }

    /// Return true if this is equal to another float. This is false if either one is NaN.
    pub fn equals(self, other: impl Value<'k, f32>) -> Expr<'k, bool> {
        self.compare(CompareOp::Equal, other)
    }

    /// Return true if this is greater than another float. This is false if either one is NaN.
    pub fn greater_than(self, other: impl Value<'k, f32>) -> Expr<'k, bool> {
        self.compare(CompareOp::Greater, other)
    }

    /// Return true if this is less than another float. This is false if either one is NaN.
    pub fn less_than(self, other: impl Value<'k, f32>) -> Expr<'k, bool> {
        self.compare(CompareOp::Less, other)
    }

    fn compare(self, op: CompareOp, other: impl Value<'k, f32>) -> Expr<'k, bool> {
        let other = other.into_expr(self.builder, Private);
        (self.builder).expr(ExprKind::CompareValues(op, self.id, other.id))
    }
}

impl<'k> Neg for Expr<'k, f32> {
    type Output = Expr<'k, f32>;

    fn neg(self) -> Expr<'k, f32> {
        self.function(Function::Neg)
    }
}

impl<'k> Not for Expr<'k, bool> {
    type Output = Expr<'k, bool>;

    fn not(self) -> Expr<'k, bool> {
        self.builder.expr(ExprKind::Not(self.id))
    }
}

impl<'k> Expr<'k, bool> {
    /// Return true if this and another condition are both true.
    pub fn and(self, other: Expr<'k, bool>) -> Expr<'k, bool> {
        (self.builder).expr(ExprKind::And(self.id, other.id))
    }

    /// Return true if this or another condition is true, or both are.
    pub fn or(self, other: Expr<'k, bool>) -> Expr<'k, bool> {
        (self.builder).expr(ExprKind::Or(self.id, other.id))
    }

    /// Convert to an integer, which is one if this is true and zero otherwise.
    pub fn to_i32(self) -> Expr<'k, i32> {
        self.builder.expr(ExprKind::ToSigned(self.id))
    }

    /// Return `if_true` if this is true, or `if_false` otherwise.
    pub fn select<T: Element>(
        self,
        if_true: impl Value<'k, T>,
        if_false: impl Value<'k, T>,
    ) -> Expr<'k, T> {
        self.builder.expr(ExprKind::Select {
            condition: self.id,
            if_true: if_true.into_expr(self.builder, Private).id,
            if_false: if_false.into_expr(self.builder, Private).id,
        })
    }
}

impl<'k> Expr<'k, u32> {
    /// Return true if this is equal to another integer.
    pub fn equals(self, other: impl Operand<'k, u32>) -> Expr<'k, bool> {
        self.compare(CompareOp::Equal, other)
    }

    /// Return true if this is greater than another integer.
    pub fn greater_than(self, other: impl Operand<'k, u32>) -> Expr<'k, bool> {
        self.compare(CompareOp::Greater, other)
    }

    /// Return true if this is less than another integer.
    ///
    /// [`Kernel::check_launch`] uses this to check statements inside [`Builder::if_`]. If they
    /// calculate indices from this expression, its value is known to be less than `other`. They must
    /// use the same [`Expr`], instead of one which is calculated in the same way.
    pub fn less_than(self, other: impl Operand<'k, u32>) -> Expr<'k, bool> {
        self.compare(CompareOp::Less, other)
    }

    fn compare(self, op: CompareOp, other: impl Operand<'k, u32>) -> Expr<'k, bool> {
        let other = other.into_expr(self.builder, Private);
        self.builder.expr(ExprKind::Compare(op, self.id, other.id))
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
/// Between barriers, an array can either be loaded, or be stored by one statement. This includes
/// uses in different iterations of a loop. Each thread must store to different elements, and the index has the same restrictions as for [`Output::store`].
#[derive(Copy, Clone)]
pub struct SharedArrayRef<'k, T = f32> {
    id: SharedId,
    builder: Builder<'k>,
    ty: PhantomData<T>,
}

impl<'k, T: Element> SharedArrayRef<'k, T> {
    /// Load an element. Use [`Builder::let_`] to get its value, which panics if the array was stored
    /// since the last barrier.
    pub fn load(self, index: impl Value<'k, u32>) -> Load<'k, T> {
        let index = index.into_expr(self.builder, Private);
        Load {
            source: Source::Shared {
                array: self.id,
                index: index.id,
            },
            brand: PhantomData,
            ty: PhantomData,
        }
    }

    /// Store an element.
    ///
    /// Panics if the array was already used since the last barrier, or if `index` doesn't have the
    /// form described by [`Output::store`].
    pub fn store(self, index: impl Value<'k, u32>, value: impl Operand<'k, T>) {
        let index = index.into_expr(self.builder, Private);
        let value = value.into_expr(self.builder, Private);
        let mut kernel = self.builder.kernel.borrow_mut();
        kernel.check_expr_scope(index.id);
        kernel.check_expr_scope(value.id);
        assert!(
            kernel.is_linear(index.id),
            "index for storing to \"{}\" is not linear",
            kernel.shared_arrays[self.id.0].name
        );
        let id = kernel.n_shared_stores;
        kernel.n_shared_stores += 1;
        kernel.store_shared(self.id, id, false);
        kernel.body.push(Stmt::StoreShared {
            id,
            array: self.id,
            index: index.id,
            value: value.id,
        });
    }
}

/// An array where each thread has its own copy.
#[derive(Copy, Clone)]
pub struct ArrayRef<'k> {
    id: ArrayId,
    builder: Builder<'k>,
}

impl<'k> ArrayRef<'k> {
    /// Load the current value of an element. Use [`Builder::let_`] to get the result.
    pub fn load(self, index: impl Value<'k, u32>) -> Load<'k> {
        let index = index.into_expr(self.builder, Private);
        Load {
            source: Source::Array {
                array: self.id,
                index: index.id,
            },
            brand: PhantomData,
            ty: PhantomData,
        }
    }

    /// Replace an element.
    pub fn store(self, index: impl Value<'k, u32>, value: impl Operand<'k, f32>) {
        let (index, value) = self.operands(index, value);
        (self.builder.kernel.borrow_mut().body).push(Stmt::StoreArray {
            array: self.id,
            index,
            value,
        });
    }

    /// Add to an element.
    pub fn add_assign(self, index: impl Value<'k, u32>, value: impl Operand<'k, f32>) {
        let (index, value) = self.operands(index, value);
        (self.builder.kernel.borrow_mut().body).push(Stmt::AddAssignArray {
            array: self.id,
            index,
            value,
        });
    }

    /// Return the index and value for a statement which modifies an element.
    ///
    /// Panics if the array or the operands were declared in a block which has ended.
    fn operands(
        self,
        index: impl Value<'k, u32>,
        value: impl Operand<'k, f32>,
    ) -> (ExprId, ExprId) {
        let index = index.into_expr(self.builder, Private).id;
        let value = value.into_expr(self.builder, Private).id;
        let kernel = self.builder.kernel.borrow();
        kernel.check_var_scope(kernel.arrays[self.id.0].var);
        kernel.check_expr_scope(index);
        kernel.check_expr_scope(value);
        (index, value)
    }
}

/// A buffer that the kernel reads.
#[derive(Copy, Clone)]
pub struct Input<'k, T = f32> {
    id: BufferId,
    builder: Builder<'k>,
    ty: PhantomData<T>,
}

impl<'k, T: Element> Input<'k, T> {
    /// Load an element. Use [`Builder::let_`] to get its value.
    pub fn load(self, index: impl Value<'k, u32>) -> Load<'k, T> {
        let index = index.into_expr(self.builder, Private);
        Load {
            source: Source::Buffer {
                buffer: self.id,
                index: index.id,
            },
            brand: PhantomData,
            ty: PhantomData,
        }
    }
}

/// A value to load from a buffer, an array or a [`Var`], or the result of a subgroup reduction.
///
/// This is not an [`Expr`], because the result can depend on when the load happens. Assigning it to
/// a variable using [`Builder::let_`] makes this explicit.
#[must_use = "values are only loaded if they are passed to `let_`"]
pub struct Load<'k, T = f32> {
    source: Source,
    brand: Brand<'k>,
    ty: PhantomData<T>,
}

/// A variable which can be modified. Each thread has its own value.
#[derive(Copy, Clone)]
pub struct Var<'k, T = f32> {
    id: VarId,
    builder: Builder<'k>,
    ty: PhantomData<T>,
}

impl<'k, T: Element> Var<'k, T> {
    /// Load the current value. Use [`Builder::let_`] to get the result.
    pub fn get(self) -> Load<'k, T> {
        Load {
            source: Source::Var(self.id),
            brand: PhantomData,
            ty: PhantomData,
        }
    }

    /// Replace the value.
    pub fn set(self, value: impl Operand<'k, T>) {
        let value = value.into_expr(self.builder, Private);
        let mut kernel = self.builder.kernel.borrow_mut();
        kernel.check_var_scope(self.id);
        kernel.check_expr_scope(value.id);
        kernel.body.push(Stmt::Assign {
            var: self.id,
            value: value.id,
        });
    }

    /// Replace the value with the minimum of itself and another value.
    ///
    /// The result is not specified if either is NaN.
    pub fn min_assign(self, value: impl Operand<'k, T>) {
        self.update(ReduceOp::Min, value);
    }

    /// Replace the value with the maximum of itself and another value.
    ///
    /// The result is not specified if either is NaN.
    pub fn max_assign(self, value: impl Operand<'k, T>) {
        self.update(ReduceOp::Max, value);
    }

    pub(crate) fn update(self, op: ReduceOp, value: impl Operand<'k, T>) {
        let value = value.into_expr(self.builder, Private);
        let mut kernel = self.builder.kernel.borrow_mut();
        kernel.check_var_scope(self.id);
        kernel.check_expr_scope(value.id);
        kernel.body.push(Stmt::Update {
            var: self.id,
            ty: T::TYPE,
            op,
            value: value.id,
        });
    }
}

impl<'k> Var<'k, f32> {
    /// Add to the value.
    pub fn add_assign(self, value: impl Operand<'k, f32>) {
        self.update(ReduceOp::Sum, value);
    }

    /// Multiply the value.
    pub fn mul_assign(self, value: impl Operand<'k, f32>) {
        self.update(ReduceOp::Product, value);
    }
}

/// A buffer that the kernel writes.
#[derive(Copy, Clone)]
pub struct Output<'k, T = f32> {
    id: BufferId,
    builder: Builder<'k>,
    ty: PhantomData<T>,
}

impl<'k, T: Element> Output<'k, T> {
    /// Store an element.
    ///
    /// Each thread must store to a different element. To make it possible to check this, `index`
    /// must be a sum of positions and loop variables multiplied by strides, and an optional
    /// offset. Strides and offsets are calculated from constants, parameters and the group size.
    /// [`Kernel::check_launch`] checks their values.
    ///
    /// The sum can also use parts of a position or loop variable, which are calculated by dividing it
    /// and then optionally taking a remainder. These must determine the variable. For example `x % 4`,
    /// `x / 4 % 3` and `x / 12` do. An offset can be added to the variable first.
    ///
    /// Panics if `index` doesn't have this form, or if the kernel already stores to this output.
    pub fn store(self, index: impl Value<'k, u32>, value: impl Operand<'k, T>) {
        let index = index.into_expr(self.builder, Private);
        {
            let kernel = self.builder.kernel.borrow();
            assert!(
                kernel.is_linear(index.id),
                "index for storing to \"{}\" is not linear",
                kernel.buffers[self.id.0].name
            );
        }
        self.add_store(index, value);
    }

    fn add_store(self, index: Expr<'k, u32>, value: impl Operand<'k, T>) {
        let value = value.into_expr(self.builder, Private);
        let mut kernel = self.builder.kernel.borrow_mut();
        kernel.check_expr_scope(index.id);
        kernel.check_expr_scope(value.id);
        let Buffer {
            name, is_stored, ..
        } = &kernel.buffers[self.id.0];
        assert!(!is_stored, "output \"{name}\" is already stored");
        kernel.buffers[self.id.0].is_stored = true;
        kernel.body.push(Stmt::Store {
            buffer: self.id,
            index: index.id,
            value: value.id,
        });
    }
}

/// A buffer that the kernel writes using atomic stores.
#[derive(Copy, Clone)]
pub struct AtomicOutput<'k, T = f32> {
    output: Output<'k, T>,
}

impl<'k, T: Element> AtomicOutput<'k, T> {
    /// Store an element.
    ///
    /// Several threads can store to the same element, in which case the result is an unspecified one
    /// of their values. Unlike [`Output::store`], the index can have any form.
    ///
    /// Panics if the kernel already stores to this output.
    pub fn store(self, index: impl Value<'k, u32>, value: impl Operand<'k, T>) {
        let index = index.into_expr(self.output.builder, Private);
        self.output.add_store(index, value);
    }
}
