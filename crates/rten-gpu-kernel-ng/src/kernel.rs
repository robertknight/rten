//! Recorded kernels.

use std::cell::RefCell;

use crate::builder::Builder;
use crate::codegen::{self, cuda, metal};
use crate::ir::{
    Buffer, BufferId, CompareOp, ExprId, ExprKind, GridKind, ReduceOp, SharedArray, SharedId,
    SharedUsage, Source, Steps, Stmt, SubgroupVars, VarId,
};

/// The threads that a kernel is launched with.
#[derive(Copy, Clone, Debug)]
pub enum Grid<'a> {
    /// Number of threads in each dimension of [`Builder::thread_position`].
    ///
    /// This is empty for kernels which don't use thread positions or groups. They are launched with
    /// one thread.
    Threads(&'a [u32]),

    /// Groups of threads.
    Groups {
        /// Number of groups in each dimension of [`Builder::group_position`]. This is empty if the
        /// kernel doesn't use it, in which case there is one group.
        count: &'a [u32],

        /// Number of threads in each group.
        size: u32,

        /// The smallest size that subgroups can have on the GPU. This is the warp size for CUDA.
        ///
        /// If the kernel uses subgroups, `size` must be a multiple of this.
        min_subgroup_size: u32,
    },
}

/// A recorded kernel.
#[derive(Debug)]
pub struct Kernel {
    pub(crate) name: String,

    /// Buffers in the order they were declared, which is also the order they are bound in.
    pub(crate) buffers: Vec<Buffer>,

    /// Names of parameters in the order they were declared.
    pub(crate) params: Vec<String>,

    /// Names of all local variables. Several variables can have the same name if they are in
    /// different blocks.
    pub(crate) vars: Vec<String>,

    /// What the grid contains, or `None` if the kernel doesn't use positions or the group size.
    pub(crate) grid_kind: Option<GridKind>,

    /// Variables containing the position of the thread or its group in each dimension of the grid.
    pub(crate) grid_position: Vec<VarId>,

    /// Variable containing the thread's position in its group.
    pub(crate) local_position: Option<VarId>,
    pub(crate) subgroup: Option<SubgroupVars>,
    pub(crate) uses_group_size: bool,

    /// The subgroup reductions that the kernel uses.
    pub(crate) subgroup_ops: Vec<ReduceOp>,
    pub(crate) shared_arrays: Vec<SharedArray>,
    pub(crate) exprs: Vec<ExprKind>,
    pub(crate) body: Vec<Stmt>,

    /// Names which can't be used for anything else in the kernel.
    names: Vec<String>,

    /// Variables declared by statements, which can be used by the code that is being recorded.
    pub(crate) scope: Vec<VarId>,

    /// Number of loops and conditions that contain the code which is being recorded.
    pub(crate) depth: usize,

    /// Number of these where threads in the same group can behave differently, or which can run
    /// several times.
    pub(crate) varying_depth: usize,

    /// Loop variables which have the same value in all threads of a group that run an iteration.
    pub(crate) group_uniform_vars: Vec<VarId>,
}

impl Kernel {
    /// Record a kernel, by calling `f` once.
    ///
    /// Values can't be used in a different kernel than the one which created them:
    ///
    /// ```compile_fail,E0521
    /// use rten_gpu_kernel_ng::Kernel;
    ///
    /// Kernel::record("outer", |outer| {
    ///     let i = outer.param("i");
    ///     Kernel::record("inner", |inner| {
    ///         let _ = inner.input("input").load(i);
    ///     });
    /// });
    /// ```
    ///
    /// Panics if `name` is not an identifier, or is used by the generated code.
    pub fn record(name: &str, f: impl for<'k> FnOnce(Builder<'k>)) -> Kernel {
        let mut kernel = Kernel {
            name: String::new(),
            buffers: Vec::new(),
            params: Vec::new(),
            vars: Vec::new(),
            grid_kind: None,
            grid_position: Vec::new(),
            local_position: None,
            subgroup: None,
            uses_group_size: false,
            subgroup_ops: Vec::new(),
            shared_arrays: Vec::new(),
            exprs: Vec::new(),
            body: Vec::new(),
            names: codegen::RESERVED_NAMES.map(str::to_string).to_vec(),
            scope: Vec::new(),
            depth: 0,
            varying_depth: 0,
            group_uniform_vars: Vec::new(),
        };
        kernel.name = kernel.declare(name);
        let kernel = RefCell::new(kernel);
        f(Builder::new(&kernel));
        kernel.into_inner()
    }

    /// Return the source of a Metal library which contains this kernel.
    ///
    /// If the kernel uses [`Builder::group_size`], the function constant with index zero must be set
    /// to the number of threads in each group.
    pub fn to_metal(&self) -> String {
        metal::write_kernel(self)
    }

    /// Return CUDA source which contains this kernel.
    ///
    /// The arguments are the buffers, parameters if there are any, and the number of threads or
    /// groups in each dimension of the grid as a `uint3`. The last one is not used by kernels whose
    /// grid contains groups and has one dimension, or which don't use their position in the grid.
    ///
    /// Blocks must be launched with one dimension:
    ///
    /// - If the grid contains threads, there must be enough blocks to contain all of them. The total
    ///   number of threads, including the unused ones in the last block, must fit in a `u32`.
    /// - If the grid contains groups, each one is a block.
    pub fn to_cuda(&self) -> String {
        cuda::write_kernel(self)
    }

    /// Check that a launch doesn't access elements outside of its buffers and shared arrays, and
    /// that threads don't store to the same element.
    ///
    /// `params` and `buffer_lens` contain the value of each parameter and the number of elements in
    /// each buffer, in the order that the kernel declares them.
    ///
    /// Some valid launches are rejected:
    ///
    /// - Strides in the index of a store are only supported if each one skips all the elements that
    ///   smaller strides can reach.
    /// - Loops are assumed to use all values which are less than the end, even if the start or step
    ///   skips some of them.
    ///
    /// The caller must check that outputs don't overlap other buffers. An output can be the same
    /// buffer as an input if all loads from the input use the same index as the store.
    pub fn check_launch(
        &self,
        grid: Grid,
        params: &[u32],
        buffer_lens: &[usize],
    ) -> Result<(), String> {
        let (kind, grid, group_size, min_subgroup_size) = match grid {
            Grid::Threads(count) => (GridKind::Threads, count, 1, 1),
            Grid::Groups {
                count,
                size,
                min_subgroup_size,
            } => (GridKind::Groups, count, size, min_subgroup_size),
        };
        match (self.grid_kind.unwrap_or(GridKind::Threads), kind) {
            (GridKind::Threads, GridKind::Groups) => {
                return Err("kernel doesn't use groups".to_string());
            }
            (GridKind::Groups, GridKind::Threads) => {
                return Err("kernel uses groups".to_string());
            }
            _ => {}
        }
        if group_size == 0 {
            return Err("group size is zero".to_string());
        }
        if min_subgroup_size == 0 {
            return Err("subgroup size is zero".to_string());
        }
        // Subgroup operations are undefined in CUDA if some threads in a warp don't exist.
        let uses_subgroups = self.subgroup.is_some() || !self.subgroup_ops.is_empty();
        if uses_subgroups && !group_size.is_multiple_of(min_subgroup_size) {
            return Err(format!(
                "group size {group_size} is not a multiple of subgroup size {min_subgroup_size}"
            ));
        }
        for (name, expected, actual) in [
            ("grid dimensions", self.grid_position.len(), grid.len()),
            ("parameters", self.params.len(), params.len()),
            ("buffers", self.buffers.len(), buffer_lens.len()),
        ] {
            if expected != actual {
                return Err(format!("expected {expected} {name} but got {actual}"));
            }
        }
        if grid.contains(&0) {
            return Ok(());
        }
        let mut launch = Launch {
            params,
            buffer_lens,
            group_size,
            index_counts: vec![1; self.vars.len()],
            divided_loops: Vec::new(),
        };
        for (var, size) in self.grid_position.iter().zip(grid) {
            launch.index_counts[var.0] = *size;
        }
        if let Some(var) = self.local_position {
            launch.index_counts[var.0] = group_size;
        }
        if let Some(vars) = self.subgroup {
            let max_subgroups = group_size / min_subgroup_size;
            launch.index_counts[vars.index.0] = max_subgroups;
            // The size of subgroups isn't known, but they can't be larger than the group.
            launch.index_counts[vars.lane.0] = group_size;
            // The number of subgroups can have any value up to the largest one.
            launch.index_counts[vars.count.0] =
                max_subgroups.checked_add(1).ok_or("too many subgroups")?;
        }
        self.check_block(&self.body, &mut launch)
    }

    /// Implements [`check_launch`](Self::check_launch) for a list of statements.
    fn check_block(&self, block: &[Stmt], launch: &mut Launch) -> Result<(), String> {
        for stmt in block {
            match stmt {
                Stmt::Let {
                    value: Source::Buffer { buffer, index },
                    ..
                } => self.check_index(self.buffer_info(*buffer, launch), *index, launch)?,
                Stmt::Let {
                    value: Source::Shared { array, index },
                    ..
                } => self.check_index(self.shared_info(*array), *index, launch)?,
                Stmt::Store { buffer, index, .. } => {
                    let buffer = self.buffer_info(*buffer, launch);
                    self.check_store(buffer, *index, Scope::Launch, launch)?;
                }
                Stmt::StoreShared { array, index, .. } => {
                    self.check_store(self.shared_info(*array), *index, Scope::Group, launch)?;
                }
                Stmt::If { condition, body } => {
                    // Use conditions like `lane == 0` to find which threads run the body.
                    let zero_var = match self.exprs[condition.0] {
                        ExprKind::Compare(CompareOp::Equal, x, 0) => match self.exprs[x.0] {
                            ExprKind::Index(var) => Some(var),
                            _ => None,
                        },
                        _ => None,
                    };
                    let count =
                        zero_var.map(|var| std::mem::replace(&mut launch.index_counts[var.0], 1));
                    self.check_block(body, launch)?;
                    if let (Some(var), Some(count)) = (zero_var, count) {
                        launch.index_counts[var.0] = count;
                    }
                }
                Stmt::For {
                    index,
                    end,
                    steps,
                    body,
                } => {
                    let name = &self.vars[index.0];
                    let max_end = (self.max_value(*end, launch))
                        .ok_or_else(|| format!("end of loop \"{name}\" overflows"))?;
                    if max_end == 0 {
                        // No thread runs the body.
                        continue;
                    }
                    if let Some(steps) = steps {
                        self.check_steps(steps, max_end, launch)
                            .map_err(|err| format!("{err} for loop \"{name}\""))?;
                    }
                    let is_divided = steps.is_some_and(|steps| self.divides_group(&steps));
                    if is_divided {
                        launch.divided_loops.push(*index);
                    }
                    launch.index_counts[index.0] = max_end;
                    self.check_block(body, launch)?;
                    launch.index_counts[index.0] = 1;
                    if is_divided {
                        launch.divided_loops.pop();
                    }
                }
                Stmt::Let {
                    value: Source::Var(_) | Source::SubgroupReduce(..),
                    ..
                }
                | Stmt::Shared(_)
                | Stmt::Barrier
                | Stmt::Var { .. }
                | Stmt::Assign { .. }
                | Stmt::Update { .. } => {}
            }
        }
        Ok(())
    }

    /// Check that a loop terminates and that its variable doesn't overflow.
    fn check_steps(&self, steps: &Steps, max_end: u32, launch: &Launch) -> Result<(), String> {
        (self.max_value(steps.start, launch)).ok_or("start overflows")?;
        // This is the same in all threads.
        let step = (self.max_value(steps.step, launch)).ok_or("step overflows")?;
        if step == 0 {
            return Err("step is zero".to_string());
        }
        // The last iteration adds the step to a value which is less than the end.
        (max_end - 1).checked_add(step).ok_or("end is too large")?;
        Ok(())
    }

    /// Return true if each value of a loop's variable is used by only one thread in a group.
    fn divides_group(&self, steps: &Steps) -> bool {
        let starts_from_local = match self.exprs[steps.start.0] {
            ExprKind::Index(var) => self.local_position == Some(var),
            _ => false,
        };
        starts_from_local && matches!(self.exprs[steps.step.0], ExprKind::GroupSize)
    }

    /// Return the name and length of a buffer.
    fn buffer_info(&self, id: BufferId, launch: &Launch) -> (&str, usize) {
        (&self.buffers[id.0].name, launch.buffer_lens[id.0])
    }

    /// Return the name and length of a shared array.
    fn shared_info(&self, id: SharedId) -> (&str, usize) {
        let array = &self.shared_arrays[id.0];
        (&array.name, array.len as usize)
    }

    /// Check that the index for a store is inside a buffer with a given name and length, and is
    /// different in each thread.
    fn check_store(
        &self,
        buffer: (&str, usize),
        index: ExprId,
        scope: Scope,
        launch: &Launch,
    ) -> Result<(), String> {
        self.check_index(buffer, index, launch)?;
        if !self.has_distinct_indices(index, scope, launch) {
            let (name, _) = buffer;
            return Err(format!(
                "threads may store to the same element of buffer \"{name}\""
            ));
        }
        Ok(())
    }

    /// Check that an index is inside a buffer with a given name and length, in all threads and
    /// iterations of loops.
    fn check_index(
        &self,
        (name, len): (&str, usize),
        index: ExprId,
        launch: &Launch,
    ) -> Result<(), String> {
        let max_index = (self.max_value(index, launch))
            .ok_or_else(|| format!("index for buffer \"{name}\" overflows"))?;
        if max_index as usize >= len {
            return Err(format!(
                "index {max_index} is out of bounds for buffer \"{name}\" with length {len}"
            ));
        }
        Ok(())
    }

    /// Return the largest value of an integer expression in any thread or iteration of a loop, or
    /// `None` if it can overflow.
    fn max_value(&self, id: ExprId, launch: &Launch) -> Option<u32> {
        // Operators on integers never decrease if an operand increases, so the result is largest
        // when positions and loop variables are. If calculating this doesn't overflow, other values
        // don't either.
        self.eval(id, launch, &|var| launch.index_counts[var.0] - 1)
    }

    /// Return the value of an integer expression, or `None` if it overflows.
    ///
    /// `index` returns the values of positions and loop variables.
    fn eval(&self, id: ExprId, launch: &Launch, index: &dyn Fn(VarId) -> u32) -> Option<u32> {
        let eval = |id| self.eval(id, launch, index);
        match self.exprs[id.0] {
            ExprKind::Index(var) => Some(index(var)),
            ExprKind::GroupSize => Some(launch.group_size),
            ExprKind::Param(param) => Some(launch.params[param]),
            ExprKind::Add(x, y) => eval(x)?.checked_add(eval(y)?),
            ExprKind::Mul(x, y) => eval(x)?.checked_mul(eval(y)?),
            ExprKind::Constant(_)
            | ExprKind::Var(_)
            | ExprKind::Sub(..)
            | ExprKind::Div(..)
            | ExprKind::Exp(_)
            | ExprKind::Compare(..) => {
                unreachable!("expression is not an integer")
            }
        }
    }

    /// Return true if a linear index is known to be different in each thread.
    ///
    /// The index must not overflow in any thread.
    fn has_distinct_indices(&self, index: ExprId, scope: Scope, launch: &Launch) -> bool {
        let eval = |values: &dyn Fn(VarId) -> u32| {
            let value = self.eval(index, launch, values);
            value.expect("index overflows")
        };
        let offset = eval(&|_| 0);
        let stride = |var| eval(&|other| u32::from(other == var)) - offset;

        // The index must distinguish the threads in a group, even if the kernel doesn't declare
        // their positions. It can use the local position, both the subgroup and lane, or the
        // variable of a loop that the threads divide between them. If a variable has only one
        // value, threads with other values don't store.
        let is_distinguished = |var: VarId| launch.index_counts[var.0] == 1 || stride(var) > 0;
        let is_group_distinguished = launch.group_size == 1
            || self.local_position.is_some_and(is_distinguished)
            || (self.subgroup)
                .is_some_and(|vars| is_distinguished(vars.index) && is_distinguished(vars.lane))
            || launch.divided_loops.iter().copied().any(is_distinguished);
        if !is_group_distinguished {
            return false;
        }

        // Stride and largest value of each position and loop variable.
        let mut dims = Vec::new();
        for (i, count) in launch.index_counts.iter().enumerate() {
            let var = VarId(i);
            let is_grid_position = self.grid_position.contains(&var);
            if *count == 1 || (is_grid_position && scope == Scope::Group) {
                continue;
            }
            let stride = stride(var);
            // Different values of other variables can have the same index, as a thread can store to
            // an element repeatedly.
            if stride > 0 || is_grid_position {
                dims.push((stride, count - 1));
            }
        }
        dims.sort();

        // Largest distance from the offset using the dimensions visited so far. This is part of the
        // largest index, so it can't overflow.
        let mut max_distance = 0;
        dims.into_iter().all(|(stride, last)| {
            let is_distinct = stride > max_distance;
            max_distance += stride * last;
            is_distinct
        })
    }

    /// Return true if an integer expression is a sum of positions and loop variables multiplied by
    /// strides, and an offset.
    pub(crate) fn is_linear(&self, id: ExprId) -> bool {
        match self.exprs[id.0] {
            ExprKind::Index(_) | ExprKind::GroupSize | ExprKind::Param(_) => true,
            ExprKind::Add(x, y) => self.is_linear(x) && self.is_linear(y),
            ExprKind::Mul(x, y) => {
                (self.is_uniform(x) && self.is_linear(y))
                    || (self.is_linear(x) && self.is_uniform(y))
            }
            ExprKind::Constant(_)
            | ExprKind::Var(_)
            | ExprKind::Sub(..)
            | ExprKind::Div(..)
            | ExprKind::Exp(_)
            | ExprKind::Compare(..) => false,
        }
    }

    /// Return true if an integer expression has the same value in all threads and iterations of
    /// loops.
    pub(crate) fn is_uniform(&self, id: ExprId) -> bool {
        match self.exprs[id.0] {
            ExprKind::GroupSize | ExprKind::Param(_) => true,
            ExprKind::Index(_)
            | ExprKind::Constant(_)
            | ExprKind::Var(_)
            | ExprKind::Sub(..)
            | ExprKind::Div(..)
            | ExprKind::Exp(_)
            | ExprKind::Compare(..) => false,
            ExprKind::Add(x, y) | ExprKind::Mul(x, y) => self.is_uniform(x) && self.is_uniform(y),
        }
    }

    /// Return true if an integer or condition is known to have the same value in all threads of a
    /// group.
    pub(crate) fn is_group_uniform(&self, id: ExprId) -> bool {
        match self.exprs[id.0] {
            ExprKind::GroupSize | ExprKind::Param(_) => true,
            ExprKind::Index(var) => {
                let is_group_position =
                    self.grid_kind == Some(GridKind::Groups) && self.grid_position.contains(&var);
                is_group_position
                    || self.subgroup.is_some_and(|vars| vars.count == var)
                    || self.group_uniform_vars.contains(&var)
            }
            ExprKind::Add(x, y) | ExprKind::Mul(x, y) => {
                self.is_group_uniform(x) && self.is_group_uniform(y)
            }
            ExprKind::Compare(_, x, _) => self.is_group_uniform(x),
            // Conditions don't depend on floats.
            ExprKind::Constant(_)
            | ExprKind::Var(_)
            | ExprKind::Sub(..)
            | ExprKind::Div(..)
            | ExprKind::Exp(_) => false,
        }
    }

    /// Set what the grid contains. Panics if it was already set to something else.
    pub(crate) fn set_grid_kind(&mut self, kind: GridKind) {
        let previous = self.grid_kind.replace(kind);
        assert!(
            previous.is_none_or(|previous| previous == kind),
            "kernels can't use both thread positions and groups"
        );
    }

    /// Panic if a loop or condition is being recorded.
    ///
    /// `operations` describes what can't be used there.
    pub(crate) fn check_not_nested(&self, operations: &str) {
        assert!(
            self.depth == 0,
            "{operations} can't be used inside loops or conditions"
        );
    }

    /// Panic if some threads in a group might not reach the code which is being recorded.
    ///
    /// `operations` describes what can't be used there.
    pub(crate) fn check_reached_by_group(&self, operations: &str) {
        assert!(
            self.varying_depth == 0,
            "{operations} can't be used inside loops, or conditions which depend on the thread"
        );
    }

    /// Record that a shared array is used.
    ///
    /// Panics if a barrier is needed first.
    pub(crate) fn use_shared(&mut self, id: SharedId, usage: SharedUsage) {
        let array = &mut self.shared_arrays[id.0];
        let is_allowed = match array.usage {
            SharedUsage::Unused => true,
            SharedUsage::Loaded => usage == SharedUsage::Loaded,
            SharedUsage::Stored => false,
        };
        assert!(
            is_allowed,
            "shared array \"{}\" needs a barrier before it is used again",
            array.name
        );
        array.usage = usage;
    }

    /// Add a name that is used in the generated code.
    ///
    /// Panics if it is already used or is not an identifier.
    pub(crate) fn declare(&mut self, name: &str) -> String {
        self.check_unused(name);
        self.names.push(name.to_string());
        name.to_string()
    }

    /// Add a variable which can be used until the end of the current block.
    ///
    /// Panics if the name is already used or is not an identifier.
    pub(crate) fn declare_local(&mut self, name: &str) -> VarId {
        self.check_unused(name);
        let var = self.add_var(name.to_string());
        self.scope.push(var);
        var
    }

    /// Add a variable without checking its name or adding it to the current scope.
    pub(crate) fn add_var(&mut self, name: String) -> VarId {
        self.vars.push(name);
        VarId(self.vars.len() - 1)
    }

    /// Panic if a name is already used or is not an identifier.
    fn check_unused(&self, name: &str) {
        check_identifier(name);
        let mut locals = self.scope.iter().map(|var| &self.vars[var.0]);
        assert!(
            self.names.iter().all(|other| other != name) && locals.all(|other| other != name),
            "name \"{name}\" is already used"
        );
    }

    /// Panic if a variable was declared in a block which has ended.
    pub(crate) fn check_var_scope(&self, var: VarId) {
        let is_argument = self.grid_position.contains(&var)
            || self.local_position == Some(var)
            || (self.subgroup)
                .is_some_and(|vars| [vars.index, vars.lane, vars.count].contains(&var));
        assert!(
            is_argument || self.scope.contains(&var),
            "variable \"{}\" is used outside of the block that declares it",
            self.vars[var.0]
        );
    }

    /// Panic if an expression uses a variable that was declared in a block which has ended.
    pub(crate) fn check_expr_scope(&self, id: ExprId) {
        match self.exprs[id.0] {
            ExprKind::Index(var) | ExprKind::Var(var) => self.check_var_scope(var),
            ExprKind::GroupSize | ExprKind::Param(_) | ExprKind::Constant(_) => {}
            ExprKind::Add(x, y)
            | ExprKind::Sub(x, y)
            | ExprKind::Mul(x, y)
            | ExprKind::Div(x, y) => {
                self.check_expr_scope(x);
                self.check_expr_scope(y);
            }
            ExprKind::Exp(x) | ExprKind::Compare(_, x, _) => self.check_expr_scope(x),
        }
    }
}

/// The threads that can access a buffer.
#[derive(Copy, Clone, Debug, PartialEq)]
enum Scope {
    /// All threads in a launch.
    Launch,

    /// Threads in the same group.
    Group,
}

/// The arguments of a launch.
struct Launch<'a> {
    params: &'a [u32],
    buffer_lens: &'a [usize],

    group_size: u32,

    /// Number of values that each position and loop variable can have. This is the largest number
    /// for any thread that runs the current statement, and is one for other variables.
    index_counts: Vec<u32>,

    /// Variables of the loops containing the current statement, where each value is used by only one
    /// thread in a group.
    divided_loops: Vec<VarId>,
}

/// Panic if a name can't be used in generated code.
fn check_identifier(name: &str) {
    let is_valid = name.starts_with(|c: char| c.is_ascii_alphabetic())
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    assert!(is_valid, "\"{name}\" is not an identifier");
}

#[cfg(test)]
mod tests {
    use super::{Grid, Kernel};
    use crate::{Builder, Expr, SubgroupNames};

    fn copy_2d(k: Builder) {
        let input = k.input("input");
        let output = k.output("output");
        let in_stride = k.param("in_stride");
        let [x_stride, y_stride] = ["x_stride", "y_stride"].map(|name| k.param(name));
        let offset = k.param("offset");
        let [x, y] = k.thread_position(["x", "y"]);
        let value = k.let_("value", input.load(y * in_stride + x));
        output.store(y * y_stride + x * x_stride + offset, value);
    }

    #[test]
    fn test_check_launch() {
        struct Case {
            grid: &'static [u32],
            // Input stride, output strides for x and y, and output offset.
            params: &'static [u32],
            buffer_lens: &'static [usize],
            expected: Result<(), &'static str>,
        }
        let overlap = Err("threads may store to the same element of buffer \"output\"");
        let cases = [
            // Contiguous output.
            Case {
                grid: &[3, 2],
                params: &[3, 1, 3, 0],
                buffer_lens: &[6, 6],
                expected: Ok(()),
            },
            // Transposed output.
            Case {
                grid: &[3, 2],
                params: &[3, 2, 1, 0],
                buffer_lens: &[6, 6],
                expected: Ok(()),
            },
            // Gaps and an offset.
            Case {
                grid: &[3, 2],
                params: &[5, 2, 10, 4],
                buffer_lens: &[8, 19],
                expected: Ok(()),
            },
            // Broadcast input.
            Case {
                grid: &[3, 2],
                params: &[0, 1, 3, 0],
                buffer_lens: &[3, 6],
                expected: Ok(()),
            },
            // Empty grid.
            Case {
                grid: &[3, 0],
                params: &[3, 1, 3, 0],
                buffer_lens: &[0, 0],
                expected: Ok(()),
            },
            // Input is too short.
            Case {
                grid: &[3, 2],
                params: &[3, 1, 3, 0],
                buffer_lens: &[5, 6],
                expected: Err("index 5 is out of bounds for buffer \"input\" with length 5"),
            },
            // Output is too short.
            Case {
                grid: &[3, 2],
                params: &[3, 1, 3, 1],
                buffer_lens: &[6, 6],
                expected: Err("index 6 is out of bounds for buffer \"output\" with length 6"),
            },
            // The index would wrap to zero.
            Case {
                grid: &[1, 3],
                params: &[1 << 31, 1, 1, 0],
                buffer_lens: &[6, 6],
                expected: Err("index for buffer \"input\" overflows"),
            },
            // Rows of the output overlap.
            Case {
                grid: &[3, 2],
                params: &[3, 1, 2, 0],
                buffer_lens: &[6, 6],
                expected: overlap,
            },
            // All rows of the output are the same.
            Case {
                grid: &[3, 2],
                params: &[3, 1, 0, 0],
                buffer_lens: &[6, 6],
                expected: overlap,
            },
            // Strides of dimensions with one element don't matter.
            Case {
                grid: &[3, 1],
                params: &[3, 1, 0, 0],
                buffer_lens: &[6, 6],
                expected: Ok(()),
            },
            // Indices are distinct, but the strides are interleaved.
            Case {
                grid: &[3, 2],
                params: &[3, 2, 3, 0],
                buffer_lens: &[6, 8],
                expected: overlap,
            },
            Case {
                grid: &[3],
                params: &[3, 1, 3, 0],
                buffer_lens: &[6, 6],
                expected: Err("expected 2 grid dimensions but got 1"),
            },
            Case {
                grid: &[3, 2],
                params: &[3],
                buffer_lens: &[6, 6],
                expected: Err("expected 4 parameters but got 1"),
            },
            Case {
                grid: &[3, 2],
                params: &[3, 1, 3, 0],
                buffer_lens: &[6],
                expected: Err("expected 2 buffers but got 1"),
            },
        ];
        let kernel = Kernel::record("copy_2d", copy_2d);
        for Case {
            grid,
            params,
            buffer_lens,
            expected,
        } in cases
        {
            let result = kernel.check_launch(Grid::Threads(grid), params, buffer_lens);
            assert_eq!(
                result,
                expected.map_err(|err| err.to_string()),
                "grid {grid:?} params {params:?} buffer_lens {buffer_lens:?}"
            );
        }
    }

    #[test]
    fn test_nonlinear_load() {
        let kernel = Kernel::record("nonlinear", |k| {
            let input = k.input("input");
            let output = k.output("output");
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x", input.load(i * i));
            output.store(i, x);
        });
        assert_eq!(
            kernel.check_launch(Grid::Threads(&[4]), &[], &[10, 4]),
            Ok(())
        );
        let err = (kernel.check_launch(Grid::Threads(&[4]), &[], &[9, 4])).unwrap_err();
        assert!(err.contains("index 9 is out of bounds"), "{err}");
    }

    #[test]
    fn test_check_loops() {
        struct Case {
            kernel: fn(Builder),
            grid: &'static [u32],
            params: &'static [u32],
            buffer_lens: &'static [usize],
            expected: Result<(), &'static str>,
        }

        fn sum_rows(k: Builder) {
            let input = k.input("input");
            let output = k.output("output");
            let cols = k.param("cols");
            let [row] = k.thread_position(["row"]);
            let sum = k.var("sum", 0.0);
            k.for_("col", cols, |col| {
                sum.add_assign(k.let_("x", input.load(row * cols + col)));
            });
            output.store(row, k.let_("total", sum.get()));
        }

        // The number of iterations is different in each thread.
        fn sum_triangle(k: Builder) {
            let input = k.input("input");
            let output = k.output("output");
            let [row] = k.thread_position(["row"]);
            let sum = k.var("sum", 0.0);
            k.for_("col", row, |col| {
                sum.add_assign(k.let_("x", input.load(col)));
            });
            output.store(row, k.let_("total", sum.get()));
        }

        // Each thread stores several elements.
        fn store_blocks(k: Builder) {
            let output = k.output("output");
            let [len, thread_stride, stride] =
                ["len", "thread_stride", "stride"].map(|name| k.param(name));
            let [i] = k.thread_position(["i"]);
            let value = k.var("value", 1.0);
            k.for_("j", len, |j| {
                let x = k.let_("x", value.get());
                output.store(i * thread_stride + j * stride, x);
            });
        }

        fn large_count(k: Builder) {
            let n = k.param("n");
            k.for_("i", n * n, |_| {});
        }

        let overlap = Err("threads may store to the same element of buffer \"output\"");
        let cases = [
            Case {
                kernel: sum_rows,
                grid: &[3],
                params: &[4],
                buffer_lens: &[12, 3],
                expected: Ok(()),
            },
            Case {
                kernel: sum_rows,
                grid: &[3],
                params: &[4],
                buffer_lens: &[11, 3],
                expected: Err("index 11 is out of bounds for buffer \"input\" with length 11"),
            },
            // The loop has no iterations, so the input can be empty.
            Case {
                kernel: sum_rows,
                grid: &[3],
                params: &[0],
                buffer_lens: &[0, 3],
                expected: Ok(()),
            },
            Case {
                kernel: sum_triangle,
                grid: &[4],
                params: &[],
                buffer_lens: &[3, 4],
                expected: Ok(()),
            },
            Case {
                kernel: sum_triangle,
                grid: &[4],
                params: &[],
                buffer_lens: &[2, 4],
                expected: Err("index 2 is out of bounds for buffer \"input\" with length 2"),
            },
            Case {
                kernel: store_blocks,
                grid: &[3],
                params: &[4, 4, 1],
                buffer_lens: &[12],
                expected: Ok(()),
            },
            // Blocks are interleaved.
            Case {
                kernel: store_blocks,
                grid: &[3],
                params: &[4, 1, 3],
                buffer_lens: &[12],
                expected: Ok(()),
            },
            // Each thread stores to one element several times.
            Case {
                kernel: store_blocks,
                grid: &[3],
                params: &[4, 1, 0],
                buffer_lens: &[3],
                expected: Ok(()),
            },
            // Blocks overlap.
            Case {
                kernel: store_blocks,
                grid: &[3],
                params: &[4, 3, 1],
                buffer_lens: &[12],
                expected: overlap,
            },
            // All threads store the same block.
            Case {
                kernel: store_blocks,
                grid: &[3],
                params: &[4, 0, 1],
                buffer_lens: &[12],
                expected: overlap,
            },
            Case {
                kernel: large_count,
                grid: &[],
                params: &[1 << 16],
                buffer_lens: &[],
                expected: Err("end of loop \"i\" overflows"),
            },
        ];
        for Case {
            kernel,
            grid,
            params,
            buffer_lens,
            expected,
        } in cases
        {
            let kernel = Kernel::record("test", kernel);
            let result = kernel.check_launch(Grid::Threads(grid), params, buffer_lens);
            assert_eq!(
                result,
                expected.map_err(|err| err.to_string()),
                "grid {grid:?} params {params:?} buffer_lens {buffer_lens:?}"
            );
        }
    }

    #[test]
    fn test_check_groups() {
        struct Case {
            kernel: fn(Builder),
            grid: Grid<'static>,
            params: &'static [u32],
            buffer_lens: &'static [usize],
            expected: Result<(), &'static str>,
        }

        // Each group stores a row.
        fn square_rows(k: Builder) {
            let input = k.input("input");
            let output = k.output("output");
            let [cols, out_stride] = ["cols", "out_stride"].map(|name| k.param(name));
            let [row] = k.group_position(["row"]);
            let local = k.local_position("local");
            k.for_step("col", local, cols, k.group_size(), |col| {
                let x = k.let_("x", input.load(row * cols + col));
                output.store(row * cols + col * out_stride, x * x);
            });
        }

        // Each thread stores one element.
        fn store_local(k: Builder) {
            let output = k.output("output");
            let stride = k.param("stride");
            let [group] = k.group_position(["group"]);
            let local = k.local_position("local");
            let value = k.var("value", 1.0);
            let x = k.let_("x", value.get());
            output.store(group * k.group_size() + local * stride, x);
        }

        // All threads in a group store to the same element.
        fn store_group(k: Builder) {
            let output = k.output("output");
            let [group] = k.group_position(["group"]);
            let value = k.var("value", 1.0);
            output.store(group, k.let_("x", value.get()));
        }

        // Threads in a group use the same values.
        fn overlapping_loop(k: Builder) {
            let output = k.output("output");
            let [start, end, step] = ["start", "end", "step"].map(|name| k.param(name));
            k.local_position("local");
            let value = k.var("value", 1.0);
            k.for_step("i", start, end, step, |i| {
                let x = k.let_("x", value.get());
                output.store(i, x);
            });
        }

        let groups = |count, size| Grid::Groups {
            count,
            size,
            min_subgroup_size: 32,
        };
        let overlap = Err("threads may store to the same element of buffer \"output\"");
        let cases = [
            Case {
                kernel: square_rows,
                grid: groups(&[3], 4),
                params: &[10, 1],
                buffer_lens: &[30, 30],
                expected: Ok(()),
            },
            // There are more threads than columns.
            Case {
                kernel: square_rows,
                grid: groups(&[3], 32),
                params: &[10, 1],
                buffer_lens: &[30, 30],
                expected: Ok(()),
            },
            Case {
                kernel: square_rows,
                grid: groups(&[3], 32),
                params: &[1, 0],
                buffer_lens: &[3, 3],
                expected: Ok(()),
            },
            Case {
                kernel: square_rows,
                grid: groups(&[3], 4),
                params: &[10, 1],
                buffer_lens: &[29, 30],
                expected: Err("index 29 is out of bounds for buffer \"input\" with length 29"),
            },
            // Each group stores a row to one element.
            Case {
                kernel: square_rows,
                grid: groups(&[3], 4),
                params: &[10, 0],
                buffer_lens: &[30, 30],
                expected: overlap,
            },
            // Only one thread stores to each element.
            Case {
                kernel: square_rows,
                grid: groups(&[3], 1),
                params: &[10, 0],
                buffer_lens: &[30, 30],
                expected: Ok(()),
            },
            // Rows of the output overlap.
            Case {
                kernel: square_rows,
                grid: groups(&[3], 4),
                params: &[10, 2],
                buffer_lens: &[30, 40],
                expected: overlap,
            },
            // Adding the group size to the column would overflow.
            Case {
                kernel: square_rows,
                grid: groups(&[1], 4),
                params: &[u32::MAX - 2, 1],
                buffer_lens: &[30, 30],
                expected: Err("end is too large for loop \"col\""),
            },
            Case {
                kernel: square_rows,
                grid: groups(&[3], 0),
                params: &[10, 1],
                buffer_lens: &[30, 30],
                expected: Err("group size is zero"),
            },
            Case {
                kernel: square_rows,
                grid: Grid::Threads(&[3]),
                params: &[10, 1],
                buffer_lens: &[30, 30],
                expected: Err("kernel uses groups"),
            },
            Case {
                kernel: store_local,
                grid: groups(&[3], 4),
                params: &[1],
                buffer_lens: &[12],
                expected: Ok(()),
            },
            Case {
                kernel: store_local,
                grid: groups(&[3], 4),
                params: &[1],
                buffer_lens: &[11],
                expected: Err("index 11 is out of bounds for buffer \"output\" with length 11"),
            },
            Case {
                kernel: store_local,
                grid: groups(&[3], 4),
                params: &[0],
                buffer_lens: &[12],
                expected: overlap,
            },
            Case {
                kernel: store_group,
                grid: groups(&[3], 4),
                params: &[],
                buffer_lens: &[3],
                expected: overlap,
            },
            Case {
                kernel: store_group,
                grid: groups(&[3], 1),
                params: &[],
                buffer_lens: &[3],
                expected: Ok(()),
            },
            Case {
                kernel: overlapping_loop,
                grid: groups(&[], 4),
                params: &[0, 8, 4],
                buffer_lens: &[8],
                expected: overlap,
            },
            Case {
                kernel: overlapping_loop,
                grid: groups(&[], 1),
                params: &[0, 8, 4],
                buffer_lens: &[8],
                expected: Ok(()),
            },
            Case {
                kernel: overlapping_loop,
                grid: groups(&[], 1),
                params: &[0, 8, 0],
                buffer_lens: &[8],
                expected: Err("step is zero for loop \"i\""),
            },
            Case {
                kernel: |_| {},
                grid: groups(&[], 1),
                params: &[],
                buffer_lens: &[],
                expected: Err("kernel doesn't use groups"),
            },
        ];
        for Case {
            kernel,
            grid,
            params,
            buffer_lens,
            expected,
        } in cases
        {
            let kernel = Kernel::record("test", kernel);
            let result = kernel.check_launch(grid, params, buffer_lens);
            assert_eq!(
                result,
                expected.map_err(|err| err.to_string()),
                "grid {grid:?} params {params:?} buffer_lens {buffer_lens:?}"
            );
        }
    }

    #[test]
    fn test_check_shared_arrays() {
        struct Case {
            kernel: fn(Builder),
            size: u32,
            expected: Result<(), &'static str>,
        }

        const SUBGROUP: SubgroupNames = SubgroupNames {
            index: "subgroup",
            lane: "lane",
            count: "n_subgroups",
        };

        /// Return a value to store.
        fn one(k: Builder<'_>) -> Expr<'_, f32> {
            k.let_("one", k.var("value", 1.0).get())
        }

        // Each thread stores one element.
        fn store_local(k: Builder) {
            k.group_position(["group"]);
            let local = k.local_position("local");
            k.shared_array("array", 64).store(local, one(k));
        }

        // The offset is the same for all threads in a group.
        fn store_group_offset(k: Builder) {
            let [group] = k.group_position(["group"]);
            let local = k.local_position("local");
            k.shared_array("array", 64).store(group + local, one(k));
        }

        // One thread in each subgroup stores.
        fn store_subgroup(k: Builder) {
            k.group_position(["group"]);
            let subgroup = k.subgroup(SUBGROUP);
            let array = k.shared_array("array", 4);
            let one = one(k);
            k.if_(subgroup.lane.equals(0), || array.store(subgroup.index, one));
        }

        // All threads in each subgroup store.
        fn store_subgroup_without_condition(k: Builder) {
            k.group_position(["group"]);
            let subgroup = k.subgroup(SUBGROUP);
            k.shared_array("array", 4).store(subgroup.index, one(k));
        }

        // The thread which stores is different from the one that the index needs.
        fn store_subgroup_wrong_condition(k: Builder) {
            k.group_position(["group"]);
            let subgroup = k.subgroup(SUBGROUP);
            let array = k.shared_array("array", 64);
            let one = one(k);
            k.if_(subgroup.lane.equals(0), || array.store(subgroup.lane, one));
        }

        // The condition only applies to the first store.
        fn store_after_condition(k: Builder) {
            k.group_position(["group"]);
            let local = k.local_position("local");
            let array = k.shared_array("array", 64);
            let one = one(k);
            let zero = k.param("zero");
            k.if_(local.equals(0), || array.store(zero, one));
            k.barrier();
            array.store(zero, one);
        }

        // One thread in each group stores.
        fn store_output(k: Builder) {
            let output = k.output("output");
            let [group] = k.group_position(["group"]);
            let local = k.local_position("local");
            let one = one(k);
            k.if_(local.equals(0), || output.store(group, one));
        }

        // The condition can be true for several threads.
        fn store_output_sum_condition(k: Builder) {
            let output = k.output("output");
            let [group] = k.group_position(["group"]);
            let local = k.local_position("local");
            let one = one(k);
            k.if_((group * local).equals(0), || output.store(group, one));
        }

        fn load_subgroups(k: Builder) {
            k.group_position(["group"]);
            let subgroup = k.subgroup(SUBGROUP);
            let array = k.shared_array("array", 4);
            k.for_("i", subgroup.count, |i| {
                k.let_("x", array.load(i));
            });
        }

        let overlap = Err("threads may store to the same element of buffer \"array\"");
        let cases = [
            Case {
                kernel: store_local,
                size: 64,
                expected: Ok(()),
            },
            Case {
                kernel: store_local,
                size: 65,
                expected: Err("index 64 is out of bounds for buffer \"array\" with length 64"),
            },
            Case {
                kernel: store_group_offset,
                size: 32,
                expected: Ok(()),
            },
            Case {
                kernel: store_subgroup,
                size: 128,
                expected: Ok(()),
            },
            Case {
                kernel: store_subgroup,
                size: 160,
                expected: Err("index 4 is out of bounds for buffer \"array\" with length 4"),
            },
            Case {
                kernel: store_subgroup_without_condition,
                size: 128,
                expected: overlap,
            },
            Case {
                kernel: store_subgroup_wrong_condition,
                size: 128,
                expected: overlap,
            },
            Case {
                kernel: store_after_condition,
                size: 32,
                expected: overlap,
            },
            Case {
                kernel: store_output,
                size: 32,
                expected: Ok(()),
            },
            Case {
                kernel: store_output_sum_condition,
                size: 32,
                expected: Err("threads may store to the same element of buffer \"output\""),
            },
            Case {
                kernel: load_subgroups,
                size: 128,
                expected: Ok(()),
            },
            Case {
                kernel: load_subgroups,
                size: 160,
                expected: Err("index 4 is out of bounds for buffer \"array\" with length 4"),
            },
            Case {
                kernel: load_subgroups,
                size: 48,
                expected: Err("group size 48 is not a multiple of subgroup size 32"),
            },
            Case {
                kernel: |k| {
                    k.let_("sum", k.subgroup_sum(one(k)));
                    k.group_position(["group"]);
                },
                size: 48,
                expected: Err("group size 48 is not a multiple of subgroup size 32"),
            },
            // Kernels which don't use subgroups support any size.
            Case {
                kernel: store_local,
                size: 48,
                expected: Ok(()),
            },
        ];
        for (
            i,
            Case {
                kernel,
                size,
                expected,
            },
        ) in cases.into_iter().enumerate()
        {
            let kernel = Kernel::record("test", kernel);
            let grid = Grid::Groups {
                count: &[3],
                size,
                min_subgroup_size: 32,
            };
            let params = vec![0; kernel.params.len()];
            let buffer_lens = vec![3; kernel.buffers.len()];
            let result = kernel.check_launch(grid, &params, &buffer_lens);
            assert_eq!(result, expected.map_err(|err| err.to_string()), "case {i}");
        }
    }

    #[test]
    #[should_panic(
        expected = "barriers can't be used inside loops, or conditions which depend on the thread"
    )]
    fn test_barrier_in_condition() {
        Kernel::record("barrier_in_condition", |k| {
            let local = k.local_position("local");
            k.if_(local.equals(0), || k.barrier());
        });
    }

    #[test]
    #[should_panic(
        expected = "subgroup reductions can't be used inside loops, or conditions which depend on the thread"
    )]
    fn test_subgroup_sum_in_loop() {
        Kernel::record("subgroup_sum_in_loop", |k| {
            let n = k.param("n");
            let x = k.let_("x", k.var("value", 1.0).get());
            k.for_("i", n, |_| {
                k.let_("sum", k.subgroup_sum(x));
            });
        });
    }

    #[test]
    fn test_barrier_in_uniform_condition() {
        Kernel::record("barrier_in_uniform_condition", |k| {
            let n = k.param("n");
            let [x] = k.group_position(["x"]);
            let subgroup = k.subgroup(SubgroupNames {
                index: "subgroup",
                lane: "lane",
                count: "n_subgroups",
            });
            k.if_(subgroup.count.greater_than(1), || {
                k.if_((x * n).equals(0), || k.barrier());
                k.barrier();
            });
            k.barrier();
        });
    }

    #[test]
    #[should_panic(expected = "shared array \"array\" needs a barrier before it is used again")]
    fn test_load_after_conditional_barrier() {
        Kernel::record("load_after_conditional_barrier", |k| {
            let n = k.param("n");
            let local = k.local_position("local");
            let array = k.shared_array("array", 32);
            array.store(local, 1.0);
            // There is no barrier if the condition is false.
            k.if_(n.equals(0), || k.barrier());
            k.let_("x", array.load(local));
        });
    }

    #[test]
    #[should_panic(expected = "shared array \"array\" needs a barrier before it is used again")]
    fn test_load_without_barrier() {
        Kernel::record("load_without_barrier", |k| {
            let local = k.local_position("local");
            let array = k.shared_array("array", 32);
            array.store(local, k.let_("x", k.var("value", 1.0).get()));
            k.let_("y", array.load(local));
        });
    }

    #[test]
    #[should_panic(expected = "shared array \"array\" needs a barrier before it is used again")]
    fn test_store_without_barrier() {
        Kernel::record("store_without_barrier", |k| {
            let local = k.local_position("local");
            let array = k.shared_array("array", 32);
            let x = k.let_("x", array.load(local));
            array.store(local, x);
        });
    }

    #[test]
    #[should_panic(expected = "kernels can't use both thread positions and groups")]
    fn test_threads_and_groups() {
        Kernel::record("threads_and_groups", |k| {
            k.thread_position(["i"]);
            k.local_position("local");
        });
    }

    #[test]
    #[should_panic(expected = "step for loop \"i\" can be different in each thread")]
    fn test_varying_step() {
        Kernel::record("varying_step", |k| {
            let n = k.param("n");
            let local = k.local_position("local");
            k.for_step("i", local, n, local, |_| {});
        });
    }

    #[test]
    #[should_panic(expected = "variable \"x\" is used outside of the block that declares it")]
    fn test_use_after_loop() {
        Kernel::record("use_after_loop", |k| {
            let input = k.input("input");
            let n = k.param("n");
            let sum = k.var("sum", 0.0);
            let mut last = None;
            k.for_("i", n, |i| last = Some(k.let_("x", input.load(i))));
            k.for_("i", n, |i| {
                // This has the same name, but is a different variable.
                k.let_("x", input.load(i));
                sum.add_assign(last.unwrap());
            });
        });
    }

    #[test]
    #[should_panic(expected = "variable \"i\" is used outside of the block that declares it")]
    fn test_use_index_after_loop() {
        Kernel::record("use_index_after_loop", |k| {
            let input = k.input("input");
            let n = k.param("n");
            let mut last = None;
            k.for_("i", n, |i| last = Some(i));
            k.let_("x", input.load(last.unwrap() + n));
        });
    }

    #[test]
    #[should_panic(expected = "variable \"sum\" is used outside of the block that declares it")]
    fn test_use_var_after_loop() {
        Kernel::record("use_var_after_loop", |k| {
            let n = k.param("n");
            let mut var = None;
            k.for_("i", n, |_| var = Some(k.var("sum", 0.0)));
            k.let_("x", var.unwrap().get());
        });
    }

    #[test]
    #[should_panic(expected = "index for storing to \"output\" is not linear")]
    fn test_nonlinear_store() {
        Kernel::record("nonlinear", |k| {
            let input = k.input("input");
            let output = k.output("output");
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x", input.load(i));
            output.store(i * i, x);
        });
    }

    #[test]
    #[should_panic(expected = "output \"output\" is already stored")]
    fn test_store_twice() {
        Kernel::record("store_twice", |k| {
            let input = k.input("input");
            let output = k.output("output");
            let offset = k.param("offset");
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x", input.load(i));
            output.store(i, x);
            output.store(i + offset, x);
        });
    }

    #[test]
    #[should_panic(expected = "name \"x\" is already used")]
    fn test_duplicate_name() {
        Kernel::record("duplicate", |k| {
            k.input("x");
            k.thread_position(["x"]);
        });
    }

    #[test]
    #[should_panic(expected = "\"a b\" is not an identifier")]
    fn test_invalid_name() {
        Kernel::record("invalid", |k| {
            k.input("a b");
        });
    }
}
