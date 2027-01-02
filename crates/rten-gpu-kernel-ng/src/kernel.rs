//! Recorded kernels.

use std::cell::RefCell;

use crate::args::{FieldBuilder, Inputs, Params};
use crate::builder::Builder;
use crate::codegen::{self, cuda, metal, spirv};
use crate::ir::{
    Array, Buffer, BufferId, CompareOp, ElementType, ExprId, ExprKind, GridKind, ParamField,
    ParamType, ReduceOp, SharedArray, SharedId, SharedUsage, Source, Steps, Stmt, SubgroupVars,
    VarId,
};
use crate::template::KernelTemplate;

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

        /// Number of threads in each dimension of [`Builder::local_position`]. This has one
        /// dimension if the kernel doesn't use it.
        size: &'a [u32],

        /// The smallest size that subgroups can have on the GPU. This is the warp size for CUDA.
        ///
        /// If the kernel uses subgroups, the number of threads must be a multiple of this.
        min_subgroup_size: u32,
    },
}

/// A recorded kernel.
#[derive(Clone, Debug)]
pub struct Kernel {
    pub(crate) name: String,

    /// Buffers in the order they were declared, which is also the order they are bound in.
    pub(crate) buffers: Vec<Buffer>,

    /// The expression for each value in the struct that contains the parameters, such as `len` or
    /// `shape[0]`.
    pub(crate) params: Vec<String>,

    /// Name of the struct that contains the parameters.
    pub(crate) params_name: String,

    pub(crate) param_fields: Vec<ParamField>,

    /// Names of all local variables. Several variables can have the same name if they are in
    /// different blocks.
    pub(crate) vars: Vec<String>,

    /// What the grid contains, or `None` if the kernel doesn't use positions or the group size.
    pub(crate) grid_kind: Option<GridKind>,

    /// Variables containing the position of the thread or its group in each dimension of the grid.
    pub(crate) grid_position: Vec<VarId>,

    /// Variables containing the thread's position in each dimension of its group.
    pub(crate) local_position: Vec<VarId>,

    /// Number of threads in each dimension of a group, if the kernel only supports one size.
    pub(crate) required_group_size: Option<Vec<u32>>,
    pub(crate) subgroup: Option<SubgroupVars>,
    pub(crate) uses_group_size: bool,

    /// The subgroup reductions that the kernel uses.
    pub(crate) subgroup_ops: Vec<(ReduceOp, ElementType)>,

    /// Variables which can be modified.
    pub(crate) mutable_vars: Vec<VarId>,
    pub(crate) arrays: Vec<Array>,
    pub(crate) shared_arrays: Vec<SharedArray>,
    pub(crate) exprs: Vec<ExprKind>,
    pub(crate) body: Vec<Stmt>,

    /// Names which can't be used for anything else in the kernel.
    names: Vec<String>,

    /// Variables declared by statements, which can be used by the code that is being recorded.
    pub(crate) scope: Vec<VarId>,

    /// Number of loops and conditions that contain the code which is being recorded.
    pub(crate) depth: usize,

    /// Number of these which threads in the same group can run a different number of times.
    pub(crate) varying_depth: usize,

    /// Loop variables which have the same value in all threads of a group that run an iteration.
    pub(crate) group_uniform_vars: Vec<VarId>,

    /// Number of statements which store to shared arrays.
    pub(crate) n_shared_stores: usize,
}

impl Kernel {
    /// Record the variant of a kernel that a template describes.
    ///
    /// Panics if the kernel is invalid.
    pub fn from_template<K: KernelTemplate>(template: &K) -> Kernel {
        let kernel = Self::record_with_params(K::NAME, K::Params::NAME, |k| {
            let params = K::Params::fields(FieldBuilder::new(k));
            template.record(k, K::Inputs::slots(), params);
        });
        let n_outputs = kernel.buffers.iter().filter(|b| b.is_output).count();
        assert!(
            n_outputs == 1 && kernel.buffers.last().is_some_and(|b| b.is_output),
            "kernel should declare one output, after its inputs"
        );
        kernel
    }

    /// Record a kernel without using a template, for tests.
    #[cfg(test)]
    pub(crate) fn record(name: &str, f: impl for<'k> FnOnce(Builder<'k>)) -> Kernel {
        Self::record_with_params(name, "Params", f)
    }

    /// Record a kernel, by calling `f` once. `params_name` is the name of the struct that contains
    /// its parameters.
    ///
    /// Panics if a name is not an identifier.
    fn record_with_params(
        name: &str,
        params_name: &str,
        f: impl for<'k> FnOnce(Builder<'k>),
    ) -> Kernel {
        let mut kernel = Kernel {
            name: String::new(),
            buffers: Vec::new(),
            params: Vec::new(),
            params_name: String::new(),
            param_fields: Vec::new(),
            vars: Vec::new(),
            grid_kind: None,
            grid_position: Vec::new(),
            local_position: Vec::new(),
            required_group_size: None,
            subgroup: None,
            uses_group_size: false,
            subgroup_ops: Vec::new(),
            mutable_vars: Vec::new(),
            arrays: Vec::new(),
            shared_arrays: Vec::new(),
            exprs: Vec::new(),
            body: Vec::new(),
            names: Vec::new(),
            scope: Vec::new(),
            depth: 0,
            varying_depth: 0,
            group_uniform_vars: Vec::new(),
            n_shared_stores: 0,
        };
        kernel.name = codegen::valid_name(&kernel.declare(name));
        kernel.params_name = codegen::valid_name(&kernel.declare(params_name));
        let kernel = RefCell::new(kernel);
        f(Builder::new(&kernel));
        kernel.into_inner()
    }

    /// Return the name of the function in Metal and CUDA code.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the number of buffers. These are the inputs that the kernel declares and the output.
    pub fn n_buffers(&self) -> usize {
        self.buffers.len()
    }

    /// Return the type of the elements in each buffer.
    pub fn buffer_types(&self) -> impl Iterator<Item = ElementType> {
        self.buffers.iter().map(|buffer| buffer.ty)
    }

    /// Return true if the kernel has parameters. The generated function doesn't have an argument for
    /// them otherwise.
    pub fn has_params(&self) -> bool {
        !self.params.is_empty()
    }

    /// Return the number of dimensions of the grid. See [`Grid`].
    pub fn grid_dims(&self) -> usize {
        self.grid_position.len()
    }

    /// Return the number of dimensions of each group. See [`Grid::Groups`].
    pub fn group_dims(&self) -> usize {
        self.local_position.len().max(1)
    }

    /// Return the number of threads in each dimension of a group, if the kernel only supports one
    /// size.
    pub fn required_group_size(&self) -> Option<&[u32]> {
        self.required_group_size.as_deref()
    }

    /// Return true if the kernel uses the position in a subgroup or subgroup operations.
    pub fn uses_subgroups(&self) -> bool {
        self.subgroup.is_some() || !self.subgroup_ops.is_empty()
    }

    /// Return the values of the inputs that the kernel declares, in the same order. The buffers for a
    /// launch are these inputs followed by the output.
    ///
    /// `inputs` contains the [name and value](crate::args::InputValues::values) of each input. Fails
    /// if an input is missing, or if there is a value for one that the kernel doesn't declare.
    pub fn bind_inputs<T>(
        &self,
        inputs: impl IntoIterator<Item = (&'static str, Option<T>)>,
    ) -> Result<Vec<T>, String> {
        let mut values: Vec<_> = (inputs.into_iter())
            .filter_map(|(name, value)| Some((name, value?)))
            .collect();
        let bound: Result<Vec<T>, String> = (self.buffers.iter())
            .filter(|buffer| !buffer.is_output)
            .map(|buffer| {
                let index = values.iter().position(|(name, _)| *name == buffer.name);
                let index = index.ok_or_else(|| format!("missing input \"{}\"", buffer.name))?;
                Ok(values.remove(index).1)
            })
            .collect();
        let bound = bound?;
        match values.first() {
            Some((name, _)) => Err(format!("input \"{name}\" is not used by the kernel")),
            None => Ok(bound),
        }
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
    /// The grid of blocks must have one dimension:
    ///
    /// - If the grid contains threads, there must be enough blocks to contain all of them. The total
    ///   number of threads, including the unused ones in the last block, must fit in a `u32`.
    /// - If the grid contains groups, each one is a block.
    pub fn to_cuda(&self) -> String {
        cuda::write_kernel(self)
    }

    /// Return a SPIR-V module for Vulkan which contains this kernel.
    ///
    /// - The entry point is called `main`.
    /// - Buffers have the bindings 0, 1 and so on in descriptor set 0.
    /// - Push constants contain these integers:
    ///   1. The offset of the first element to use in each buffer. This allows buffers to start at a
    ///      position which the device doesn't support for descriptors. The sum of an offset and the
    ///      buffer's length must fit in a `u32`.
    ///   2. The number of threads or groups in each dimension of the grid. There are always three.
    ///   3. The parameters.
    /// - The number of threads in each dimension of a group is set by the specialization constants
    ///   with IDs 0, 1 and 2. Dimensions that the kernel doesn't use are always one, and there are
    ///   no specialization constants if it [requires a size](Builder::require_group_size).
    /// - Groups are numbered along the X dimension of the dispatch and then the Y dimension. There
    ///   must be enough to contain all threads or groups in the grid, and extra ones do nothing.
    ///   The total number of threads must fit in a `u32`.
    /// - If the kernel [uses subgroups](Self::uses_subgroups), the pipeline must require full
    ///   subgroups. Vulkan requires the group size to be a multiple of `maxSubgroupSize` in this
    ///   case. The smallest size for [`Grid::Groups`] is `minSubgroupSize`, because drivers can
    ///   choose a different size for each shader.
    pub fn to_spirv(&self) -> Vec<u32> {
        spirv::write_kernel(self)
    }

    /// Check that a launch doesn't access elements outside of its buffers and arrays, and
    /// that threads don't store to the same element.
    ///
    /// `params` contains the [values](Params::values) of the kernel's parameters. `buffer_lens`
    /// contains the number of elements in each buffer, in the order that the kernel declares them.
    ///
    /// Some valid launches are rejected:
    ///
    /// - Strides in the index of a store are only supported if each one skips all the elements that
    ///   smaller strides can reach.
    /// - Divisors can't be zero, even in statements that no thread runs.
    /// - Loops are assumed to use all values which are less than the end, even if the start or step
    ///   skips some of them.
    ///
    /// The caller must check that outputs don't overlap other buffers. An output can be the same
    /// buffer as an input if all loads from the input use the same index as the store. This doesn't
    /// apply to atomic outputs, which can't overlap any input.
    pub fn check_launch(
        &self,
        grid: Grid,
        params: &[u32],
        buffer_lens: &[usize],
    ) -> Result<(), String> {
        let (kind, grid, group_shape, min_subgroup_size) = match grid {
            Grid::Threads(count) => (GridKind::Threads, count, [1].as_slice(), 1),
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
        if group_shape.contains(&0) {
            return Err("group size is zero".to_string());
        }
        let group_size = (group_shape.iter())
            .try_fold(1u32, |size, dim| size.checked_mul(*dim))
            .ok_or("group size overflows")?;
        if min_subgroup_size == 0 {
            return Err("subgroup size is zero".to_string());
        }
        // Subgroup operations are undefined in CUDA if some threads in a warp don't exist.
        if self.uses_subgroups() && !group_size.is_multiple_of(min_subgroup_size) {
            return Err(format!(
                "group size {group_size} is not a multiple of subgroup size {min_subgroup_size}"
            ));
        }
        for (name, expected, actual) in [
            ("grid dimensions", self.grid_dims(), grid.len()),
            ("group dimensions", self.group_dims(), group_shape.len()),
            ("parameters", self.params.len(), params.len()),
            ("buffers", self.buffers.len(), buffer_lens.len()),
        ] {
            if expected != actual {
                return Err(format!("expected {expected} {name} but got {actual}"));
            }
        }
        if let Some(required) = &self.required_group_size
            && required != group_shape
        {
            return Err(format!(
                "group size is {group_shape:?} but the kernel requires {required:?}"
            ));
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
            bounds: Vec::new(),
        };
        self.check_nonzero(&launch)?;
        for (var, size) in self.grid_position.iter().zip(grid) {
            launch.index_counts[var.0] = *size;
        }
        for (var, size) in self.local_position.iter().zip(group_shape) {
            launch.index_counts[var.0] = *size;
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

    /// Check that divisors and the sizes for clamped indices are not zero.
    fn check_nonzero(&self, launch: &Launch) -> Result<(), String> {
        for expr in &self.exprs {
            let (name, value) = match expr {
                ExprKind::DivInteger(_, divisor) | ExprKind::RemInteger(_, divisor) => {
                    ("divisor", divisor)
                }
                ExprKind::ClampIndex { size, .. } => ("size for clamped index", size),
                _ => continue,
            };
            let value = (self.max_value(*value, launch)).ok_or(format!("{name} overflows"))?;
            if value == 0 {
                return Err(format!("{name} is zero"));
            }
        }
        Ok(())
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
                Stmt::Let {
                    value: Source::Array { array, index },
                    ..
                }
                | Stmt::StoreArray { array, index, .. }
                | Stmt::AddAssignArray { array, index, .. } => {
                    let Array { var, len } = &self.arrays[array.0];
                    let array = (self.vars[var.0].as_str(), *len as usize);
                    self.check_index(array, *index, launch)?;
                }
                Stmt::Store { buffer, index, .. } => {
                    let info = self.buffer_info(*buffer, launch);
                    if self.buffers[buffer.0].is_atomic {
                        self.check_index(info, *index, launch)?;
                    } else {
                        self.check_store(info, *index, Scope::Launch, launch)?;
                    }
                }
                Stmt::StoreShared { array, index, .. } => {
                    self.check_store(self.shared_info(*array), *index, Scope::Group, launch)?;
                }
                Stmt::If { condition, body } => {
                    // Use conditions like `lane == 0` to find which threads run the body.
                    let zero_var = self.zero_var(*condition);
                    let count =
                        zero_var.map(|var| std::mem::replace(&mut launch.index_counts[var.0], 1));
                    // Use conditions like `row < rows` to limit the values that are used in the
                    // body.
                    let n_bounds = launch.bounds.len();
                    if let ExprKind::Compare(CompareOp::Less, x, end) = self.exprs[condition.0] {
                        let max_end = self.max_value(end, launch).ok_or("condition overflows")?;
                        if max_end == 0 {
                            // No thread runs the body.
                            continue;
                        }
                        if !self.is_uniform(x) {
                            launch.bounds.push((x, max_end - 1));
                        } else if self.max_value(x, launch).is_some_and(|x| x >= max_end) {
                            continue;
                        }
                    }
                    self.check_block(body, launch)?;
                    launch.bounds.truncate(n_bounds);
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
                Stmt::LetInteger { .. }
                | Stmt::LetElement { .. }
                | Stmt::Let {
                    value: Source::Var(_) | Source::SubgroupReduce(..),
                    ..
                }
                | Stmt::Array(_)
                | Stmt::Shared(_)
                | Stmt::Barrier
                | Stmt::Var { .. }
                | Stmt::Assign { .. }
                | Stmt::Update { .. } => {}
            }
        }
        Ok(())
    }

    /// Return the position or loop variable which is zero if a condition is true.
    fn zero_var(&self, condition: ExprId) -> Option<VarId> {
        match self.exprs[condition.0] {
            ExprKind::Compare(CompareOp::Equal, x, y) => match (&self.exprs[x.0], &self.exprs[y.0])
            {
                (ExprKind::Index(var), ExprKind::Integer(0)) => Some(*var),
                _ => None,
            },
            _ => None,
        }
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
            ExprKind::Index(var) => self.local_position == [var],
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

    /// Return an upper limit for an integer expression, in any thread or iteration of a loop that
    /// runs the current statement, or `None` if it can overflow.
    ///
    /// This is the exact value if the expression is [uniform](Self::is_uniform).
    fn max_value(&self, id: ExprId, launch: &Launch) -> Option<u32> {
        let max = match self.exprs[id.0] {
            // The remainder can decrease if the dividend increases.
            ExprKind::RemInteger(x, divisor) if !self.is_uniform(x) => {
                let max_remainder = self.max_value(divisor, launch)? - 1;
                self.max_value(x, launch)?.min(max_remainder)
            }
            // The value can depend on the content of buffers.
            ExprKind::ClampIndex { size, .. } => self.max_value(size, launch)? - 1,
            // Other operators on integers never decrease if an operand increases, as divisors are
            // the same in all threads. The result is largest when the operands are. If calculating
            // this doesn't overflow, other values don't either.
            _ => self.eval(
                id,
                launch,
                &|var| launch.index_counts[var.0] - 1,
                &|operand| self.max_value(operand, launch),
            )?,
        };
        // A value which overflowed could also be less than the limit in a condition, but it might
        // not be different in each thread. This is why the limit is only used afterwards.
        let bounds = launch.bounds.iter().filter(|(expr, _)| *expr == id);
        Some(bounds.fold(max, |max, (_, bound)| max.min(*bound)))
    }

    /// Return the value of an integer expression, or `None` if it overflows.
    ///
    /// `index` returns the values of positions and loop variables, and `operand` returns the values
    /// of the expression's operands.
    fn eval(
        &self,
        id: ExprId,
        launch: &Launch,
        index: &dyn Fn(VarId) -> u32,
        operand: &dyn Fn(ExprId) -> Option<u32>,
    ) -> Option<u32> {
        match self.exprs[id.0] {
            ExprKind::Index(var) => Some(index(var)),
            ExprKind::Named(_, x) => operand(x),
            ExprKind::GroupSize => Some(launch.group_size),
            ExprKind::Param(param) => Some(launch.params[param]),
            ExprKind::Integer(value) => Some(value),
            ExprKind::Add(x, y) => operand(x)?.checked_add(operand(y)?),
            ExprKind::Mul(x, y) => operand(x)?.checked_mul(operand(y)?),
            ExprKind::DivInteger(x, y) => operand(x)?.checked_div(operand(y)?),
            ExprKind::RemInteger(x, y) => operand(x)?.checked_rem(operand(y)?),
            ExprKind::Constant(_)
            | ExprKind::Var(..)
            | ExprKind::Sub(..)
            | ExprKind::Div(..)
            | ExprKind::AddSigned(..)
            | ExprKind::SubSigned(..)
            | ExprKind::ClampIndex { .. }
            | ExprKind::Function(..)
            | ExprKind::BinaryFunction(..)
            | ExprKind::MulAdd(..)
            | ExprKind::And(..)
            | ExprKind::Or(..)
            | ExprKind::Not(_)
            | ExprKind::RoundToSigned(_)
            | ExprKind::FloatParam(_)
            | ExprKind::ToFloat(_)
            | ExprKind::SignedInteger(_)
            | ExprKind::ToSigned(_)
            | ExprKind::Compare(..)
            | ExprKind::CompareValues(..)
            | ExprKind::Select { .. } => {
                unreachable!("expression can't be evaluated")
            }
        }
    }

    /// Return true if a linear index is known to be different in each thread.
    ///
    /// The index must not overflow in any thread.
    fn has_distinct_indices(&self, index: ExprId, scope: Scope, launch: &Launch) -> bool {
        let Some(terms) = self.find_determined_terms(index, scope, launch) else {
            return false;
        };
        let is_distinguished = |var: &VarId| {
            // If a variable has only one value, threads with other values don't store.
            launch.index_counts[var.0] == 1
                || terms.contains(&Term::Var(*var))
                || self.is_determined_by_digits(*var, &terms, launch)
        };

        // The index must distinguish the threads in a group, even if the kernel doesn't declare
        // their positions. It can use the local position, both the subgroup and lane, or the
        // variable of a loop that the threads divide between them.
        let has_local_position = !self.local_position.is_empty();
        let is_group_distinguished = launch.group_size == 1
            || (has_local_position && self.local_position.iter().all(is_distinguished))
            || (self.subgroup)
                .is_some_and(|vars| is_distinguished(&vars.index) && is_distinguished(&vars.lane))
            || launch.divided_loops.iter().any(is_distinguished);
        let is_grid_distinguished =
            scope == Scope::Group || self.grid_position.iter().all(is_distinguished);
        is_group_distinguished && is_grid_distinguished
    }

    /// Return true if the value of a position or loop variable can be calculated from the values of
    /// [`Term::Digit`]s in `terms`.
    fn is_determined_by_digits(&self, var: VarId, terms: &[Term], launch: &Launch) -> bool {
        let mut digits: Vec<Digit> = (terms.iter())
            .filter_map(|term| match term {
                Term::Digit(expr) => Some(self.digit(*expr, launch)),
                _ => None,
            })
            .filter(|digit| digit.var == var)
            .collect();
        digits.sort_by_key(|digit| (digit.divisor, digit.size));

        // If two values of the variable have the same digits so far, their difference is a multiple
        // of `range`. The next digit extends this if it starts where they end, because its quotients
        // then differ by exactly the number of multiples. Offsets don't change these differences.
        let mut range = 1;
        for digit in digits {
            if digit.divisor == range {
                range = range.saturating_mul(digit.size);
            }
        }
        range >= u64::from(launch.index_counts[var.0])
    }

    /// Return the part of a position or loop variable that an expression contains, which must be a
    /// [`Term::Digit`].
    fn digit(&self, id: ExprId, launch: &Launch) -> Digit {
        let uniform = |id| {
            let value = self.max_value(id, launch);
            u64::from(value.expect("divisor overflows"))
        };
        match self.exprs[id.0] {
            ExprKind::Index(var) => Digit {
                var,
                divisor: 1,
                size: u64::MAX,
            },
            ExprKind::Named(_, x) => self.digit(x, launch),
            ExprKind::Add(x, y) => {
                let is_offset = self.is_uniform(y);
                self.digit(if is_offset { x } else { y }, launch)
            }
            ExprKind::DivInteger(x, divisor) => {
                let digit = self.digit(x, launch);
                Digit {
                    divisor: digit.divisor.saturating_mul(uniform(divisor)),
                    ..digit
                }
            }
            ExprKind::RemInteger(x, size) => Digit {
                size: uniform(size),
                ..self.digit(x, launch)
            },
            _ => unreachable!("expression is not part of a variable"),
        }
    }

    /// Return the [terms](Self::find_terms) whose values can be calculated from the value of a linear
    /// expression.
    ///
    /// Other terms don't affect the value. Returns `None` if different values of the terms may have
    /// the same result.
    fn find_determined_terms(
        &self,
        id: ExprId,
        scope: Scope,
        launch: &Launch,
    ) -> Option<Vec<Term>> {
        let mut terms = Vec::new();
        self.find_terms(id, launch, &mut terms);

        let offset = self.eval_terms(id, launch, &|_| 0);
        let mut determined = Vec::new();

        // The group's position is the same in all threads that can use a shared array.
        let is_constant = |var| scope == Scope::Group && self.grid_position.contains(&var);

        // Stride and largest value of each term.
        let mut dims = Vec::new();
        for term in terms {
            let max = match term {
                Term::Var(var) if is_constant(var) => continue,
                Term::Digit(expr) if is_constant(self.digit(expr, launch).var) => continue,
                Term::Var(var) => launch.index_counts[var.0] - 1,
                Term::Bounded(expr) | Term::Digit(expr) => {
                    let max = self.max_value(expr, launch);
                    max.expect("part of expression overflows")
                }
            };
            if max > 0 {
                let stride =
                    self.eval_terms(id, launch, &|other| u32::from(other == term)) - offset;
                if stride == 0 {
                    continue;
                }
                dims.push((stride, max));
            }
            match term {
                Term::Var(_) | Term::Digit(_) => determined.push(term),
                Term::Bounded(expr) => {
                    determined.extend(self.find_determined_terms(expr, scope, launch)?);
                }
            }
        }
        dims.sort();

        // Largest distance from the offset using the dimensions visited so far. This is part of the
        // largest value, so it can't overflow.
        let mut max_distance = 0;
        let are_distinct = dims.into_iter().all(|(stride, max)| {
            let is_distinct = stride > max_distance;
            max_distance += stride * max;
            is_distinct
        });
        are_distinct.then_some(determined)
    }

    /// Find the values that an integer expression is calculated from, treating operands which are
    /// limited by a condition as a single value.
    fn find_terms(&self, id: ExprId, launch: &Launch, terms: &mut Vec<Term>) {
        match self.exprs[id.0] {
            ExprKind::Index(var) => {
                if !terms.contains(&Term::Var(var)) {
                    terms.push(Term::Var(var));
                }
            }
            ExprKind::Named(_, x) => self.find_operand_terms(x, launch, terms),
            ExprKind::Add(x, y) | ExprKind::Mul(x, y) => {
                self.find_operand_terms(x, launch, terms);
                self.find_operand_terms(y, launch, terms);
            }
            _ if self.is_varying_quotient(id) && !terms.contains(&Term::Digit(id)) => {
                terms.push(Term::Digit(id));
            }
            _ => {}
        }
    }

    fn find_operand_terms(&self, id: ExprId, launch: &Launch, terms: &mut Vec<Term>) {
        if !launch.is_bounded(id) {
            self.find_terms(id, launch, terms);
        } else if !terms.contains(&Term::Bounded(id)) {
            terms.push(Term::Bounded(id));
        }
    }

    /// Return the value of an integer expression, given the values of its [terms](Self::find_terms).
    ///
    /// Panics if it overflows.
    fn eval_terms(&self, id: ExprId, launch: &Launch, values: &dyn Fn(Term) -> u32) -> u32 {
        if self.is_varying_quotient(id) {
            return values(Term::Digit(id));
        }
        let value = self.eval(id, launch, &|var| values(Term::Var(var)), &|operand| {
            Some(if launch.is_bounded(operand) {
                values(Term::Bounded(operand))
            } else {
                self.eval_terms(operand, launch, values)
            })
        });
        value.expect("expression overflows")
    }

    /// Return true if an expression is a quotient or remainder which can be different in each thread.
    fn is_varying_quotient(&self, id: ExprId) -> bool {
        let expr = &self.exprs[id.0];
        matches!(expr, ExprKind::DivInteger(..) | ExprKind::RemInteger(..)) && !self.is_uniform(id)
    }

    /// Return true if an integer expression is a position or loop variable, optionally with an
    /// offset, or the result of dividing one.
    fn is_divided_var(&self, id: ExprId) -> bool {
        match self.exprs[id.0] {
            ExprKind::Named(_, x) | ExprKind::DivInteger(x, _) => self.is_divided_var(x),
            _ => self.is_offset_var(id),
        }
    }

    /// Return true if an integer expression is a position or loop variable, optionally with an
    /// offset.
    fn is_offset_var(&self, id: ExprId) -> bool {
        match self.exprs[id.0] {
            ExprKind::Index(_) => true,
            ExprKind::Named(_, x) => self.is_offset_var(x),
            ExprKind::Add(x, y) => {
                (self.is_uniform(y) && self.is_offset_var(x))
                    || (self.is_uniform(x) && self.is_offset_var(y))
            }
            _ => false,
        }
    }

    /// Return true if an integer expression is a sum of terms multiplied by strides, and an offset.
    ///
    /// Each term is a position or loop variable, or part of one. Parts have the form
    /// `(var + offset) / divisor % size`.
    pub(crate) fn is_linear(&self, id: ExprId) -> bool {
        match self.exprs[id.0] {
            ExprKind::Index(_)
            | ExprKind::GroupSize
            | ExprKind::Param(_)
            | ExprKind::Integer(_) => true,
            ExprKind::Named(_, x) => self.is_linear(x),
            ExprKind::Add(x, y) => self.is_linear(x) && self.is_linear(y),
            ExprKind::Mul(x, y) => {
                (self.is_uniform(x) && self.is_linear(y))
                    || (self.is_linear(x) && self.is_uniform(y))
            }
            ExprKind::DivInteger(x, _) | ExprKind::RemInteger(x, _) => {
                self.is_uniform(id) || self.is_divided_var(x)
            }
            ExprKind::Constant(_)
            | ExprKind::Var(..)
            | ExprKind::Sub(..)
            | ExprKind::Div(..)
            | ExprKind::AddSigned(..)
            | ExprKind::SubSigned(..)
            | ExprKind::ClampIndex { .. }
            | ExprKind::Function(..)
            | ExprKind::BinaryFunction(..)
            | ExprKind::MulAdd(..)
            | ExprKind::And(..)
            | ExprKind::Or(..)
            | ExprKind::Not(_)
            | ExprKind::RoundToSigned(_)
            | ExprKind::FloatParam(_)
            | ExprKind::ToFloat(_)
            | ExprKind::SignedInteger(_)
            | ExprKind::ToSigned(_)
            | ExprKind::Compare(..)
            | ExprKind::CompareValues(..)
            | ExprKind::Select { .. } => false,
        }
    }

    /// Return true if an integer expression has the same value in all threads and iterations of
    /// loops.
    pub(crate) fn is_uniform(&self, id: ExprId) -> bool {
        match self.exprs[id.0] {
            ExprKind::GroupSize | ExprKind::Param(_) | ExprKind::Integer(_) => true,
            ExprKind::Index(_)
            | ExprKind::Constant(_)
            | ExprKind::Var(..)
            | ExprKind::Sub(..)
            | ExprKind::Div(..)
            | ExprKind::AddSigned(..)
            | ExprKind::SubSigned(..)
            | ExprKind::ClampIndex { .. }
            | ExprKind::Function(..)
            | ExprKind::BinaryFunction(..)
            | ExprKind::MulAdd(..)
            | ExprKind::And(..)
            | ExprKind::Or(..)
            | ExprKind::Not(_)
            | ExprKind::RoundToSigned(_)
            | ExprKind::FloatParam(_)
            | ExprKind::ToFloat(_)
            | ExprKind::SignedInteger(_)
            | ExprKind::ToSigned(_)
            | ExprKind::Compare(..)
            | ExprKind::CompareValues(..)
            | ExprKind::Select { .. } => false,
            ExprKind::Named(_, x) => self.is_uniform(x),
            ExprKind::Add(x, y)
            | ExprKind::Mul(x, y)
            | ExprKind::DivInteger(x, y)
            | ExprKind::RemInteger(x, y) => self.is_uniform(x) && self.is_uniform(y),
        }
    }

    /// Return true if an integer or condition is known to have the same value in all threads of a
    /// group.
    pub(crate) fn is_group_uniform(&self, id: ExprId) -> bool {
        match self.exprs[id.0] {
            ExprKind::GroupSize | ExprKind::Param(_) | ExprKind::Integer(_) => true,
            ExprKind::Index(var) => {
                let is_group_position =
                    self.grid_kind == Some(GridKind::Groups) && self.grid_position.contains(&var);
                is_group_position
                    || self.subgroup.is_some_and(|vars| vars.count == var)
                    || self.group_uniform_vars.contains(&var)
            }
            ExprKind::Named(_, x) => self.is_group_uniform(x),
            ExprKind::Add(x, y)
            | ExprKind::Mul(x, y)
            | ExprKind::DivInteger(x, y)
            | ExprKind::RemInteger(x, y)
            | ExprKind::Compare(_, x, y) => self.is_group_uniform(x) && self.is_group_uniform(y),
            // This isn't tracked for floats.
            ExprKind::Constant(_)
            | ExprKind::Var(..)
            | ExprKind::Sub(..)
            | ExprKind::Div(..)
            | ExprKind::AddSigned(..)
            | ExprKind::SubSigned(..)
            | ExprKind::ClampIndex { .. }
            | ExprKind::Function(..)
            | ExprKind::BinaryFunction(..)
            | ExprKind::MulAdd(..)
            | ExprKind::And(..)
            | ExprKind::Or(..)
            | ExprKind::Not(_)
            | ExprKind::RoundToSigned(_)
            | ExprKind::FloatParam(_)
            | ExprKind::ToFloat(_)
            | ExprKind::SignedInteger(_)
            | ExprKind::ToSigned(_)
            | ExprKind::CompareValues(..)
            | ExprKind::Select { .. } => false,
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

    /// Panic if the group has several dimensions and the kernel uses something which doesn't support
    /// them, or if it requires a size with a different number of dimensions.
    pub(crate) fn check_group_dims(&self) {
        let needs_one_dim =
            self.uses_group_size || self.subgroup.is_some() || !self.subgroup_ops.is_empty();
        assert!(
            self.local_position.len() <= 1 || !needs_one_dim,
            "groups must have one dimension to use subgroups or the group size"
        );
        if let Some(size) = &self.required_group_size {
            assert!(
                self.local_position.is_empty() || self.local_position.len() == size.len(),
                "required group size and local position have different numbers of dimensions"
            );
        }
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
            "{operations} can't be used inside loops or conditions which depend on the thread"
        );
    }

    /// Record that a shared array is loaded.
    ///
    /// `is_next_iteration` is true if this is for the next iteration of a loop that was recorded.
    ///
    /// Panics if a barrier is needed first.
    pub(crate) fn load_shared(&mut self, id: SharedId, is_next_iteration: bool) {
        let array = &mut self.shared_arrays[id.0];
        check_barrier(array, array.usage.stores.is_empty(), is_next_iteration);
        array.usage.is_loaded = true;
    }

    /// Record that a shared array is stored by the statement with a given ID. See
    /// [`load_shared`](Self::load_shared).
    pub(crate) fn store_shared(&mut self, id: SharedId, store: usize, is_next_iteration: bool) {
        let array = &mut self.shared_arrays[id.0];
        // Launches are checked for conflicts between different iterations of the same statement.
        let is_allowed =
            !array.usage.is_loaded && array.usage.stores.iter().all(|other| *other == store);
        check_barrier(array, is_allowed, is_next_iteration);
        if array.usage.stores.is_empty() {
            array.usage.stores.push(store);
        }
    }

    /// Record that there is a barrier, so that shared arrays can be used in a different way.
    pub(crate) fn clear_shared_usage(&mut self) {
        for array in &mut self.shared_arrays {
            array.usage = SharedUsage::default();
        }
    }

    /// Return how each shared array may have been used since the last barrier.
    pub(crate) fn shared_usage(&self) -> Vec<SharedUsage> {
        (self.shared_arrays.iter())
            .map(|array| array.usage.clone())
            .collect()
    }

    /// Record that shared arrays may have been used in a different way, if a block didn't run.
    pub(crate) fn add_shared_usage(&mut self, usage: Vec<SharedUsage>) {
        for (array, usage) in self.shared_arrays.iter_mut().zip(usage) {
            array.usage.is_loaded |= usage.is_loaded;
            for store in usage.stores {
                if !array.usage.stores.contains(&store) {
                    array.usage.stores.push(store);
                }
            }
        }
    }

    /// Record that the body of a loop runs again.
    ///
    /// Panics if a barrier is needed between uses of a shared array in different iterations.
    pub(crate) fn check_next_iteration(&mut self, body: &[Stmt]) {
        for stmt in body {
            match stmt {
                Stmt::Let {
                    value: Source::Shared { array, .. },
                    ..
                } => self.load_shared(*array, true),
                Stmt::StoreShared { id, array, .. } => self.store_shared(*array, *id, true),
                Stmt::Barrier => self.clear_shared_usage(),
                Stmt::If { body, .. } => {
                    let usage = self.shared_usage();
                    self.check_next_iteration(body);
                    self.add_shared_usage(usage);
                }
                Stmt::For { body, .. } => {
                    let usage = self.shared_usage();
                    self.check_next_iteration(body);
                    // Iterations of this loop were compared with each other when it was recorded.
                    self.add_shared_usage(usage);
                }
                Stmt::Let { .. }
                | Stmt::LetInteger { .. }
                | Stmt::LetElement { .. }
                | Stmt::Var { .. }
                | Stmt::Assign { .. }
                | Stmt::Update { .. }
                | Stmt::Store { .. }
                | Stmt::Array(_)
                | Stmt::StoreArray { .. }
                | Stmt::AddAssignArray { .. }
                | Stmt::Shared(_) => {}
            }
        }
    }

    /// Add a field to the struct that contains the parameters. See [`Builder::add_param_field`].
    ///
    /// Panics if `name` is not an identifier, or if this is an array with no elements.
    pub(crate) fn add_param_field(&mut self, name: &str, ty: ParamType, len: Option<usize>) {
        check_identifier(name);
        match len {
            Some(len) => {
                assert!(len > 0, "parameter \"{name}\" has no elements");
                (self.params).extend((0..len).map(|i| format!("{name}[{i}]")));
            }
            None => self.params.push(name.to_string()),
        }
        self.param_fields.push(ParamField {
            name: name.to_string(),
            ty,
            len,
        });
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

    /// Return true if a variable is declared by [`Stmt::Var`].
    pub(crate) fn is_mutable(&self, var: VarId) -> bool {
        self.mutable_vars.contains(&var)
    }

    /// Add a variable without checking its name or adding it to the current scope.
    pub(crate) fn add_var(&mut self, name: String) -> VarId {
        self.vars.push(name);
        VarId(self.vars.len() - 1)
    }

    /// Panic if a name is already used or is not an identifier.
    fn check_unused(&self, name: &str) {
        check_identifier(name);
        assert!(!self.is_used(name), "name \"{name}\" is already used");
    }

    fn is_used(&self, name: &str) -> bool {
        let mut locals = self.scope.iter().map(|var| &self.vars[var.0]);
        self.names.iter().any(|other| other == name) || locals.any(|other| other == name)
    }

    /// Return a name which is not used, by adding a number to `name` if needed.
    pub(crate) fn unique_name(&self, name: &str) -> String {
        let numbered = (2..).map(|i| format!("{name}{i}"));
        (std::iter::once(name.to_string()).chain(numbered))
            .find(|name| !self.is_used(name))
            .expect("should find an unused name")
    }

    /// Panic if a variable was declared in a block which has ended.
    pub(crate) fn check_var_scope(&self, var: VarId) {
        let is_argument = self.grid_position.contains(&var)
            || self.local_position.contains(&var)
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
            ExprKind::Index(var) | ExprKind::Named(var, _) | ExprKind::Var(var, _) => {
                self.check_var_scope(var)
            }
            ExprKind::GroupSize
            | ExprKind::Param(_)
            | ExprKind::FloatParam(_)
            | ExprKind::Constant(_)
            | ExprKind::Integer(_)
            | ExprKind::SignedInteger(_) => {}
            ExprKind::Add(x, y)
            | ExprKind::Sub(x, y)
            | ExprKind::Mul(x, y)
            | ExprKind::Div(x, y)
            | ExprKind::DivInteger(x, y)
            | ExprKind::RemInteger(x, y)
            | ExprKind::AddSigned(x, y)
            | ExprKind::SubSigned(x, y)
            | ExprKind::Compare(_, x, y)
            | ExprKind::CompareValues(_, x, y)
            | ExprKind::BinaryFunction(_, x, y)
            | ExprKind::And(x, y)
            | ExprKind::Or(x, y) => {
                self.check_expr_scope(x);
                self.check_expr_scope(y);
            }
            ExprKind::ClampIndex { value, size } => {
                self.check_expr_scope(value);
                self.check_expr_scope(size);
            }
            ExprKind::Function(_, x)
            | ExprKind::ToFloat(x)
            | ExprKind::ToSigned(x)
            | ExprKind::RoundToSigned(x)
            | ExprKind::Not(x) => self.check_expr_scope(x),
            ExprKind::MulAdd(x, y, z)
            | ExprKind::Select {
                condition: x,
                if_true: y,
                if_false: z,
            } => {
                for id in [x, y, z] {
                    self.check_expr_scope(id);
                }
            }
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

    /// Largest values of expressions which are limited by conditions containing the current
    /// statement.
    ///
    /// This doesn't contain expressions which are the same in all threads, as their values are
    /// known. They can be part of a stride, instead of a value which distinguishes threads.
    bounds: Vec<(ExprId, u32)>,
}

impl Launch<'_> {
    /// Return true if the value of an expression is limited by a condition.
    fn is_bounded(&self, id: ExprId) -> bool {
        self.bounds.iter().any(|(expr, _)| *expr == id)
    }
}

/// A value that an integer expression is calculated from.
#[derive(Copy, Clone, Debug, PartialEq)]
enum Term {
    /// A position or loop variable.
    Var(VarId),

    /// An expression which is limited by a condition.
    Bounded(ExprId),

    /// Part of a position or loop variable. See [`Digit`].
    Digit(ExprId),
}

/// Part of the value of a position or loop variable, which is `(var + offset) / divisor % size`. The
/// offset doesn't affect whether several parts determine the variable.
///
/// Together, several of these can determine the variable. For example `x % 4`, `x / 4 % 3` and
/// `x / 12` are like the digits of a number.
struct Digit {
    var: VarId,
    divisor: u64,

    /// Number of different values, or `u64::MAX` if there is no limit.
    size: u64,
}

/// Panic if a shared array can't be used because there is no barrier.
fn check_barrier(array: &SharedArray, is_allowed: bool, is_next_iteration: bool) {
    let when = if is_next_iteration {
        "in the next iteration of a loop"
    } else {
        "again"
    };
    assert!(
        is_allowed,
        "shared array \"{}\" needs a barrier before it is used {when}",
        array.name
    );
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
        let input = k.named_input("input");
        let output = k.output();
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
            let input = k.named_input("input");
            let output = k.output();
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
            let input = k.named_input("input");
            let output = k.output();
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
            let input = k.named_input("input");
            let output = k.output();
            let [row] = k.thread_position(["row"]);
            let sum = k.var("sum", 0.0);
            k.for_("col", row, |col| {
                sum.add_assign(k.let_("x", input.load(col)));
            });
            output.store(row, k.let_("total", sum.get()));
        }

        // Each thread stores several elements.
        fn store_blocks(k: Builder) {
            let output = k.output();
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
            let input = k.named_input("input");
            let output = k.output();
            let [cols, out_stride] = ["cols", "out_stride"].map(|name| k.param(name));
            let [row] = k.group_position(["row"]);
            let [local] = k.local_position(["local"]);
            k.for_step("col", local, cols, k.group_size(), |col| {
                let x = k.let_("x", input.load(row * cols + col));
                output.store(row * cols + col * out_stride, x * x);
            });
        }

        // Each thread stores one element.
        fn store_local(k: Builder) {
            let output = k.output();
            let stride = k.param("stride");
            let [group] = k.group_position(["group"]);
            let [local] = k.local_position(["local"]);
            let value = k.var("value", 1.0);
            let x = k.let_("x", value.get());
            output.store(group * k.group_size() + local * stride, x);
        }

        // All threads in a group store to the same element.
        fn store_group(k: Builder) {
            let output = k.output();
            let [group] = k.group_position(["group"]);
            let value = k.var("value", 1.0);
            output.store(group, k.let_("x", value.get()));
        }

        // Threads in a group use the same values.
        fn overlapping_loop(k: Builder) {
            let output = k.output();
            let [start, end, step] = ["start", "end", "step"].map(|name| k.param(name));
            k.local_position(["local"]);
            let value = k.var("value", 1.0);
            k.for_step("i", start, end, step, |i| {
                let x = k.let_("x", value.get());
                output.store(i, x);
            });
        }

        let groups = |count, size: &'static [u32]| Grid::Groups {
            count,
            size,
            min_subgroup_size: 32,
        };
        let overlap = Err("threads may store to the same element of buffer \"output\"");
        let cases = [
            Case {
                kernel: square_rows,
                grid: groups(&[3], &[4]),
                params: &[10, 1],
                buffer_lens: &[30, 30],
                expected: Ok(()),
            },
            // There are more threads than columns.
            Case {
                kernel: square_rows,
                grid: groups(&[3], &[32]),
                params: &[10, 1],
                buffer_lens: &[30, 30],
                expected: Ok(()),
            },
            Case {
                kernel: square_rows,
                grid: groups(&[3], &[32]),
                params: &[1, 0],
                buffer_lens: &[3, 3],
                expected: Ok(()),
            },
            Case {
                kernel: square_rows,
                grid: groups(&[3], &[4]),
                params: &[10, 1],
                buffer_lens: &[29, 30],
                expected: Err("index 29 is out of bounds for buffer \"input\" with length 29"),
            },
            // Each group stores a row to one element.
            Case {
                kernel: square_rows,
                grid: groups(&[3], &[4]),
                params: &[10, 0],
                buffer_lens: &[30, 30],
                expected: overlap,
            },
            // Only one thread stores to each element.
            Case {
                kernel: square_rows,
                grid: groups(&[3], &[1]),
                params: &[10, 0],
                buffer_lens: &[30, 30],
                expected: Ok(()),
            },
            // Rows of the output overlap.
            Case {
                kernel: square_rows,
                grid: groups(&[3], &[4]),
                params: &[10, 2],
                buffer_lens: &[30, 40],
                expected: overlap,
            },
            // Adding the group size to the column would overflow.
            Case {
                kernel: square_rows,
                grid: groups(&[1], &[4]),
                params: &[u32::MAX - 2, 1],
                buffer_lens: &[30, 30],
                expected: Err("end is too large for loop \"col\""),
            },
            Case {
                kernel: square_rows,
                grid: groups(&[3], &[0]),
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
                grid: groups(&[3], &[4]),
                params: &[1],
                buffer_lens: &[12],
                expected: Ok(()),
            },
            Case {
                kernel: store_local,
                grid: groups(&[3], &[4]),
                params: &[1],
                buffer_lens: &[11],
                expected: Err("index 11 is out of bounds for buffer \"output\" with length 11"),
            },
            Case {
                kernel: store_local,
                grid: groups(&[3], &[4]),
                params: &[0],
                buffer_lens: &[12],
                expected: overlap,
            },
            Case {
                kernel: store_group,
                grid: groups(&[3], &[4]),
                params: &[],
                buffer_lens: &[3],
                expected: overlap,
            },
            Case {
                kernel: store_group,
                grid: groups(&[3], &[1]),
                params: &[],
                buffer_lens: &[3],
                expected: Ok(()),
            },
            Case {
                kernel: overlapping_loop,
                grid: groups(&[], &[4]),
                params: &[0, 8, 4],
                buffer_lens: &[8],
                expected: overlap,
            },
            Case {
                kernel: overlapping_loop,
                grid: groups(&[], &[1]),
                params: &[0, 8, 4],
                buffer_lens: &[8],
                expected: Ok(()),
            },
            Case {
                kernel: overlapping_loop,
                grid: groups(&[], &[1]),
                params: &[0, 8, 0],
                buffer_lens: &[8],
                expected: Err("step is zero for loop \"i\""),
            },
            Case {
                kernel: |_| {},
                grid: groups(&[], &[1]),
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
            let [local] = k.local_position(["local"]);
            k.shared_array("array", 64).store(local, one(k));
        }

        // The offset is the same for all threads in a group.
        fn store_group_offset(k: Builder) {
            let [group] = k.group_position(["group"]);
            let [local] = k.local_position(["local"]);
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
            let [local] = k.local_position(["local"]);
            let array = k.shared_array("array", 64);
            let one = one(k);
            let zero = k.param("zero");
            k.if_(local.equals(0), || array.store(zero, one));
            k.barrier();
            array.store(zero, one);
        }

        // One thread in each group stores.
        fn store_output(k: Builder) {
            let output = k.output();
            let [group] = k.group_position(["group"]);
            let [local] = k.local_position(["local"]);
            let one = one(k);
            k.if_(local.equals(0), || output.store(group, one));
        }

        // The condition can be true for several threads.
        fn store_output_sum_condition(k: Builder) {
            let output = k.output();
            let [group] = k.group_position(["group"]);
            let [local] = k.local_position(["local"]);
            let one = one(k);
            k.if_((group * local).equals(0), || output.store(group, one));
        }

        fn load_subgroups(k: Builder) {
            k.group_position(["group"]);
            let subgroup = k.subgroup(SUBGROUP);
            let array = k.shared_array::<f32>("array", 4);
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
                size: &[size],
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
        expected = "barriers can't be used inside loops or conditions which depend on the thread"
    )]
    fn test_barrier_in_condition() {
        Kernel::record("barrier_in_condition", |k| {
            let [local] = k.local_position(["local"]);
            k.if_(local.equals(0), || k.barrier());
        });
    }

    #[test]
    #[should_panic(
        expected = "barriers can't be used inside loops or conditions which depend on the thread"
    )]
    fn test_barrier_in_float_condition() {
        Kernel::record("barrier_in_float_condition", |k| {
            k.local_position(["local"]);
            let x = k.let_("x", k.var("value", 1.0).get());
            k.if_(x.greater_than(0.0), || k.barrier());
        });
    }

    #[test]
    #[should_panic(
        expected = "subgroup reductions can't be used inside loops or conditions which depend on the thread"
    )]
    fn test_subgroup_sum_in_loop() {
        Kernel::record("subgroup_sum_in_loop", |k| {
            let [local] = k.local_position(["local"]);
            let x = k.let_("x", k.var("value", 1.0).get());
            k.for_("i", local, |_| {
                k.let_("sum", k.subgroup_sum(x));
            });
        });
    }

    #[test]
    fn test_check_conditions() {
        struct Case {
            kernel: fn(Builder),
            grid: &'static [u32],
            params: &'static [u32],
            len: usize,
            expected: Result<(), &'static str>,
        }

        // Each group stores a tile with 4x4 elements. Tiles can extend past the end of the matrix.
        fn tiles(k: Builder) {
            let output = k.output();
            let [rows, cols] = ["rows", "cols"].map(|name| k.param(name));
            let [tile_col, tile_row] = k.group_position(["tile_col", "tile_row"]);
            let [x, y] = k.local_position(["x", "y"]);
            let row = k.let_("row", tile_row * 4 + y);
            let col = k.let_("col", tile_col * 4 + x);
            k.if_(row.less_than(rows), || {
                k.if_(col.less_than(cols), || output.store(row * cols + col, 1.0));
            });
        }

        // The condition on columns is missing, so threads store to the next row.
        fn unlimited_cols(k: Builder) {
            let output = k.output();
            let [rows, cols] = ["rows", "cols"].map(|name| k.param(name));
            let [tile_row] = k.group_position(["tile_row"]);
            let [x, y] = k.local_position(["x", "y"]);
            let row = tile_row * 4 + y;
            k.if_(row.less_than(rows), || output.store(row * cols + x, 1.0));
        }

        // Tiles overlap.
        fn overlapping_tiles(k: Builder) {
            let output = k.output();
            let n = k.param("n");
            let [tile] = k.group_position(["tile"]);
            let [x, y] = k.local_position(["x", "y"]);
            let i = tile * 15 + (y * 4 + x);
            k.if_(i.less_than(n), || output.store(i, 1.0));
        }

        // The limit doesn't apply after the condition.
        fn use_after_condition(k: Builder) {
            let input = k.named_input("input");
            let n = k.param("n");
            let [x, _] = k.local_position(["x", "y"]);
            k.if_(x.less_than(n), || {
                k.let_("v", input.load(x));
            });
            k.let_("v", input.load(x));
        }

        let overlap = Err("threads may store to the same element of buffer \"output\"");
        let cases = [
            Case {
                kernel: tiles,
                grid: &[3, 2],
                params: &[6, 10],
                len: 60,
                expected: Ok(()),
            },
            Case {
                kernel: tiles,
                grid: &[3, 2],
                params: &[6, 10],
                len: 59,
                expected: Err("index 59 is out of bounds for buffer \"output\" with length 59"),
            },
            // The matrix has one column or is empty.
            Case {
                kernel: tiles,
                grid: &[1, 2],
                params: &[6, 1],
                len: 6,
                expected: Ok(()),
            },
            Case {
                kernel: tiles,
                grid: &[3, 2],
                params: &[6, 0],
                len: 0,
                expected: Ok(()),
            },
            Case {
                kernel: unlimited_cols,
                grid: &[2],
                params: &[6, 4],
                len: 24,
                expected: Ok(()),
            },
            Case {
                kernel: unlimited_cols,
                grid: &[2],
                params: &[6, 3],
                len: 24,
                expected: overlap,
            },
            Case {
                kernel: overlapping_tiles,
                grid: &[3],
                params: &[40],
                len: 40,
                expected: overlap,
            },
            Case {
                kernel: use_after_condition,
                grid: &[],
                params: &[2],
                len: 2,
                expected: Err("index 3 is out of bounds for buffer \"input\" with length 2"),
            },
            // A row that overflows could be less than the number of rows.
            Case {
                kernel: tiles,
                grid: &[1, 1 << 30],
                params: &[6, 10],
                len: 60,
                expected: Ok(()),
            },
            Case {
                kernel: tiles,
                grid: &[1, (1 << 30) + 1],
                params: &[6, 10],
                len: 60,
                expected: Err("index for buffer \"output\" overflows"),
            },
        ];
        for (i, case) in cases.into_iter().enumerate() {
            let kernel = Kernel::record("test", case.kernel);
            let grid = Grid::Groups {
                count: case.grid,
                size: &[4, 4],
                min_subgroup_size: 32,
            };
            let result = kernel.check_launch(grid, case.params, &[case.len]);
            let expected = case.expected.map_err(|err| err.to_string());
            assert_eq!(result, expected, "case {i}");
        }
    }

    #[test]
    fn test_required_group_size() {
        let kernel = Kernel::record("required_group_size", |k| {
            k.require_group_size([4, 2]);
            k.local_position(["x", "y"]);
        });
        let check = |size| {
            let grid = Grid::Groups {
                count: &[],
                size,
                min_subgroup_size: 32,
            };
            kernel.check_launch(grid, &[], &[])
        };
        assert_eq!(check(&[4, 2]), Ok(()));
        let expected = "group size is [2, 4] but the kernel requires [4, 2]";
        assert_eq!(check(&[2, 4]), Err(expected.to_string()));
    }

    #[test]
    #[should_panic(
        expected = "required group size and local position have different numbers of dimensions"
    )]
    fn test_required_group_size_dims() {
        Kernel::record("required_group_size_dims", |k| {
            k.local_position(["x", "y"]);
            k.require_group_size([64]);
        });
    }

    #[test]
    #[should_panic(expected = "variable \"j\" is used outside of the block that declares it")]
    fn test_named_integer_scope() {
        Kernel::record("named_integer_scope", |k| {
            let input = k.named_input("input");
            let n = k.param("n");
            let mut last = None;
            k.for_("i", n, |i| last = Some(k.let_("j", i * 2)));
            k.let_("x", input.load(last.unwrap()));
        });
    }

    #[test]
    fn test_check_uniform_condition() {
        // The condition must not affect how the stride `n` is checked.
        let kernel = Kernel::record("uniform_condition", |k| {
            let output = k.output();
            let n = k.param("n");
            let [x] = k.thread_position(["x"]);
            k.if_(n.less_than(5), || {
                k.for_("i", 2, |i| output.store(x + i * n, 1.0));
            });
        });
        let check = |n, len| kernel.check_launch(Grid::Threads(&[4]), &[n], &[len]);
        assert_eq!(check(4, 8), Ok(()));
        let overlap = "threads may store to the same element of buffer \"output\"";
        assert_eq!(check(1, 5), Err(overlap.to_string()));
        // No thread runs the body.
        assert_eq!(check(5, 0), Ok(()));
    }

    #[test]
    fn test_check_division() {
        let kernel = Kernel::record("division", |k| {
            let [a, b, c] = ["a", "b", "c"].map(|name| k.named_input(name));
            let output = k.output();
            let [n, m] = ["n", "m"].map(|name| k.param(name));
            let [x] = k.thread_position(["x"]);
            k.let_("quotient", a.load(x / n));
            k.let_("remainder", b.load(x % n));
            // The exact value is used if it is the same in all threads.
            k.let_("uniform", c.load(m % n));
            output.store(x * (m / n) + m % n, 1.0);
        });
        let check =
            |params: [u32; 2], lens| kernel.check_launch(Grid::Threads(&[10]), &params, lens);
        assert_eq!(check([4, 9], &[3, 4, 2, 20]), Ok(()));
        let too_short = |name, len| {
            Err(format!(
                "index {len} is out of bounds for buffer \"{name}\" with length {len}"
            ))
        };
        assert_eq!(check([4, 9], &[2, 4, 2, 20]), too_short("a", 2));
        assert_eq!(check([4, 9], &[3, 3, 2, 20]), too_short("b", 3));
        assert_eq!(check([4, 9], &[3, 4, 1, 20]), too_short("c", 1));
        assert_eq!(check([4, 9], &[3, 4, 2, 19]), too_short("output", 19));
        // The remainder is limited by the number of threads.
        assert_eq!(check([20, 20], &[1, 10, 1, 10]), Ok(()));
        let zero = Err("divisor is zero".to_string());
        assert_eq!(check([0, 9], &[100, 100, 100, 100]), zero);
    }

    #[test]
    fn test_clamp_index() {
        let kernel = Kernel::record("clamp_index", |k| {
            let indices = k.named_typed_input::<i32>("indices");
            let data = k.named_input("data");
            let output = k.output();
            let [size, stride] = ["size", "stride"].map(|name| k.param(name));
            let [x] = k.thread_position(["x"]);
            let index = k.let_("index", indices.load(x)).clamp_index(size);
            output.store(x, k.let_("element", data.load(index * stride + 2)));
        });
        let check = |params: [u32; 2], data_len| {
            kernel.check_launch(Grid::Threads(&[10]), &params, &[10, data_len, 10])
        };
        // The limit doesn't depend on the number of threads.
        assert_eq!(check([4, 5], 18), Ok(()));
        let expected = "index 17 is out of bounds for buffer \"data\" with length 17";
        assert_eq!(check([4, 5], 17), Err(expected.to_string()));
        let expected = "size for clamped index is zero";
        assert_eq!(check([0, 5], 18), Err(expected.to_string()));
    }

    #[test]
    #[should_panic(expected = "size for clamped index can be different in each thread")]
    fn test_varying_clamp_size() {
        Kernel::record("varying_clamp_size", |k| {
            let [x] = k.thread_position(["x"]);
            x.to_i32().clamp_index(x);
        });
    }

    #[test]
    #[should_panic(expected = "index for storing to \"output\" is not linear")]
    fn test_store_clamped_index() {
        Kernel::record("store_clamped_index", |k| {
            let output = k.output();
            let [x] = k.thread_position(["x"]);
            output.store(x.to_i32().clamp_index(100), 1.0);
        });
    }

    #[test]
    #[should_panic(expected = "barriers")]
    fn test_barrier_in_clamped_condition() {
        Kernel::record("barrier_in_clamped_condition", |k| {
            let [group] = k.group_position(["group"]);
            let index = group.to_i32().clamp_index(4);
            k.if_(index.less_than(2), || k.barrier());
        });
    }

    #[test]
    #[should_panic(expected = "divisor can be different in each thread")]
    fn test_varying_divisor() {
        Kernel::record("varying_divisor", |k| {
            let n = k.param("n");
            let [x] = k.thread_position(["x"]);
            let _ = n / x;
        });
    }

    #[test]
    #[should_panic(expected = "index for storing to \"output\" is not linear")]
    fn test_store_divided_remainder() {
        Kernel::record("store_divided_remainder", |k| {
            let output = k.output();
            let [x] = k.thread_position(["x"]);
            output.store(x % 4 / 2, 1.0);
        });
    }

    #[test]
    fn test_store_parts_of_position() {
        // Store to a 3D tensor with gaps, using threads with one dimension.
        let kernel = Kernel::record("store_parts", |k| {
            let output = k.output();
            let [width, height, divisor] = ["width", "height", "divisor"].map(|name| k.param(name));
            let strides = ["x_stride", "y_stride", "z_stride"].map(|name| k.param(name));
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x", i % width);
            let row = k.let_("row", i / divisor);
            let y = k.let_("y", row % height);
            let z = k.let_("z", row / height);
            output.store(x * strides[0] + y * strides[1] + z * strides[2], 1.0);
        });
        let check = |n: u32, params: [u32; 6]| {
            kernel
                .check_launch(Grid::Threads(&[n]), &params, &[10_000])
                .is_ok()
        };
        assert!(check(24, [3, 4, 3, 1, 5, 20]));
        // The order of the strides doesn't matter.
        assert!(check(24, [3, 4, 3, 8, 2, 1]));
        // Different values of `x` and `y`, or `y` and `z`, have the same index.
        assert!(!check(24, [3, 4, 3, 1, 2, 20]));
        assert!(!check(24, [3, 4, 3, 1, 5, 15]));
        // `z` is not used, which is only safe if it is always zero.
        assert!(!check(24, [3, 4, 3, 1, 5, 0]));
        assert!(check(12, [3, 4, 3, 1, 5, 0]));
        // The parts don't determine `i`, as the remainder is smaller than the divisor.
        assert!(!check(24, [2, 4, 3, 1, 5, 20]));
        // They overlap, which is safe but not supported.
        assert!(!check(24, [4, 4, 3, 1, 5, 20]));
        // Dimensions with one element can have any stride.
        assert!(check(8, [1, 4, 1, 0, 3, 12]));
        assert!(check(6, [3, 1, 3, 1, 0, 3]));
    }

    /// Test all combinations of small sizes and offsets, by comparing the indices that threads use.
    #[test]
    fn test_store_parts_of_position_with_offset() {
        let kernel = Kernel::record("store_parts", |k| {
            let output = k.output();
            let [width, divisor, height] = ["width", "divisor", "height"].map(|name| k.param(name));
            let [x_offset, row_offset] = ["x_offset", "row_offset"].map(|name| k.param(name));
            let [i] = k.thread_position(["i"]);
            let x = (i + x_offset) % width;
            let row = k.let_("row", (row_offset + i) / divisor);
            output.store((row / height * height + row % height) * width + x, 1.0);
        });
        let mut n_unsafe = 0;
        for n in 1..=12 {
            for [width, divisor] in (0..16).map(|i| [i / 4 + 1, i % 4 + 1]) {
                for [x_offset, row_offset] in (0..25).map(|i| [i / 5, i % 5]) {
                    for height in 1..=3 {
                        let params = [width, divisor, height, x_offset, row_offset];
                        let result = kernel.check_launch(Grid::Threads(&[n]), &params, &[100]);
                        let mut indices: Vec<u32> = (0..n)
                            .map(|i| (i + row_offset) / divisor * width + (i + x_offset) % width)
                            .collect();
                        indices.sort();
                        let is_safe = indices.is_sorted_by(|x, y| x < y);
                        n_unsafe += u32::from(!is_safe);
                        assert!(is_safe || result.is_err(), "{n} threads, params {params:?}");
                        if width == divisor {
                            assert_eq!(result, Ok(()), "{n} threads, params {params:?}");
                        }
                    }
                }
            }
        }
        assert!(n_unsafe > 1000);
    }

    #[test]
    fn test_check_private_array() {
        let kernel = Kernel::record("private_array", |k| {
            let n = k.param("n");
            let array = k.array("array", 4);
            k.for_("i", n, |i| {
                array.add_assign(i, 1.0);
                k.let_("x", array.load(i));
            });
        });
        let check = |n| kernel.check_launch(Grid::Threads(&[]), &[n], &[]);
        assert_eq!(check(4), Ok(()));
        let expected = "index 4 is out of bounds for buffer \"array\" with length 4";
        assert_eq!(check(5), Err(expected.to_string()));

        let kernel = Kernel::record("store_private_array", |k| k.array("array", 4).store(4, 1.0));
        let result = kernel.check_launch(Grid::Threads(&[]), &[], &[]);
        assert_eq!(result, Err(expected.to_string()));
    }

    /// Test threads which each store a tile of the output, by storing in a loop.
    #[test]
    fn test_check_thread_tiles() {
        fn record(k: Builder, width: u32) {
            let output = k.output();
            let [rows, cols] = ["rows", "cols"].map(|name| k.param(name));
            let [tile_x, tile_y] = k.thread_position(["tile_x", "tile_y"]);
            k.for_("y", 2, |y| {
                k.for_("x", width, |x| {
                    let out_y = k.let_("out_y", tile_y * 2 + y);
                    let out_x = k.let_("out_x", tile_x * 4 + x);
                    k.if_(out_y.less_than(rows), || {
                        k.if_(out_x.less_than(cols), || {
                            output.store(out_y * cols + out_x, 1.0);
                        });
                    });
                });
            });
        }
        let check = |width, len| {
            let kernel = Kernel::record("tiles", |k| record(k, width));
            kernel.check_launch(Grid::Threads(&[3, 3]), &[5, 10], &[len])
        };
        assert_eq!(check(4, 50), Ok(()));
        let expected = "index 49 is out of bounds for buffer \"output\" with length 49";
        assert_eq!(check(4, 49), Err(expected.to_string()));
        // The tiles overlap.
        let expected = "threads may store to the same element of buffer \"output\"";
        assert_eq!(check(5, 50), Err(expected.to_string()));
    }

    #[test]
    fn test_barrier_in_loop() {
        Kernel::record("barrier_in_loop", |k| {
            let n = k.param("n");
            let [local] = k.local_position(["local"]);
            let array = k.shared_array("array", 32);
            k.for_("i", n, |i| {
                // The barrier in the first loop is between the store and load, and the second one
                // is between the load and the store in the next iteration.
                array.store(local, 1.0);
                k.barrier();
                k.for_("j", i + 1, |_| {
                    k.let_("x", array.load(local));
                    k.barrier();
                });
                k.barrier();
            });
        });
    }

    #[test]
    #[should_panic(
        expected = "shared array \"array\" needs a barrier before it is used in the next iteration of a loop"
    )]
    fn test_store_in_next_iteration() {
        Kernel::record("store_in_next_iteration", |k| {
            let n = k.param("n");
            let [local] = k.local_position(["local"]);
            let array = k.shared_array("array", 32);
            k.for_("i", n, |_| {
                array.store(local, 1.0);
                k.barrier();
                k.let_("x", array.load(local));
            });
        });
    }

    #[test]
    #[should_panic(expected = "groups must have one dimension to use subgroups or the group size")]
    fn test_group_size_with_dims() {
        Kernel::record("group_size_with_dims", |k| {
            k.group_size();
            k.local_position(["x", "y"]);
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
            let [local] = k.local_position(["local"]);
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
            let [local] = k.local_position(["local"]);
            let array = k.shared_array("array", 32);
            array.store(local, k.let_("x", k.var("value", 1.0).get()));
            k.let_("y", array.load(local));
        });
    }

    #[test]
    #[should_panic(expected = "shared array \"array\" needs a barrier before it is used again")]
    fn test_store_without_barrier() {
        Kernel::record("store_without_barrier", |k| {
            let [local] = k.local_position(["local"]);
            let array = k.shared_array::<f32>("array", 32);
            let x = k.let_("x", array.load(local));
            array.store(local, x);
        });
    }

    #[test]
    #[should_panic(expected = "kernels can't use both thread positions and groups")]
    fn test_threads_and_groups() {
        Kernel::record("threads_and_groups", |k| {
            k.thread_position(["i"]);
            k.local_position(["local"]);
        });
    }

    #[test]
    #[should_panic(expected = "step for loop \"i\" can be different in each thread")]
    fn test_varying_step() {
        Kernel::record("varying_step", |k| {
            let n = k.param("n");
            let [local] = k.local_position(["local"]);
            k.for_step("i", local, n, local, |_| {});
        });
    }

    #[test]
    #[should_panic(expected = "variable \"x\" is used outside of the block that declares it")]
    fn test_use_after_loop() {
        Kernel::record("use_after_loop", |k| {
            let input = k.named_input("input");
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
            let input = k.named_input("input");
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
            let input = k.named_input("input");
            let output = k.output();
            let [i] = k.thread_position(["i"]);
            let x = k.let_("x", input.load(i));
            output.store(i * i, x);
        });
    }

    #[test]
    #[should_panic(expected = "output \"output\" is already stored")]
    fn test_store_twice() {
        Kernel::record("store_twice", |k| {
            let input = k.named_input("input");
            let output = k.output();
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
            k.named_input("x");
            k.thread_position(["x"]);
        });
    }

    /// Test names which are keywords, or which the generated code uses.
    #[test]
    fn test_reserved_names() {
        let kernel = Kernel::record("vertex", |k| {
            let input = k.named_input("half");
            let output = k.output();
            let [int, params] = ["int", "params"].map(|name| k.param(name));
            let [thread] = k.thread_position(["thread"]);
            let max = k.let_("max", input.load(thread * int + params));
            let array = k.array("float", 2);
            array.store(1, max);
            k.for_("kernel", 2, |kernel| {
                let other = k.let_("kernel_", array.load(kernel));
                output.store(thread * 2 + kernel, other);
            });
        });
        assert_eq!(kernel.name(), "vertex_");
        let body = "
    const float max_ = half_[thread_ * params.int_ + params.params_];
    float float_[2] = {};
    float_[1u] = max_;
    for (uint kernel_ = 0u; kernel_ < 2u; kernel_++) {
        const float kernel__ = float_[kernel_];
        output[thread_ * 2u + kernel_] = kernel__;
    }
}
";
        let metal = kernel.to_metal();
        assert!(metal.contains("kernel void vertex_("), "{metal}");
        assert!(
            metal.contains("    uint int_;\n    uint params_;\n"),
            "{metal}"
        );
        assert!(
            metal.contains("const device float* half_ [[buffer(0)]]"),
            "{metal}"
        );
        assert!(
            metal.contains("uint thread_ [[thread_position_in_grid]]"),
            "{metal}"
        );
        assert!(metal.ends_with(body), "{metal}");
        let cuda = kernel.to_cuda();
        assert!(cuda.ends_with(body), "{cuda}");

        // Errors contain the original name.
        let err = (kernel.check_launch(Grid::Threads(&[2]), &[1, 0], &[1, 4])).unwrap_err();
        assert!(err.contains("buffer \"half\""), "{err}");
    }

    #[test]
    #[should_panic(expected = "\"a b\" is not an identifier")]
    fn test_invalid_name() {
        Kernel::record("invalid", |k| {
            k.named_input("a b");
        });
    }
}
