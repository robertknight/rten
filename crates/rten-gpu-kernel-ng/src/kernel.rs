//! Recorded kernels.

use std::cell::RefCell;

use crate::builder::Builder;
use crate::ir::{Buffer, BufferId, ExprId, ExprKind, GridKind, Source, Steps, Stmt, VarId};
use crate::metal;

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
    /// different loops.
    pub(crate) vars: Vec<String>,

    /// What the grid contains, or `None` if the kernel doesn't use positions or the group size.
    pub(crate) grid_kind: Option<GridKind>,

    /// Variables containing the position of the thread or its group in each dimension of the grid.
    pub(crate) grid_position: Vec<VarId>,

    /// Variable containing the thread's position in its group.
    pub(crate) local_position: Option<VarId>,
    pub(crate) uses_group_size: bool,
    pub(crate) exprs: Vec<ExprKind>,
    pub(crate) body: Vec<Stmt>,

    /// Names which can't be used for anything else in the kernel.
    names: Vec<String>,

    /// Variables declared by statements, which can be used by the code that is being recorded.
    pub(crate) scope: Vec<VarId>,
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
            uses_group_size: false,
            exprs: Vec::new(),
            body: Vec::new(),
            names: metal::RESERVED_NAMES.map(str::to_string).to_vec(),
            scope: Vec::new(),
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

    /// Check that a launch doesn't access elements outside of its buffers, and that threads don't
    /// store to the same element.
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
        let (kind, grid, group_size) = match grid {
            Grid::Threads(count) => (GridKind::Threads, count, 1),
            Grid::Groups { count, size } => (GridKind::Groups, count, size),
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
        self.check_block(&self.body, &mut launch)
    }

    /// Implements [`check_launch`](Self::check_launch) for a list of statements.
    fn check_block(&self, block: &[Stmt], launch: &mut Launch) -> Result<(), String> {
        for stmt in block {
            match stmt {
                Stmt::Let {
                    value: Source::Buffer { buffer, index },
                    ..
                } => self.check_index(*buffer, *index, launch)?,
                Stmt::Store { buffer, index, .. } => {
                    self.check_index(*buffer, *index, launch)?;
                    if !self.has_distinct_indices(*index, launch) {
                        return Err(format!(
                            "threads may store to the same element of buffer \"{}\"",
                            self.buffers[buffer.0].name
                        ));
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
                    value: Source::Var(_),
                    ..
                }
                | Stmt::Var { .. }
                | Stmt::Assign { .. }
                | Stmt::AddAssign { .. } => {}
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

    /// Check that an index is inside a buffer in all threads and iterations of loops.
    fn check_index(&self, buffer: BufferId, index: ExprId, launch: &Launch) -> Result<(), String> {
        let name = &self.buffers[buffer.0].name;
        let len = launch.buffer_lens[buffer.0];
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
            ExprKind::Var(_) => unreachable!("expression is not an integer"),
        }
    }

    /// Return true if a linear index is known to be different in each thread.
    ///
    /// The index must not overflow in any thread.
    fn has_distinct_indices(&self, index: ExprId, launch: &Launch) -> bool {
        let eval = |values: &dyn Fn(VarId) -> u32| {
            let value = self.eval(index, launch, values);
            value.expect("index overflows")
        };
        let offset = eval(&|_| 0);
        let stride = |var| eval(&|other| u32::from(other == var)) - offset;

        // The index must distinguish the threads in a group, even if the kernel doesn't declare the
        // local position. It can use the local position, or the variable of a loop that the threads
        // divide between them. If such a loop has only one value, only one thread stores.
        let uses_local_position = self.local_position.is_some_and(|var| stride(var) > 0);
        let uses_divided_loop = (launch.divided_loops.iter())
            .any(|var| launch.index_counts[var.0] == 1 || stride(*var) > 0);
        if launch.group_size > 1 && !uses_local_position && !uses_divided_loop {
            return false;
        }

        // Stride and largest value of each position and loop variable.
        let mut dims = Vec::new();
        for (i, count) in launch.index_counts.iter().enumerate() {
            let var = VarId(i);
            if *count > 1 {
                let stride = stride(var);
                // Different values of other variables can have the same index, as a thread can store
                // to an element repeatedly.
                if stride > 0 || self.grid_position.contains(&var) {
                    dims.push((stride, count - 1));
                }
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
            ExprKind::Var(_) => false,
        }
    }

    /// Return true if an integer expression has the same value in all threads and iterations of
    /// loops.
    pub(crate) fn is_uniform(&self, id: ExprId) -> bool {
        match self.exprs[id.0] {
            ExprKind::GroupSize | ExprKind::Param(_) => true,
            ExprKind::Index(_) | ExprKind::Var(_) => false,
            ExprKind::Add(x, y) | ExprKind::Mul(x, y) => self.is_uniform(x) && self.is_uniform(y),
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

    /// Add a name that is used in the generated code.
    ///
    /// Panics if it is already used or is not an identifier.
    pub(crate) fn declare(&mut self, name: &str) -> String {
        self.check_unused(name);
        self.names.push(name.to_string());
        name.to_string()
    }

    /// Add a variable which can be used until the end of the current loop.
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

    /// Panic if a variable was declared in a loop which has ended.
    pub(crate) fn check_var_scope(&self, var: VarId) {
        assert!(
            self.scope.contains(&var)
                || self.grid_position.contains(&var)
                || self.local_position == Some(var),
            "variable \"{}\" is used outside of its loop",
            self.vars[var.0]
        );
    }

    /// Panic if an expression uses a variable that was declared in a loop which has ended.
    pub(crate) fn check_expr_scope(&self, id: ExprId) {
        match self.exprs[id.0] {
            ExprKind::Index(var) | ExprKind::Var(var) => self.check_var_scope(var),
            ExprKind::GroupSize | ExprKind::Param(_) => {}
            ExprKind::Add(x, y) | ExprKind::Mul(x, y) => {
                self.check_expr_scope(x);
                self.check_expr_scope(y);
            }
        }
    }
}

/// The arguments of a launch.
struct Launch<'a> {
    params: &'a [u32],
    buffer_lens: &'a [usize],

    group_size: u32,

    /// Number of values that each position and loop variable can have. This is the largest number
    /// for any thread, and is one for other variables.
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
    use crate::Builder;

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

        let groups = |count, size| Grid::Groups { count, size };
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
    #[should_panic(expected = "variable \"x\" is used outside of its loop")]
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
    #[should_panic(expected = "variable \"i\" is used outside of its loop")]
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
    #[should_panic(expected = "variable \"sum\" is used outside of its loop")]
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
