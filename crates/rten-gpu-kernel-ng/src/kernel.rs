//! Recorded kernels.

use std::cell::RefCell;

use crate::builder::Builder;
use crate::ir::{Buffer, BufferId, ExprId, ExprKind, Stmt};
use crate::metal;

/// A recorded kernel.
#[derive(Debug)]
pub struct Kernel {
    pub(crate) name: String,

    /// Buffers in the order they were declared, which is also the order they are bound in.
    pub(crate) buffers: Vec<Buffer>,

    /// Names of parameters in the order they were declared.
    pub(crate) params: Vec<String>,

    /// Names of variables containing the thread's position in each dimension of the grid.
    pub(crate) thread_position: Vec<String>,
    pub(crate) exprs: Vec<ExprKind>,
    pub(crate) body: Vec<Stmt>,

    /// Names which are already used.
    names: Vec<String>,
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
            thread_position: Vec::new(),
            exprs: Vec::new(),
            body: Vec::new(),
            names: metal::RESERVED_NAMES.map(str::to_string).to_vec(),
        };
        kernel.name = kernel.declare(name);
        let kernel = RefCell::new(kernel);
        f(Builder::new(&kernel));
        kernel.into_inner()
    }

    /// Return the source of a Metal library which contains this kernel.
    pub fn to_metal(&self) -> String {
        metal::write_kernel(self)
    }

    /// Check that a launch doesn't access elements outside of its buffers, and that threads don't
    /// store to the same element.
    ///
    /// - `grid` is the number of threads in each dimension of [`Builder::thread_position`]. It is
    ///   empty if the kernel doesn't use this.
    /// - `params` and `buffer_lens` contain the value of each parameter and the number of elements
    ///   in each buffer, in the order that the kernel declares them.
    ///
    /// Some launches are rejected even though their threads store to different elements. Strides
    /// are only supported if each one skips all the elements that smaller strides can reach.
    ///
    /// The caller must check that outputs don't overlap other buffers. An output can be the same
    /// buffer as an input if all loads from the input use the same index as the store.
    pub fn check_launch(
        &self,
        grid: &[u32],
        params: &[u32],
        buffer_lens: &[usize],
    ) -> Result<(), String> {
        for (name, expected, actual) in [
            ("grid dimensions", self.thread_position.len(), grid.len()),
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
        let last_thread: Vec<u32> = grid.iter().map(|size| size - 1).collect();
        for stmt in &self.body {
            let (Stmt::Load { buffer, index, .. } | Stmt::Store { buffer, index, .. }) = stmt;
            let BufferId(buffer) = *buffer;
            let name = &self.buffers[buffer].name;
            let len = buffer_lens[buffer];

            // Operators on integers never decrease if an operand increases, so the last thread has
            // the largest index. If calculating it doesn't overflow, no other thread overflows.
            let max_index = (self.eval(*index, &last_thread, params))
                .ok_or_else(|| format!("index for buffer \"{name}\" overflows"))?;
            if max_index as usize >= len {
                return Err(format!(
                    "index {max_index} is out of bounds for buffer \"{name}\" with length {len}"
                ));
            }
            if let Stmt::Store { .. } = stmt
                && !self.has_distinct_indices(*index, grid, params)
            {
                return Err(format!(
                    "threads may store to the same element of buffer \"{name}\""
                ));
            }
        }
        Ok(())
    }

    /// Return the value of an integer expression in one thread, or `None` if it overflows.
    fn eval(&self, id: ExprId, thread_position: &[u32], params: &[u32]) -> Option<u32> {
        let eval = |id| self.eval(id, thread_position, params);
        match self.exprs[id.0] {
            ExprKind::ThreadPosition(dim) => Some(thread_position[dim]),
            ExprKind::Param(param) => Some(params[param]),
            ExprKind::Add(x, y) => eval(x)?.checked_add(eval(y)?),
            ExprKind::Mul(x, y) => eval(x)?.checked_mul(eval(y)?),
            ExprKind::Var(_) => unreachable!("expression is not an integer"),
        }
    }

    /// Return true if a linear index is known to be different in each thread.
    ///
    /// The index must not overflow in any thread.
    fn has_distinct_indices(&self, index: ExprId, grid: &[u32], params: &[u32]) -> bool {
        let eval = |position: &[u32]| {
            let value = self.eval(index, position, params);
            value.expect("index overflows")
        };
        let mut position = vec![0; grid.len()];
        let offset = eval(&position);

        // Stride and largest position of each dimension.
        let mut dims = Vec::new();
        for (dim, size) in grid.iter().enumerate() {
            if *size > 1 {
                position[dim] = 1;
                dims.push((eval(&position) - offset, size - 1));
                position[dim] = 0;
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

    /// Return true if an integer expression is a sum of thread positions multiplied by strides, and
    /// an offset.
    pub(crate) fn is_linear(&self, id: ExprId) -> bool {
        match self.exprs[id.0] {
            ExprKind::ThreadPosition(_) | ExprKind::Param(_) => true,
            ExprKind::Add(x, y) => self.is_linear(x) && self.is_linear(y),
            ExprKind::Mul(x, y) => {
                (self.is_uniform(x) && self.is_linear(y))
                    || (self.is_linear(x) && self.is_uniform(y))
            }
            ExprKind::Var(_) => false,
        }
    }

    /// Return true if an integer expression has the same value in all threads.
    fn is_uniform(&self, id: ExprId) -> bool {
        match self.exprs[id.0] {
            ExprKind::Param(_) => true,
            ExprKind::ThreadPosition(_) | ExprKind::Var(_) => false,
            ExprKind::Add(x, y) | ExprKind::Mul(x, y) => self.is_uniform(x) && self.is_uniform(y),
        }
    }

    /// Add a name that is used in the generated code.
    ///
    /// Panics if it is already used or is not an identifier.
    pub(crate) fn declare(&mut self, name: &str) -> String {
        check_identifier(name);
        assert!(
            self.names.iter().all(|other| other != name),
            "name \"{name}\" is already used"
        );
        self.names.push(name.to_string());
        name.to_string()
    }
}

/// Panic if a name can't be used in generated code.
fn check_identifier(name: &str) {
    let is_valid = name.starts_with(|c: char| c.is_ascii_alphabetic())
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    assert!(is_valid, "\"{name}\" is not an identifier");
}

#[cfg(test)]
mod tests {
    use super::Kernel;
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
            let result = kernel.check_launch(grid, params, buffer_lens);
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
        assert_eq!(kernel.check_launch(&[4], &[], &[10, 4]), Ok(()));
        let err = kernel.check_launch(&[4], &[], &[9, 4]).unwrap_err();
        assert!(err.contains("index 9 is out of bounds"), "{err}");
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
