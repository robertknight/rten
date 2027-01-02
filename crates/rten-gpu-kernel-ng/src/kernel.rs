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

    /// Name of the variable containing the thread's position, if the kernel uses it.
    pub(crate) thread_position: Option<String>,
    pub(crate) exprs: Vec<ExprKind>,
    pub(crate) body: Vec<Stmt>,

    /// Names of buffers and variables.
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
    ///     let i = outer.thread_position("i");
    ///     Kernel::record("inner", |inner| {
    ///         let _ = inner.input("input").load(i);
    ///     });
    /// });
    /// ```
    ///
    /// Panics if `name` is not an identifier.
    pub fn record(name: &str, f: impl for<'k> FnOnce(Builder<'k>)) -> Kernel {
        check_identifier(name);
        let kernel = RefCell::new(Kernel {
            name: name.to_string(),
            buffers: Vec::new(),
            thread_position: None,
            exprs: Vec::new(),
            body: Vec::new(),
            names: Vec::new(),
        });
        f(Builder::new(&kernel));
        kernel.into_inner()
    }

    /// Return the source of a Metal library which contains this kernel.
    pub fn to_metal(&self) -> String {
        metal::write_kernel(self)
    }

    /// Check that all accesses are in bounds if the kernel is launched with `n_threads` threads.
    ///
    /// `buffer_lens` contains the number of elements in each buffer, in the order that the kernel
    /// declares them. The caller must check that outputs don't overlap other buffers, except for an
    /// input that is exactly the same buffer.
    pub fn check_launch(&self, n_threads: usize, buffer_lens: &[usize]) -> Result<(), String> {
        if buffer_lens.len() != self.buffers.len() {
            return Err(format!(
                "expected {} buffers but got {}",
                self.buffers.len(),
                buffer_lens.len()
            ));
        }
        let n_threads = u32::try_from(n_threads).map_err(|_| "too many threads")?;
        let Some(last_thread) = n_threads.checked_sub(1) else {
            return Ok(());
        };
        for stmt in &self.body {
            let (Stmt::Load { buffer, index, .. } | Stmt::Store { buffer, index, .. }) = stmt;
            let BufferId(buffer) = *buffer;
            let max_index = self.max_value(*index, last_thread);
            if max_index as usize >= buffer_lens[buffer] {
                return Err(format!(
                    "index {max_index} is out of bounds for buffer \"{}\" with length {}",
                    self.buffers[buffer].name, buffer_lens[buffer]
                ));
            }
        }
        Ok(())
    }

    /// Return the largest value that an index has in any thread.
    fn max_value(&self, index: ExprId, last_thread: u32) -> u32 {
        match self.exprs[index.0] {
            ExprKind::ThreadPosition => last_thread,
            ExprKind::Var(_) | ExprKind::Mul(..) => unreachable!("expression is not an integer"),
        }
    }

    /// Add the name of a buffer or variable.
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

    fn copy(k: Builder) {
        let input = k.input("input");
        let output = k.output("output");
        let i = k.thread_position("i");
        let x = k.let_("x", input.load(i));
        output.store(i, x);
    }

    #[test]
    fn test_check_launch() {
        struct Case {
            n_threads: usize,
            buffer_lens: &'static [usize],
            expected: Result<(), &'static str>,
        }
        let cases = [
            Case {
                n_threads: 4,
                buffer_lens: &[4, 5],
                expected: Ok(()),
            },
            Case {
                n_threads: 0,
                buffer_lens: &[0, 0],
                expected: Ok(()),
            },
            Case {
                n_threads: 4,
                buffer_lens: &[3, 4],
                expected: Err("index 3 is out of bounds for buffer \"input\" with length 3"),
            },
            Case {
                n_threads: 4,
                buffer_lens: &[4, 3],
                expected: Err("index 3 is out of bounds for buffer \"output\" with length 3"),
            },
            Case {
                n_threads: 4,
                buffer_lens: &[4],
                expected: Err("expected 2 buffers but got 1"),
            },
            #[cfg(target_pointer_width = "64")]
            Case {
                n_threads: 1 << 32,
                buffer_lens: &[1 << 32, 1 << 32],
                expected: Err("too many threads"),
            },
        ];
        let kernel = Kernel::record("copy", copy);
        for Case {
            n_threads,
            buffer_lens,
            expected,
        } in cases
        {
            let result = kernel.check_launch(n_threads, buffer_lens);
            assert_eq!(result, expected.map_err(|err| err.to_string()));
        }
    }

    #[test]
    #[should_panic(expected = "name \"x\" is already used")]
    fn test_duplicate_name() {
        Kernel::record("duplicate", |k| {
            k.input("x");
            k.thread_position("x");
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
