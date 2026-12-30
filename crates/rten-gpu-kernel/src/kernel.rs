//! Recorded kernels, and the operations that backends use them for.

use crate::args::{Identifier, InputSlot, InputValues, Inputs, ParamPosition, ParamType, Params};
use crate::backend::{ElementType, Language, LaunchGrid};
use crate::check;
use crate::codegen;
#[cfg(feature = "interpreter")]
use crate::interpreter::{self, Buffers};
use crate::ir::{Buffer, Kind, Loop, Value, ValueId};
use crate::recorder::{KernelBuilder, Recorder, record_kernel};
use crate::size::Size;
use crate::template::KernelTemplate;

/// A recorded variant of a kernel.
///
/// This is created from a [`KernelTemplate`]. It contains the operations that the kernel uses,
/// which can be translated to code for a GPU, or run on the CPU for testing.
#[derive(Clone, Debug, PartialEq)]
pub struct Kernel {
    pub(crate) name: Identifier,

    /// The `Debug` representation of the template, which identifies the variant.
    pub(crate) description: String,
    pub(crate) split_rows: bool,

    /// The type of the kernel's parameters.
    pub(crate) params: ParamType,

    pub(crate) kind: Kind,

    /// The operations in the kernel. Each one comes after its operands, which are identified by
    /// their index in this list.
    pub(crate) values: Vec<Value>,

    /// The inputs that the kernel loads, in the order they were declared.
    pub(crate) inputs: Vec<Buffer>,

    /// The slot for each entry in `inputs`.
    pub(crate) input_slots: Vec<InputSlot>,
    pub(crate) output: Buffer,
    pub(crate) loops: Vec<Loop>,

    /// The value that is stored for each row, if the output's access is `RowValue`.
    pub(crate) row_value: Option<ValueId>,

    /// Sizes that the kernel divides by.
    pub(crate) divisors: Vec<Size>,

    /// The expression for each 4-byte value of the parameters in the kernel's source.
    pub(crate) param_names: Vec<String>,
}

impl Kernel {
    /// Record the variant of a kernel that a template describes.
    ///
    /// The recorded kernel doesn't have inputs which are never loaded.
    ///
    /// Panics if the kernel is invalid.
    pub fn from_template<K: KernelTemplate>(template: &K) -> Kernel {
        let record = |recorder: &Recorder| {
            template.record(
                KernelBuilder::new(recorder),
                K::Inputs::slots(),
                K::Params::fields(ParamPosition::START),
            );
        };
        record_kernel(
            Box::new(record),
            const { Identifier::new(K::NAME) },
            template,
            K::SPLIT_ROWS,
            K::Params::TYPE,
        )
    }

    /// Return the name of the function in the kernel's source. This is the same for all variants.
    pub fn name(&self) -> &'static str {
        self.name.as_str()
    }

    /// Return the `Debug` representation of the template that the kernel was recorded from.
    ///
    /// This identifies the variant in errors and other output for debugging.
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Return true if using more threads for long rows is expected to be faster. See
    /// [`KernelTemplate::SPLIT_ROWS`].
    pub fn split_rows(&self) -> bool {
        self.split_rows
    }

    /// Return the values for the inputs that the kernel loads, in the order that its arguments
    /// have.
    ///
    /// Panics if one of them is missing.
    pub fn bind_inputs<T>(
        &self,
        inputs: &(impl InputValues<T> + ?Sized),
    ) -> impl Iterator<Item = T> {
        self.input_slots.iter().map(|slot| {
            let value = inputs.values().nth(slot.index()).flatten();
            value.unwrap_or_else(|| panic!("missing input {}", slot.name()))
        })
    }

    /// Return the number of threads in each workgroup, if each one computes a tile of a matrix.
    pub fn tile_threads(&self) -> Option<usize> {
        match &self.kind {
            Kind::Matrices(matrices) => Some(matrices.layout.threads()),
            Kind::Rows | Kind::Grid { .. } => None,
        }
    }

    /// Return the type of elements in each input, in the order that the kernel's arguments have.
    pub fn input_types(&self) -> impl Iterator<Item = ElementType> + '_ {
        self.inputs.iter().map(|input| input.element)
    }

    /// Return the type of elements in the output.
    pub fn output_type(&self) -> ElementType {
        self.output.element
    }

    /// Check that accesses to buffers are in bounds if the kernel is launched with these
    /// arguments, and that elements of the output are only written once.
    ///
    /// Elements of an [`IndexedOutput`](crate::grid::IndexedOutput) can be written several times.
    /// Each store checks that its position is in bounds.
    ///
    /// `params` contains the bytes of the kernel's parameters. `buffer_lens` contains the number of
    /// elements in each input, in the order that the kernel's arguments have, and the output.
    pub fn check_launch(
        &self,
        params: &[u8],
        buffer_lens: impl IntoIterator<Item = usize>,
        grid: LaunchGrid,
    ) -> Result<(), String> {
        check::check_launch(self, params, buffer_lens, grid)
    }

    /// Generate the source of this kernel, including the definition of its parameters. See
    /// [`Language`] for the other definitions it needs.
    ///
    /// The kernel's arguments are the inputs that it loads in the order they were declared, the
    /// output, and a struct containing parameters. In CUDA these are followed by the grid.
    pub fn to_source(&self, language: Language) -> Result<String, String> {
        codegen::source::write_kernel(self, language)
    }

    /// Generate the code of a SPIR-V 1.6 shader which runs this kernel.
    ///
    /// The shader uses:
    ///
    /// - Storage buffers in descriptor set 0. The bindings are the inputs that the kernel loads in
    ///   the order they were declared, followed by the output. The device must have enabled robust
    ///   buffer access.
    /// - An array of push constants with 4-byte elements. This contains the index of the first
    ///   element to use in each buffer, the size of the launch in 3 dimensions, and then the
    ///   parameters. If the kernel processes rows, the first dimension is the number of rows.
    /// - A specialization constant with an ID of zero, which is the number of threads in each
    ///   workgroup. If the kernel computes tiles of matrices, this must be
    ///   [`tile_threads`](Self::tile_threads).
    ///
    /// Kernels which compute tiles need a workgroup for each one. Others need enough workgroups to
    /// have a thread for each element or one for each row. These are numbered along the first
    /// dimension and then the second, and those which aren't needed do nothing.
    #[cfg(feature = "spirv")]
    pub fn to_spirv(&self) -> Result<Vec<u32>, String> {
        codegen::spirv::write_kernel(self)
    }

    /// Run the kernel on the CPU, using a given number of threads. This does nothing if
    /// the grid is empty.
    ///
    /// `params` contains the bytes of the kernel's parameters.
    #[cfg(feature = "interpreter")]
    pub fn run(
        &self,
        params: &[u8],
        buffers: &mut Buffers,
        grid: LaunchGrid,
        threads: usize,
    ) -> Result<(), String> {
        interpreter::run_kernel(self, params, buffers, grid, threads)
    }
}

#[cfg(test)]
mod tests {
    use std::panic::catch_unwind;

    use crate::args::{Identifier, Inputs, ParamPosition, Params};
    use crate::recorder::{Recorder, record_kernel};
    use crate::{Fields, Kernel, KernelBuilder, Slots, Stored, inputs};

    impl Kernel {
        /// Record a kernel that is described by a function, so that tests don't need to define a
        /// template.
        pub(crate) fn record<I: Inputs, P: Params>(
            f: impl FnOnce(KernelBuilder<'_>, Slots<I>, Fields<P>) -> Stored<'_>,
        ) -> Kernel {
            let record = |recorder: &Recorder| {
                f(
                    KernelBuilder::new(recorder),
                    I::slots(),
                    P::fields(ParamPosition::START),
                );
            };
            let name = Identifier::new("test_kernel");
            record_kernel(Box::new(record), name, &name, false, P::TYPE)
        }
    }

    inputs! {
        struct TestInputs<T> {
            a: T,
            b: Option<T>,
        }
    }

    #[test]
    fn test_optional_inputs() {
        // Declare the inputs in a different order than their fields.
        let record = |has_b: bool| {
            Kernel::record::<TestInputs, u32>(|k, inputs, p| {
                let rows = k.rows(p);
                let b = rows.input(inputs.b);
                let a = rows.input(inputs.a);
                let out = rows.output();
                out.store(|c| {
                    if has_b {
                        a.load(c) - b.load(c)
                    } else {
                        a.load(c)
                    }
                })
            })
        };
        let without_b = TestInputs { a: 1, b: None };
        let with_b = TestInputs { a: 1, b: Some(2) };
        let args = |kernel: &Kernel, inputs| kernel.bind_inputs(&inputs).collect::<Vec<_>>();
        assert_eq!(args(&record(true), with_b), [2, 1]);
        assert_eq!(args(&record(false), with_b), [1]);
        assert_eq!(args(&record(false), without_b), [1]);
        assert!(catch_unwind(|| args(&record(true), without_b)).is_err());
    }
}
