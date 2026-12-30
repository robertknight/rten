//! Portable library for writing GPU kernels in Rust.
//!
//! RTen runs models on GPUs using Metal, CUDA and Vulkan, which each need kernels in a different
//! language. This crate allows kernels to be written once in Rust, and translated to Metal or CUDA
//! source code, or to SPIR-V for Vulkan.
//!
//! A kernel is written as a Rust function that describes the operations the GPU should perform.
//! This function runs on the CPU, and the operations are recorded and translated to code for the
//! GPU:
//!
//! 1. A kernel is defined by a type that implements [`KernelTemplate`]. The type's fields are the
//!    template's arguments, such as whether an optional input is present. As with templates in C++,
//!    each combination of arguments produces a different variant of the kernel. Values that can
//!    change without needing a new variant, such as the sizes of inputs, are parameters instead.
//! 2. [`Kernel::from_template`] records a variant, by calling the template's
//!    [`record`](KernelTemplate::record) method once. The method works with [`Uniform`] values,
//!    which are the same for all threads in a workgroup, and [`Varying`] values, which can differ.
//!    These stand for values that will exist when the kernel runs. Using them in an expression
//!    doesn't calculate anything, but adds an operation to the [`Kernel`]. Ordinary Rust control
//!    flow, such as `if`, chooses which operations are recorded.
//! 3. [`Kernel::to_source`] or `Kernel::to_spirv` generates code from the recorded operations.
//!
//! Kernels describe what to compute for each row, element or matrix, using operations such as
//! reductions and matrix multiplications. They can't use barriers or shared memory directly. This
//! is less flexible than the GPU's own language, but allows the generated code to suit each type of
//! GPU, and accesses to memory to be checked before a kernel is launched. See
//! [Guarantees](#guarantees).
//!
//! This crate doesn't use the GPU itself. The rten-gpu crate launches kernels, using a backend such
//! as rten-metal to compile them. The kernels for RTen's operators are in rten-gpu-ops.
//!
//! # Example
//!
//! ```
//! use rten_gpu_kernel::backend::Language;
//! use rten_gpu_kernel::{
//!     Fields, Kernel, KernelBuilder, KernelTemplate, Slots, Stored, inputs, params,
//! };
//!
//! inputs! {
//!     struct NormalizeInputs<T> {
//!         a: T,
//!     }
//! }
//!
//! params! {
//!     struct NormalizeParams {
//!         row_len: u32,
//!     }
//! }
//!
//! /// Divides each row by its sum, or by its largest element.
//! #[derive(Clone, Debug, PartialEq, Eq, Hash)]
//! struct Normalize {
//!     use_max: bool,
//! }
//!
//! impl KernelTemplate for Normalize {
//!     const NAME: &'static str = "normalize";
//!     type Inputs = NormalizeInputs;
//!     type Params = NormalizeParams;
//!
//!     fn record<'r>(
//!         &self,
//!         k: KernelBuilder<'r>,
//!         inputs: Slots<Self::Inputs>,
//!         p: Fields<Self::Params>,
//!     ) -> Stored<'r> {
//!         let rows = k.rows(p.row_len);
//!         let a = rows.input(inputs.a);
//!         let out = rows.output();
//!
//!         // This chooses which operation is part of the kernel. It isn't evaluated on the GPU.
//!         let divisor = if self.use_max {
//!             rows.max(|c| a.load(c))
//!         } else {
//!             rows.sum(|c| a.load(c))
//!         };
//!         out.store(|c| a.load(c) / divisor)
//!     }
//! }
//!
//! // Record a variant of the kernel, and generate Metal code for it.
//! let kernel = Kernel::from_template(&Normalize { use_max: false });
//! let source = kernel.to_source(Language::Metal).unwrap();
//! assert!(source.contains("kernel void normalize("));
//! #
//! # use rten_gpu_kernel::args::Params;
//! # use rten_gpu_kernel::backend::LaunchGrid;
//! # use rten_gpu_kernel::interpreter::Buffers;
//! # let params = NormalizeParams { row_len: 4 };
//! # let mut out = [0.; 8];
//! # let inputs = NormalizeInputs { a: &[1., 2., 3., 4., 1., 1., 1., 1.][..] };
//! # let mut buffers = Buffers::new(&kernel, inputs, &mut out);
//! # kernel.run(params.as_bytes(), &mut buffers, LaunchGrid::Rows(2), 32).unwrap();
//! # assert_eq!(out, [0.1, 0.2, 0.3, 0.4, 0.25, 0.25, 0.25, 0.25]);
//! ```
//!
//! # Writing kernels
//!
//! The `record` method of a [`KernelTemplate`] starts with a [`KernelBuilder`], and declares which
//! kind of values it computes:
//!
//! - [`rows`], as in the example. Each row is computed by one workgroup, so it can use reductions.
//! - A [`grid`] of elements which don't depend on each other. These kernels can also load and
//!   store elements at positions that they compute.
//! - Matrices, using the [`matrix`] module. Each workgroup computes a tile of a matrix, which can
//!   be the result of a matrix multiplication.
//!
//! It then declares its inputs and output, and stores the output using a function that is called
//! with a [`Chunk`]. This is the part of the row, grid or matrix that the threads process together.
//!
//! A [`Uniform`] has the same value in every thread of a workgroup. A [`Varying`] can have a
//! different value in each thread, and only exists while processing a [`Chunk`]. If the last chunk
//! has fewer elements than there are threads, the remaining threads are inactive: they don't load,
//! store or contribute to reductions. Both types support arithmetic, and the [`Recorder`] creates
//! them from parameters and constants.
//!
//! Inputs and parameters are structs that are defined using [`inputs!`] and [`params!`]. Kernels
//! get [`Slots`], which identify each input, and [`Fields`], which contain a [`Param`] for each
//! parameter. A [`Size`] is calculated from parameters, for use in shapes and strides.
//!
//! The [`element`] module contains traits for functions that support several types of elements.
//!
//! # Running kernels
//!
//! Backends translate a [`Kernel`] using [`Kernel::to_source`] or `Kernel::to_spirv`, which needs
//! the `spirv` feature. They call [`Kernel::check_launch`] before each launch. The [`backend`]
//! and [`args`] modules contain the types that these use.
//!
//! Tests can run kernels on the CPU using `Kernel::run` and the `interpreter` module, which need
//! the `interpreter` feature.
//!
//! # Guarantees
//!
//! - The result doesn't depend on the number of threads, except for rounding, and for elements of
//!   an [`IndexedOutput`](grid::IndexedOutput) which are stored several times.
//! - All threads reach the same barriers, because the only operations which use them are
//!   reductions and matrix multiplications, which can't be used inside loops.
//! - If [`Kernel::check_launch`] succeeds, accesses are in bounds and each element of the output
//!   is written at most once, or using atomic stores. There are no data races, unless the output
//!   overlaps an input whose elements are in different positions. The caller must check for this.

// Kernels go through these stages:
//
// 1. `recorder`, and the modules for values and each kind of kernel, record operations.
// 2. `ir` represents the recorded operations. These are the contents of a `kernel::Kernel`.
// 3. `check` checks the arguments of each launch.
// 4. `codegen` translates kernels for backends, and `interpreter` runs them on the CPU.
//
// The last two stages don't depend on how kernels are recorded.

pub mod args;
pub mod backend;
mod check;
mod codegen;
pub mod element;
pub mod grid;
#[cfg(feature = "interpreter")]
pub mod interpreter;
mod io;
mod ir;
mod kernel;
pub mod matrix;
mod recorder;
pub mod rows;
mod size;
mod template;
mod value;

pub use args::inputs::{NoInputs, Slots};
pub use args::params::{Fields, Param};
pub use io::{Input, Output};
pub use kernel::Kernel;
pub use recorder::{Chunk, KernelBuilder, Recorder, Stored};
pub use size::Size;
pub use template::KernelTemplate;
pub use value::{Uniform, Varying};
