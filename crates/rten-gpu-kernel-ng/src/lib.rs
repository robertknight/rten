//! Experimental language for writing portable GPU kernels in Rust.
//!
//! This explores a replacement for the rten-gpu-kernel crate, where it is easier to see how a
//! kernel maps to the generated code. Like that crate, a kernel is written as a Rust function that
//! runs once on the CPU, to record the operations that the GPU should perform.
//!
//! # Examples
//!
//! A kernel is a type which implements [`KernelTemplate`]:
//!
//! ```
//! use rten_gpu_kernel_ng::{Builder, Kernel, KernelTemplate, Slots, inputs};
//!
//! inputs! {
//!     struct SquareInputs<T> {
//!         input: T,
//!     }
//! }
//!
//! /// Squares each element of the input.
//! #[derive(Clone, Debug, PartialEq, Eq, Hash)]
//! struct Square;
//!
//! impl KernelTemplate for Square {
//!     const NAME: &'static str = "square";
//!     type Inputs = SquareInputs;
//!     type Params = ();
//!
//!     fn record<'k>(&self, k: Builder<'k>, inputs: Slots<SquareInputs>, _: ()) {
//!         let input = k.input(inputs.input);
//!         let output = k.output();
//!         let [i] = k.thread_position(["i"]);
//!
//!         let x = k.let_("x", input.load(i));
//!         output.store(i, x * x);
//!     }
//! }
//!
//! let kernel = Kernel::from_template(&Square);
//! assert_eq!(kernel.to_metal(), "\
//! #include <metal_stdlib>
//! using namespace metal;
//!
//! kernel void square(
//!     const device float* input [[buffer(0)]],
//!     device float* output [[buffer(1)]],
//!     uint i [[thread_position_in_grid]]
//! ) {
//!     const float x = input[i];
//!     output[i] = x * x;
//! }
//! ");
//! ```
//!
//! Kernels can have parameters and grids with several dimensions. The same structs are used to write
//! a kernel and to launch it:
//!
//! ```
//! use rten_gpu_kernel_ng::args::{InputValues, Params};
//! use rten_gpu_kernel_ng::{Builder, Fields, Grid, Kernel, KernelTemplate, Slots, inputs, params};
//!
//! inputs! {
//!     struct CopyInputs<T> {
//!         input: T,
//!     }
//! }
//!
//! params! {
//!     struct CopyParams {
//!         in_stride: u32,
//!         out_stride: u32,
//!     }
//! }
//!
//! /// Copies a matrix. There can be gaps between rows.
//! #[derive(Clone, Debug, PartialEq, Eq, Hash)]
//! struct CopyMatrix;
//!
//! impl KernelTemplate for CopyMatrix {
//!     const NAME: &'static str = "copy_matrix";
//!     type Inputs = CopyInputs;
//!     type Params = CopyParams;
//!
//!     fn record<'k>(
//!         &self,
//!         k: Builder<'k>,
//!         inputs: Slots<CopyInputs>,
//!         p: Fields<'k, CopyParams>,
//!     ) {
//!         let input = k.input(inputs.input);
//!         let output = k.output();
//!         let [col, row] = k.thread_position(["col", "row"]);
//!
//!         let x = k.let_("x", input.load(row * p.in_stride + col));
//!         output.store(row * p.out_stride + col, x);
//!     }
//! }
//!
//! let kernel = Kernel::from_template(&CopyMatrix);
//! assert_eq!(kernel.to_metal(), "\
//! #include <metal_stdlib>
//! using namespace metal;
//!
//! struct CopyParams {
//!     uint in_stride;
//!     uint out_stride;
//! };
//!
//! kernel void copy_matrix(
//!     const device float* input [[buffer(0)]],
//!     device float* output [[buffer(1)]],
//!     constant CopyParams& params [[buffer(2)]],
//!     uint2 thread_position [[thread_position_in_grid]]
//! ) {
//!     const uint col = thread_position.x;
//!     const uint row = thread_position.y;
//!     const float x = input[row * params.in_stride + col];
//!     output[row * params.out_stride + col] = x;
//! }
//! ");
//!
//! // Copy two rows with three columns.
//! let grid = Grid::Threads(&[3, 2]);
//! let params = CopyParams { in_stride: 4, out_stride: 3 };
//! assert!(kernel.check_launch(grid, &params.values(), &[7, 6]).is_ok());
//!
//! // The output is too small.
//! assert!(kernel.check_launch(grid, &params.values(), &[7, 5]).is_err());
//!
//! // Rows of the output overlap.
//! let params = CopyParams { in_stride: 4, out_stride: 2 };
//! assert!(kernel.check_launch(grid, &params.values(), &[7, 6]).is_err());
//!
//! // Get the buffers for a launch. Fails if an input is missing.
//! let buffers = kernel.bind_inputs(CopyInputs { input: "input buffer" }.values());
//! assert_eq!(buffers, Ok(vec!["input buffer"]));
//! ```
//!
//! # Mapping to generated code
//!
//! - A kernel describes what one thread does.
//! - Each call to a method which declares a variable or array, stores a value, modifies a [`Var`] or
//!   [`ArrayRef`], or adds a barrier generates one statement. Statements have the same order as the calls.
//! - [`Builder::for_`], [`Builder::for_step`] and [`Builder::if_`] generate a block, which contains
//!   the statements recorded by their closure.
//! - Functions such as [`group_sum`] are ordinary functions that call these methods, so their
//!   statements are part of the kernel.
//! - Operators on an [`Expr`] don't generate statements. They build an expression, which is written
//!   in each statement that uses it. [`Builder::let_`] gives an expression a name instead.
//! - Buffers and variables have the names that the kernel gives them. Parameters are in a struct with
//!   the same name and fields as the one in Rust.
//!
//! Metal and CUDA source has the same statements as the kernel. SPIR-V is a binary format, where each
//! operator in an expression is a separate instruction. The instructions have the same order as the
//! statements, and their results have the names of variables.
//!
//! # Types
//!
//! Positions, loop variables and sizes are `u32`. Values that are stored in variables and buffers are
//! `f32` or `i32`, see [`Element`]. A `u32` can be converted to these types. Converting an `i32` to a
//! `u32` is only possible with [`Expr::clamp_index`], so that there is always a known limit for
//! indices which depend on values in memory.
//!
//! # Testing
//!
//! With the `interpreter` feature, `Kernel::run` runs a kernel on the CPU. This uses the SPIR-V code, and
//! reports errors for undefined behavior such as race conditions.
//!
//! # Safety
//!
//! [`Kernel::check_launch`] checks that a launch only accesses elements which are inside its
//! buffers and arrays, and that threads store to different elements. Indices are ordinary
//! expressions. Since the values of parameters are known at launch, this can calculate the range of
//! each index, for all threads and iterations of loops. If an index is only valid in some of them,
//! the kernel has to use a condition like `row < rows`. See [`Expr::less_than`].
//!
//! If threads may have to store to the same element, because the indices come from a buffer, a kernel
//! can use [`Builder::atomic_output`].

mod algorithms;
pub mod args;
mod builder;
mod codegen;
#[cfg(any(test, feature = "interpreter"))]
mod interpreter;
mod ir;
mod kernel;
mod template;

#[cfg(test)]
mod property_tests;

pub use algorithms::{group_max, group_min, group_product, group_sum};
pub use args::{Fields, Slots};
pub use builder::{
    ArrayRef, AtomicOutput, Builder, Element, Expr, Input, LetValue, Load, Operand, Output,
    SharedArrayRef, Subgroup, SubgroupNames, Value, Var,
};
pub use ir::ElementType;
pub use kernel::{Grid, Kernel};
pub use template::KernelTemplate;
