//! Experimental language for writing portable GPU kernels in Rust.
//!
//! This explores a replacement for the rten-gpu-kernel crate, where it is easier to see how a
//! kernel maps to the generated code. Like that crate, a kernel is a Rust function that runs once
//! on the CPU, to record the operations that the GPU should perform.
//!
//! # Examples
//!
//! ```
//! use rten_gpu_kernel_ng::{Builder, Kernel};
//!
//! /// Squares each element of the input.
//! fn square(k: Builder) {
//!     let input = k.input("input");
//!     let output = k.output("output");
//!     let [i] = k.thread_position(["i"]);
//!
//!     let x = k.let_("x", input.load(i));
//!     output.store(i, x * x);
//! }
//!
//! let kernel = Kernel::record("square", square);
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
//! Kernels can have parameters and grids with several dimensions:
//!
//! ```
//! use rten_gpu_kernel_ng::{Builder, Grid, Kernel};
//!
//! /// Copies a matrix. There can be gaps between rows.
//! fn copy_matrix(k: Builder) {
//!     let input = k.input("input");
//!     let output = k.output("output");
//!     let in_stride = k.param("in_stride");
//!     let out_stride = k.param("out_stride");
//!     let [col, row] = k.thread_position(["col", "row"]);
//!
//!     let x = k.let_("x", input.load(row * in_stride + col));
//!     output.store(row * out_stride + col, x);
//! }
//!
//! let kernel = Kernel::record("copy_matrix", copy_matrix);
//! assert_eq!(kernel.to_metal(), "\
//! #include <metal_stdlib>
//! using namespace metal;
//!
//! struct Params {
//!     uint in_stride;
//!     uint out_stride;
//! };
//!
//! kernel void copy_matrix(
//!     const device float* input [[buffer(0)]],
//!     device float* output [[buffer(1)]],
//!     constant Params& params [[buffer(2)]],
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
//! assert!(kernel.check_launch(grid, &[4, 3], &[7, 6]).is_ok());
//!
//! // The output is too small.
//! assert!(kernel.check_launch(grid, &[4, 3], &[7, 5]).is_err());
//!
//! // Rows of the output overlap.
//! assert!(kernel.check_launch(grid, &[4, 2], &[7, 6]).is_err());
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
//!   in each statement that uses it. [`Builder::let_`] gives an integer a name instead.
//! - Buffers, parameters and variables have the names that the kernel gives them.
//!
//! Metal and CUDA source has the same statements as the kernel. SPIR-V is a binary format, where each
//! operator in an expression is a separate instruction. The instructions have the same order as the
//! statements, and their results have the names of variables.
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

mod algorithms;
mod builder;
mod codegen;
#[cfg(any(test, feature = "interpreter"))]
mod interpreter;
mod ir;
mod kernel;

#[cfg(test)]
mod property_tests;

pub use algorithms::{group_max, group_sum};
pub use builder::{
    ArrayRef, Builder, Expr, Input, LetValue, Load, Operand, Output, SharedArrayRef, Subgroup,
    SubgroupNames, Value, Var,
};
pub use kernel::{Grid, Kernel};
