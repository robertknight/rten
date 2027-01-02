//! Experimental language for writing portable GPU kernels in Rust.
//!
//! This explores a replacement for the rten-gpu-kernel crate, where it is easier to see how a
//! kernel maps to the generated code. Like that crate, a kernel is a Rust function that runs once
//! on the CPU, to record the operations that the GPU should perform.
//!
//! # Example
//!
//! ```
//! use rten_gpu_kernel_ng::{Builder, Kernel};
//!
//! /// Squares each element of the input.
//! fn square(k: Builder) {
//!     let input = k.input("input");
//!     let output = k.output("output");
//!     let i = k.thread_position("i");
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
//! # Mapping to generated code
//!
//! - A kernel describes what one thread does.
//! - Each call to [`Builder::let_`] or [`Output::store`] generates one statement. Statements have
//!   the same order as the calls.
//! - Operators on an [`Expr`] don't generate statements. They build an expression, which is written
//!   in each statement that uses it.
//! - Buffers and variables have the names that the kernel gives them.
//!
//! # Safety
//!
//! [`Kernel::check_launch`] checks that a launch only accesses elements which are inside its
//! buffers. Each thread only stores to its own element of an output, so threads don't race unless
//! buffers overlap.

mod builder;
mod ir;
mod kernel;
mod metal;

pub use builder::{Builder, Expr, Input, Load, Output};
pub use kernel::Kernel;
