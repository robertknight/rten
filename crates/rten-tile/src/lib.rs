//! Portable library for writing GPU kernels using tiles.
//!
//! This applies the idea behind portable SIMD to GPUs. Kernels are written using operations on
//! [`Tile`]s, whose lanes are divided between the threads of a workgroup. The number of lanes is
//! not known to the kernel, like the width of vectors in rten-simd.
//!
//! Kernels are Rust functions which are called once to record the operations they use. Values
//! which are known when recording, such as whether an optional input is present, can be used with
//! ordinary Rust control flow to create variants of a kernel. The recorded [`Kernel`] can be
//! translated to source code or SPIR-V for each backend, or run on the CPU for testing.
//!
//! # Example
//!
//! ```
//! use rten_tile::{Buffers, Kernel, LaunchGrid, Params, inputs, params};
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
//! // Divide each row by its sum.
//! let kernel = Kernel::record::<NormalizeInputs, NormalizeParams>(|k, inputs, p| {
//!     let rows = k.rows(p.row_len);
//!     let a = rows.input(inputs.a);
//!     let out = rows.output();
//!
//!     let sum = rows.sum(|c| a.load(c));
//!     out.store(|c| a.load(c) / sum)
//! });
//!
//! let params = NormalizeParams { row_len: 4 };
//! let mut out = [0.; 8];
//! let inputs = NormalizeInputs { a: &[1., 2., 3., 4., 1., 1., 1., 1.][..] };
//! let mut buffers = Buffers::new(&kernel, inputs, &mut out);
//! kernel.run(params.as_bytes(), &mut buffers, LaunchGrid::Rows(2), 32 /* lanes */).unwrap();
//! assert_eq!(out, [0.1, 0.2, 0.3, 0.4, 0.25, 0.25, 0.25, 0.25]);
//! ```
//!
//! # Values
//!
//! Kernels compute one of:
//!
//! - [`Rows`], as above. Each row is computed by one workgroup, so it can use reductions.
//! - A [`Grid`] of elements which don't depend on each other.
//! - Matrices, using a [`MatrixGrid`]. Each workgroup computes a tile of a matrix, which can be
//!   the result of a matrix multiplication. The kernel chooses the size of tiles and how threads
//!   divide them, so there can be different kernels for each type of GPU.
//!
//! A [`Scalar`] has the same value in every thread of a workgroup. A [`Tile`] has a different
//! value in each lane, and only exists while processing a [`Chunk`] of a row or grid. Lanes after
//! the end are inactive: they don't load, store or contribute to reductions.
//!
//! # Computed positions
//!
//! Kernels which process a [`Grid`] can also use:
//!
//! - [`IndexedInput`]s, whose elements are loaded from any position. There is no unchecked load.
//!   Positions outside of the input are either clamped or replaced with a default value.
//! - [`IndexedOutput`]s, whose elements are stored at any position. Values are not stored if the
//!   position is outside of the output. If several threads store to an element, any one of the
//!   values can be the result.
//! - [`BlockOutput`]s, where each thread stores several elements. The position of the block is
//!   given by the thread's [`Coord`]s, so that blocks don't overlap.
//! - Loops within each thread, using [`Recorder::sum_over`] and [`Recorder::max_over`].
//!
//! Operands of matrix multiplications can also be loaded from an [`IndexedInput`]. See
//! [`MatrixGrid::indexed_input`].
//!
//! # Attention
//!
//! The left operand of a matrix multiplication can be the result of applying a softmax to the
//! product of two other matrices. See [`DepthStep::softmax`].
//!
//! # Guarantees
//!
//! - The result doesn't depend on the number of lanes, except for rounding, and for elements of an
//!   [`IndexedOutput`] which are stored several times.
//! - All threads reach the same barriers, because the only operations which use them are
//!   reductions and matrix multiplications, which can't be used inside loops.
//! - If [`Kernel::check_launch`] succeeds, accesses are in bounds and each element of the output
//!   is written at most once, or using atomic stores. There are no data races, unless the output
//!   overlaps an input whose elements are in different positions. The caller must check for this.

mod args;
mod backend;
mod check;
mod codegen;
mod element;
mod grid;
#[cfg(feature = "interpreter")]
mod interpreter;
mod io;
mod ir;
mod kernel;
mod matrix;
mod recorder;
mod rows;
mod size;
mod tile;

pub use args::inputs::{NoInputs, Slots};
pub use args::params::{Fields, Param};
pub use args::{
    Identifier, InputSlot, InputValues, Inputs, ParamPosition, ParamStruct, ParamType, Params,
};
pub use backend::{ElementType, Language, LaunchGrid};
pub use element::{Element, Number, Ordered, ParamValue};
pub use grid::{BlockDim, BlockOutput, Coord, Grid, IndexedInput, IndexedOutput};
#[cfg(feature = "interpreter")]
pub use interpreter::{Buffers, InputData, OutputData};
pub use io::{Input, Output};
pub use kernel::Kernel;
pub use matrix::{
    DepthStep, DepthSteps, LeftTile, MatrixGrid, MatrixLayout, Product, RightTile, ScoreMatrix,
    Scores, StepProduct, Stride,
};
pub use recorder::{Chunk, KernelBuilder, Recorder, Stored};
pub use rows::{InputValue, OutputValue, Rows};
pub use size::Size;
pub use tile::{IntoTile, Scalar, Tile};
