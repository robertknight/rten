//! Prototype of a portable library for writing GPU kernels using tiles.
//!
//! This applies the idea behind portable SIMD to GPUs. Kernels are written using operations on
//! [`Tile`]s, whose lanes are divided between the threads of a workgroup. The number of lanes is
//! not known to the kernel, like the width of vectors in rten-simd.
//!
//! Kernels are Rust functions which are called once to record the operations they use. Values
//! which are known when recording, such as whether an optional input is present, can be used with
//! ordinary Rust control flow to create variants of a kernel. The recorded [`Kernel`] can be
//! translated to the languages that backends use, or run on the CPU for testing.
//!
//! # Example
//!
//! ```
//! use rten_tile::{Buffers, Kernel, LaunchGrid};
//!
//! // Divide each row by its sum.
//! let kernel = Kernel::record(|g| {
//!     let row_len = g.param("row_len");
//!     let a = g.input_rows("a", row_len);
//!     let out = g.output_rows("result", row_len);
//!
//!     let chunks = g.chunks(row_len);
//!     let sum = chunks.sum(|c| a.load(c));
//!     chunks.for_each(|c| out.store(c, a.load(c) / sum));
//! });
//!
//! let params = [("row_len", &[4][..])];
//! let mut out = [0.; 8];
//! let mut buffers = Buffers::new([("a", &[1., 2., 3., 4., 1., 1., 1., 1.][..])], ("result", &mut out));
//! kernel.run(&params, &mut buffers, LaunchGrid::Rows(2), 32 /* lanes */).unwrap();
//! assert_eq!(out, [0.1, 0.2, 0.3, 0.4, 0.25, 0.25, 0.25, 0.25]);
//! ```
//!
//! # Values
//!
//! Kernels compute one of:
//!
//! - Rows, as above. Each row is computed by one workgroup, so it can use reductions.
//! - A [`Grid`] of elements which don't depend on each other.
//! - Matrices, using a [`MatrixGrid`]. Each workgroup computes a tile of a matrix, which can be
//!   the result of a matrix multiplication. The kernel chooses the size of tiles and how threads
//!   divide them, so there can be different kernels for each type of GPU.
//!
//! A [`Scalar`] has the same value in every thread of a workgroup. A [`Tile`] has a different
//! value in each lane, and only exists while processing a [`Chunk`] of a row or grid. Lanes after
//! the end are inactive: they don't load, store or contribute to reductions.
//!
//! # Guarantees
//!
//! - The result doesn't depend on the number of lanes, except for rounding.
//! - All threads reach the same barriers, because the only operations which use them are
//!   reductions and matrix multiplications, which can't be used inside loops.
//! - If [`Kernel::check_launch`] succeeds, accesses are in bounds and each element of the output
//!   is written once. There are no data races, unless the output overlaps an input whose elements
//!   are in different positions. The caller must check for this.

mod interpreter;
mod ir;
mod matrix;
mod record;
mod source;

pub use interpreter::{Buffers, LaunchGrid, Params};
pub use ir::{Kernel, MatrixLayout, Param, Stride};
pub use matrix::{DepthStep, DepthSteps, LeftTile, MatrixGrid, Product, RightTile, StepProduct};
pub use record::{
    Chunk, Chunks, Element, Grid, Group, Input, InputValue, IntoTile, Number, Output, OutputValue,
    Scalar, Tile,
};
pub use source::Language;
