//! Prototype of a portable library for writing GPU kernels using tiles.
//!
//! This applies the idea behind portable SIMD to GPUs. Kernels are written using operations on
//! [`Tile`]s, whose lanes are divided between the threads of a workgroup. The number of lanes is
//! not known to the kernel, like the width of vectors in rten-simd.
//!
//! Kernels are Rust functions which are called once to record the operations they use. Values
//! which are known when recording, such as whether an optional input is present, can be used with
//! ordinary Rust control flow to create variants of a kernel. The recorded [`Kernel`] can be
//! translated to WGSL, or run on the CPU for testing.
//!
//! # Example
//!
//! ```
//! use rten_tile::{Buffers, Kernel, Params};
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
//! let params = Params::new([("row_len", &[4][..])]);
//! let mut out = [0.; 8];
//! let mut buffers = Buffers::new([("a", &[1., 2., 3., 4., 1., 1., 1., 1.][..])], ("result", &mut out));
//! kernel.run(&params, &mut buffers, 2 /* rows */, 32 /* lanes */).unwrap();
//! assert_eq!(out, [0.1, 0.2, 0.3, 0.4, 0.25, 0.25, 0.25, 0.25]);
//! ```
//!
//! # Values
//!
//! A [`Scalar`] has the same value in every thread of a workgroup. A [`Tile`] has a different
//! value in each lane, and only exists while processing a [`Chunk`] of a row. Lanes after the end
//! of the row are inactive: they don't load, store or contribute to reductions.
//!
//! # Guarantees
//!
//! - The result doesn't depend on the number of lanes, except for rounding.
//! - All threads reach the same barriers, because reductions are the only operations which use
//!   them and can't be used inside loops.
//! - Workgroups only write to their own row of the output, so there are no data races between
//!   them.
//! - Accesses are in bounds if [`Kernel::check_launch`] succeeds.

mod interpreter;
mod ir;
mod record;
pub mod softmax;
mod wgsl;

pub use interpreter::{Buffers, Params};
pub use ir::{Kernel, Param};
pub use record::{Chunk, Chunks, Element, Group, InputRows, IntoTile, OutputRows, Scalar, Tile};
pub use wgsl::write_wgsl;
