//! Methods of [`OpEncoder`](crate::OpEncoder) for each operation.
//!
//! These check the arguments, allocate the output, and record or defer the work.

mod conv;
mod elementwise;
mod generate;
mod images;
mod indexing;
mod layout;
mod matmul;
mod normalize;
mod recurrent;
mod reduce;
mod rotary_embedding;
mod sort;
