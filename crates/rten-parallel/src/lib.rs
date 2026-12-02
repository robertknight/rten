//! Parallel-processing utilities.
//!
//! This crate provides common utilities related to multi-threaded parallelism,
//! for use by the RTen crates.

pub mod erased;
pub mod par_init;
pub mod par_iter;
pub mod slice;

pub use erased::ErasedForEach;
pub use par_init::par_init_chunks;
