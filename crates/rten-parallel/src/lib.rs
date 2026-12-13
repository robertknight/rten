//! Parallel-processing utilities.
//!
//! This crate provides parallel iterators and other utilities related to
//! multi-threaded parallelism, for use by the RTen crates. Work is executed
//! using the thread pool from `rayon-core`.

pub mod iter;
pub mod par_init;
pub mod par_iter;
pub mod slice;

pub use par_init::par_init_chunks;
