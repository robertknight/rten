//! Parallel-processing utilities.
//!
//! This crate provides common utilities related to multi-threaded parallelism,
//! for use by the RTen crates.

pub mod erased;
pub mod iter;
pub mod par_init;
pub mod par_iter;
pub mod pool;
pub mod slice;

pub use erased::ErasedForEach;
pub use par_init::par_init_chunks;
pub use pool::{
    FnContext, ThreadPool, ThreadPoolBuildError, current_num_threads, join, join_context,
};

/// Traits needed to use parallel iterators.
pub mod prelude {
    pub use crate::iter::{
        IntoParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut,
    };
}
