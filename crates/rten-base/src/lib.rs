//! Common utilities used by other RTen crates.
//!
//! This is an internal crate which contains various utilities that don't have
//! a more dedicated home.

pub mod bit_set;
pub mod byte_cast;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod f16;
pub mod from;
pub mod hint;
pub mod iter;
pub mod num;
pub mod slice;
pub mod unroll;
