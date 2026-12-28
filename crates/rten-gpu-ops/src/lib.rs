//! Machine learning operations for GPUs.
//!
//! [`OpEncoder`] has a method for each operation. These use kernels which are run by
//! [`rten_gpu`], and work with any type of GPU that it supports. Some operations also have
//! kernels for a specific type of GPU.
//!
//! To run operations:
//!
//! 1. Connect to a [`Device`](rten_gpu::Device) and upload data using `device.tensor(...)`.
//! 2. Create an [`OpEncoder`] and call its methods to record operations. Each
//!    returns a [`Tensor`](rten_gpu::Tensor) for the result, whose content is not available yet.
//! 3. Call [`OpEncoder::read`] to wait for the operations to complete and get the
//!    results.

mod conv;
#[cfg(all(test, feature = "test-gpu"))]
mod device_tests;
mod elementwise;
mod kernels;
mod matmul;
mod metal;
mod op_encoder;
mod params;
mod pending;
mod tiles;
mod winograd;

pub use elementwise::{BinaryOp, UnaryOp};
pub use kernels::{Direction, PoolOp, ReduceOp, ResizeAxis, Window};
pub use op_encoder::OpEncoder;
