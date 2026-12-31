//! Machine learning operations for GPUs.
//!
//! [`OpEncoder`] has a method for each operation. These use kernels which are run by
//! [`rten_gpu`], and work with any type of GPU that it supports.
//!
//! To run operations:
//!
//! 1. Connect to a [`Device`](rten_gpu::Device) and upload data using `device.tensor(...)`.
//! 2. Create an [`OpEncoder`] and call its methods to record operations. Each
//!    returns a [`Tensor`](rten_gpu::Tensor) for the result, whose content is not available yet.
//! 3. Call [`OpEncoder::read`] to wait for the operations to complete and get the
//!    results.

mod conv;
#[cfg(test)]
mod device_tests;
mod elementwise;
mod expression;
mod kernels;
mod matmul;
mod op_encoder;
mod ops;
mod params;
mod pending;
mod positions;
mod recurrent;
mod sort;
mod winograd;

pub use elementwise::{BinaryOp, CompareOp, LogicalOp, UnaryOp};
pub use op_encoder::OpEncoder;
pub use ops::{Interpolation, PoolOp, ReduceOp, ResizeAxis, Window};
pub use recurrent::{Direction, RecurrentInputs};
