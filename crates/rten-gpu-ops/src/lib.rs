//! Machine learning operations for GPUs.
//!
//! [`OpEncoder`] has a method for each operation, such as [`matmul`](OpEncoder::matmul) and
//! [`softmax`](OpEncoder::softmax). They use kernels which are run by [`rten_gpu`], and work with
//! any type of GPU that it supports.
//!
//! To run operations:
//!
//! 1. Connect to a [`Device`](rten_gpu::Device), using the crate for a backend such as rten-metal.
//! 2. Create an [`OpEncoder`], and copy the inputs to the GPU using [`OpEncoder::tensor`].
//! 3. Call methods of the encoder to record operations. Each returns a [`Tensor`](rten_gpu::Tensor)
//!    for the result, which can be used by later operations.
//! 4. Call [`OpEncoder::read`] to wait for the operations to complete, and copy a result from the
//!    GPU.
//!
//! ```
//! use rten_gpu::{BufferPool, Device, GpuError};
//! use rten_gpu_ops::{OpEncoder, UnaryOp};
//!
//! /// Multiply two 2x2 matrices, and replace negative elements of the result with zeros.
//! fn matmul_relu(device: &dyn Device, a: &[f32], b: &[f32]) -> Result<Vec<f32>, GpuError> {
//!     let mut encoder = OpEncoder::new(device, BufferPool::new())?;
//!     let a = encoder.tensor(a, &[2, 2])?;
//!     let b = encoder.tensor(b, &[2, 2])?;
//!     let product = encoder.matmul(&a, &b, 1.)?;
//!     let out = encoder.unary_overwrite(UnaryOp::Relu, &product)?;
//!
//!     let mut result = Vec::new();
//!     encoder.read(&out, &mut result)?;
//!     Ok(result)
//! }
//! #
//! # let device = rten_gpu::testing::CpuDevice;
//! # let result = matmul_relu(&device, &[1., 2., 3., 4.], &[1., 0., 0., -1.]).unwrap();
//! # assert_eq!(result, [1., 0., 3., 0.]);
//! ```
//!
//! # Combining operations
//!
//! Running one kernel is usually faster than running several which each access memory. In the
//! example, the matrix multiplication and [`Relu`](UnaryOp::Relu) run as a single kernel. This is
//! possible because [`unary_overwrite`](OpEncoder::unary_overwrite) is allowed to replace the content
//! of `product`. Methods whose names end with `_overwrite` can be combined with the operations that
//! compute their inputs, so use these if an input isn't needed afterwards.

// Operations go through these stages:
//
// 1. Methods of `OpEncoder` in `ops` check the arguments and allocate the output.
// 2. `fusion` stores operations which could be combined with later ones. Others skip this stage.
// 3. `algorithms` chooses how to compute matrix multiplications and convolutions.
// 4. `kernels` contains the code that runs on the GPU.
//
// To add an operation, write a kernel in `kernels`, add it to the list in `kernels::variants` which
// is used by tests, and add a method to `OpEncoder` in `ops`.

mod algorithms;
mod fusion;
mod kernels;
mod op_encoder;
mod ops;
mod options;
mod shape;
#[cfg(test)]
mod tests;

pub use op_encoder::OpEncoder;
pub use options::{
    BinaryOp, CompareOp, Direction, Interpolation, LogicalOp, PoolOp, RecurrentInputs, ReduceOp,
    ResizeAxis, UnaryOp, Window,
};
