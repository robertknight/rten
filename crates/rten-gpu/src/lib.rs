//! Runs kernels on GPUs.
//!
//! This crate manages the GPU's memory, and launches kernels that are written using
//! [`rten_gpu_kernel`]. It works in the same way for each type of GPU, using a backend such as
//! rten-metal, rten-cuda or rten-vulkan.
//!
//! It isn't specific to machine learning. The rten-gpu-ops crate uses it to implement operations
//! such as matrix multiplication and softmax.
//!
//! # Running kernels
//!
//! 1. Connect to a [`Device`], using the crate for a backend.
//! 2. Create an [`Encoder`], which records the kernels to run. Kernels behave as if they run one at
//!    a time, in the order that they are recorded.
//! 3. Copy the inputs to the GPU using [`Encoder::tensor`], and allocate outputs using
//!    [`Encoder::alloc`].
//! 4. Call [`Encoder::dispatch`] for each kernel. This takes a [`KernelCall`], which contains the
//!    kernel, its inputs and its parameters. The [`Grid`] sets how many elements, rows or tiles to
//!    compute.
//! 5. Call [`Encoder::read`] to wait for the kernels to complete, and copy a result from the GPU.
//!
//! A [`Tensor`] is a strided view of a buffer, so operations which only change the layout, such as
//! [`Tensor::permute`], don't use the GPU. To avoid allocating memory each time, buffers are kept in
//! a [`BufferPool`] which can be passed from one encoder to the next.
//!
//! This example doubles each element of a vector:
//!
//! ```
//! use rten_gpu::{BufferPool, Device, Encoder, GpuError, Grid, KernelCall};
//! use rten_gpu_kernel::{
//!     Fields, KernelBuilder, KernelTemplate, Size, Slots, Stored, inputs, params,
//! };
//!
//! inputs! {
//!     struct ScaleInputs<T> {
//!         a: T,
//!     }
//! }
//!
//! params! {
//!     struct ScaleParams {
//!         scale: f32,
//!     }
//! }
//!
//! /// Multiplies each element by a number.
//! #[derive(Clone, Debug, PartialEq, Eq, Hash)]
//! struct Scale;
//!
//! impl KernelTemplate for Scale {
//!     const NAME: &'static str = "scale";
//!     type Inputs = ScaleInputs;
//!     type Params = ScaleParams;
//!
//!     fn record<'r>(
//!         &self,
//!         k: KernelBuilder<'r>,
//!         inputs: Slots<Self::Inputs>,
//!         p: Fields<Self::Params>,
//!     ) -> Stored<'r> {
//!         let scale = k.recorder().param(p.scale);
//!         let grid = k.grid([Size::LAUNCH, 1.into(), 1.into()]);
//!         let a = grid.input(inputs.a, [1, 0, 0]);
//!         let out = grid.output([1, 0, 0]);
//!         out.store(|c| a.load(c) * scale)
//!     }
//! }
//!
//! fn double(device: &dyn Device, values: &[f32]) -> Result<Vec<f32>, GpuError> {
//!     let mut encoder = Encoder::new(device, BufferPool::new())?;
//!     let a = encoder.tensor(values, &[values.len()])?;
//!     let out = encoder.alloc(a.shape())?;
//!
//!     let params = ScaleParams { scale: 2. };
//!     let call = KernelCall::new(&Scale, ScaleInputs { a: &a }, &params);
//!     encoder.dispatch(&call, &out, Grid::Elements([a.len(), 1, 1]))?;
//!
//!     let mut result = Vec::new();
//!     encoder.read(&out, &mut result)?;
//!     Ok(result)
//! }
//! ```
//!
//! # Implementing a backend
//!
//! The [`backend`] module contains the traits that a backend implements, and utilities for this.
//! Backends can also support matrix multiplication using a BLAS library, with the types in the
//! [`blas`] module. The `testing` module, which needs the `testing` feature, has tests that each
//! backend should pass.
//!
//! # Safety
//!
//! Using the wrong inputs, parameters or grid for a kernel can't cause undefined behavior.
//! [`Encoder::dispatch`] checks the types of tensors, and that the kernel only accesses elements
//! inside them. Encoders also keep buffers alive until the kernels which use them have completed.

mod buffer_pool;
mod device;
mod encoder;
mod error;
mod kernel;
mod tensor;

pub mod backend;
pub mod blas;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use buffer_pool::BufferPool;
pub use device::Device;
pub use encoder::Encoder;
pub use error::GpuError;
pub use kernel::{Grid, InputTensors, KernelCall, NgInputTensors};
pub use tensor::{DataType, DimVec, Element, Tensor, checked_len};
