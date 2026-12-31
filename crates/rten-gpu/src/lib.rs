//! Infrastructure for describing kernels and running them on GPUs.
//!
//! This crate has no knowledge of rten's graphs or operators. Operations are
//! implemented by the rten-gpu-ops crate.
//!
//! To run kernels:
//!
//! 1. Connect to a [`Device`] and upload data using `device.tensor(...)`.
//! 2. Define a kernel by implementing [`KernelTemplate`](rten_gpu_kernel::KernelTemplate).
//!    Backends translate this to the language that the device uses.
//! 3. Create an [`Encoder`]. Allocate tensors for outputs with [`Encoder::alloc`] and
//!    record kernels with [`Encoder::dispatch`].
//! 4. Call [`Encoder::read`] to wait for the kernels to complete and get the results.
//!
//! Tensors are strided views of buffers, so operations which only change the
//! layout, such as [`Tensor::permute`], don't use the GPU.
//!
//! Backends such as rten-metal, rten-cuda and rten-vulkan implement the [`Device`] and
//! [`Commands`](backend::Commands) traits, which compile and run kernels. They can also support a
//! BLAS library ([`BlasMatMul`](blas::BlasMatMul)).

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
pub use kernel::{Grid, InputTensors, KernelCall};
pub use tensor::{DataType, DimVec, Element, Tensor, checked_len};
