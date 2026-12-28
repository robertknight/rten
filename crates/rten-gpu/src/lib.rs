//! Infrastructure for describing kernels and running them on GPUs.
//!
//! This crate has no knowledge of rten's graphs or operators. Operations are
//! implemented by the rten-gpu-ops crate.
//!
//! To run kernels:
//!
//! 1. Connect to a [`Device`] and upload data using `device.tensor(...)`.
//! 2. Define a kernel by implementing [`TileOp`]. This describes the kernel using
//!    [`rten_tile`], and is translated to the language that the device uses.
//! 3. Create an [`Encoder`]. Allocate tensors for outputs with [`Encoder::alloc`] and
//!    record kernels with [`Encoder::dispatch`].
//! 4. Call [`Encoder::read`] to wait for the kernels to complete and get the results.
//!
//! Tensors are strided views of buffers, so operations which only change the
//! layout, such as [`Tensor::permute`], don't use the GPU.
//!
//! Backends such as rten-metal and rten-cuda implement the [`Device`] and [`Commands`]
//! traits, which compile and run kernels. In addition to those written using rten-tile,
//! they can support kernels in their own language ([`NativeKernel`]) and a BLAS library
//! ([`BlasMatMul`]).

use std::fmt;

mod device;
mod encoder;
mod kernel;
mod params;
mod tensor;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub mod util;

pub use device::{
    BlasLayout, BlasMatMul, BlasMatrix, Buffer, BufferSlice, Commands, Device, Grid, NativeKernel,
    NativeLibrary,
};
pub use encoder::{BufferPool, Encoder};
pub use kernel::{KernelId, TileKernel, TileOp, tile_kernel};
pub use params::{ParamStruct, Params};
pub use rten_tile::Language;
pub use tensor::{DataType, DimVec, Element, Tensor, checked_len};

/// Errors running operations on the GPU.
#[derive(Clone, Debug, PartialEq)]
pub enum GpuError {
    /// The shapes or other arguments of an operation are invalid.
    InvalidArgument(&'static str),

    /// The operation is valid, but not supported.
    Unsupported(&'static str),

    /// The backend's framework reported an error or is not available.
    Framework(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(details) => write!(f, "invalid argument: {details}"),
            Self::Unsupported(details) => write!(f, "unsupported: {details}"),
            Self::Framework(details) => write!(f, "GPU error: {details}"),
        }
    }
}

impl std::error::Error for GpuError {}
