//! The parts of rten's GPU support which are the same for all types of GPU.
//!
//! This crate has no knowledge of rten's graphs or operators. Backends such as
//! rten-metal and rten-cuda implement the [`Device`] and [`Commands`] traits,
//! which compile and run the kernels that are used by [`OpEncoder`].
//!
//! To run kernels:
//!
//! 1. Connect to a [`Device`] and upload data using `device.tensor(...)`.
//! 2. Create an [`OpEncoder`] and call its methods to record operations. Each
//!    returns a [`Tensor`] for the result, whose content is not available yet.
//! 3. Call [`OpEncoder::read`] to wait for the operations to complete and get the
//!    results.
//!
//! Tensors are strided views of buffers, so operations which only change the
//! layout, such as [`Tensor::permute`], don't use the GPU.

use std::fmt;

mod conv;
mod device;
mod elementwise;
mod encoder;
mod kernels;
mod matmul;
mod metal;
mod op_encoder;
mod params;
mod pending;
mod tensor;
#[cfg(feature = "testing")]
pub mod testing;
mod tiles;
pub mod util;
mod winograd;

pub use device::{
    BlasLayout, BlasMatMul, BlasMatrix, Buffer, BufferSlice, Commands, Device, Grid, NativeKernel,
    NativeLibrary,
};
pub use elementwise::{BinaryOp, UnaryOp};
pub use encoder::{BufferPool, Encoder};
pub use kernels::{Direction, PoolOp, ReduceOp, ResizeAxis, Window};
pub use op_encoder::OpEncoder;
pub use params::{ParamStruct, Params};
pub use rten_tile::Language;
pub use tensor::{DataType, Element, Tensor};
#[cfg(feature = "testing")]
pub use tiles::TileMatMul;
#[cfg(feature = "testing")]
pub use tiles::tile_kernel_variants;
pub use tiles::{KernelId, TileKernel};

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
