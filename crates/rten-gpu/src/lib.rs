//! The parts of rten's GPU support which are the same for all types of GPU.
//!
//! This crate has no knowledge of rten's graphs or operators. Backends such as
//! rten-metal and rten-cuda implement the [`Device`] and [`Commands`] traits,
//! and provide the kernels that are used by [`Encoder`].
//!
//! To run kernels:
//!
//! 1. Connect to a [`Device`] and upload data using `device.tensor(...)`.
//! 2. Create an [`Encoder`] and call its methods to record operations. Each
//!    returns a [`Tensor`] for the result, whose content is not available yet.
//! 3. Call [`Encoder::read`] to wait for the operations to complete and get the
//!    results.
//!
//! Tensors are strided views of buffers, so operations which only change the
//! layout, such as [`Tensor::permute`], don't use the GPU.

use std::fmt;

mod device;
mod elementwise;
mod encoder;
mod interface;
mod kernels;
mod pending;
mod rows;
mod tensor;
#[cfg(feature = "testing")]
pub mod testing;
mod tiles;
pub mod util;
pub mod winograd;

pub use device::{
    Attention, Buffer, BufferSlice, Commands, Conv, Device, Grid, Kernel, MatMul, MatMulBias,
};
pub use elementwise::{BinaryOp, N_ARGS, UnaryOp};
pub use encoder::{BufferPool, Encoder};
pub use interface::{
    AttentionParams, BufferType, KernelSignature, MatMulParams, Params, WindowParams,
    kernel_signatures, params_source,
};
#[cfg(feature = "testing")]
pub use interface::{wgsl_header, wgsl_sources};
pub use kernels::{Direction, MAX_DIMS, PoolOp, ResizeAxis, Window};
pub use rows::ReduceOp;
pub use rten_tile::Language;
pub use tensor::{DataType, Element, Tensor};
#[cfg(feature = "testing")]
pub use tiles::tile_kernel_variants;
pub use tiles::{TileKernel, TileMatMul, tile_kernel};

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
