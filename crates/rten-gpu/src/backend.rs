//! Interfaces that each backend implements, and utilities for implementing them.
//!
//! A backend implements these traits:
//!
//! - [`Device`](crate::Device) is a connection to a GPU. It allocates buffers, and chooses the
//!   [`KernelFormat`] of the kernels that it runs.
//! - [`Buffer`] is memory that the GPU can access.
//! - [`Commands`] records commands and submits them to the GPU. Its main method is
//!   [`dispatch`](Commands::dispatch), which runs a kernel.
//!
//! Kernels are passed to a backend as a [`CachedKernel`], which can generate the code for each
//! format. The backend compiles this code when the kernel is first used, and stores the result using
//! its [`KernelId`].
//!
//! The other types help with parts that several backends have in common: copying data to the GPU
//! ([`Staging`]), measuring the time spent on commands ([`Timer`]) and writing the code of kernels
//! to files for debugging ([`dump_shader`]).

use std::any::Any;
use std::fmt::Debug;
use std::mem::MaybeUninit;
use std::sync::Arc;

use crate::blas::BlasMatMul;
use crate::{BufferPool, GpuError};

mod dump;
mod staging;
mod timer;

pub use crate::kernel::{CachedKernel, KernelId, ThreadGrid};
pub use dump::{ShaderCode, dump_shader};
pub use rten_gpu_kernel::backend::Language;
pub use staging::{HostMemory, Staging};
pub use timer::Timer;

/// Memory that the GPU can access.
pub trait Buffer: Any + Debug + Send + Sync {
    /// Return the size of the buffer. This can be larger than the size that was
    /// requested.
    fn byte_len(&self) -> usize;
}

impl dyn Buffer + '_ {
    /// Return the buffer as the type used by a backend.
    ///
    /// Panics if the buffer was created by a different backend.
    pub fn downcast<B: Buffer>(&self) -> &B {
        let buffer: &dyn Any = self;
        buffer
            .downcast_ref()
            .expect("buffer should be from the same backend")
    }
}

/// The part of a buffer from an offset to the end.
#[derive(Copy, Clone)]
pub struct BufferSlice<'a> {
    pub buffer: &'a dyn Buffer,

    /// Offset of the first element. This must be a multiple of the element size,
    /// which is 4 bytes for all types.
    pub byte_offset: usize,

    /// Size of the slice in bytes.
    pub byte_len: usize,
}

impl<'a> BufferSlice<'a> {
    /// Return the buffer as the type used by a backend.
    ///
    /// Panics if the buffer was created by a different backend.
    pub fn downcast<B: Buffer>(&self) -> &'a B {
        self.buffer.downcast()
    }
}

/// The format that a device needs kernels to have.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum KernelFormat {
    /// The device runs recorded kernels without translating them.
    Recorded,

    /// Source code, from [`CachedKernel::to_source`].
    Source(Language),

    /// SPIR-V, from `CachedKernel::to_spirv`. This requires the `spirv` feature.
    SpirV,
}

/// Records commands and submits them to the GPU.
///
/// Commands behave as if they run one at a time, in the order that they are
/// recorded. They can start running at any time. Errors which happen while they
/// run are reported by [`finish`](Self::finish).
///
/// # Safety
///
/// Callers rely on these properties to avoid undefined behavior:
///
/// - Commands only access the buffers that they are given and those which are
///   allocated by the implementation.
/// - Submitted commands have completed after a successful call to
///   [`finish`](Self::finish), and after calling [`cancel`](Self::cancel) or dropping
///   this.
/// - A successful call to [`read`](Self::read) initializes the destination.
pub unsafe trait Commands {
    /// Copy data, which can be empty, to the GPU.
    ///
    /// The new buffer can be used by commands which are recorded after this. It
    /// is allocated from `pool` if the copy happens in order with other
    /// commands, or is a new buffer otherwise.
    ///
    /// # Safety
    ///
    /// Until the copy has completed, the new buffer must not be freed or used by other
    /// [`Commands`], including to [`read`](Self::read) it.
    unsafe fn upload(
        &mut self,
        data: &[u8],
        pool: &mut BufferPool,
    ) -> Result<Arc<dyn Buffer>, GpuError>;

    /// Run a kernel. This does nothing if the grid is empty.
    ///
    /// The buffers are the kernel's first arguments, followed by `params`, which
    /// contains the kernel's parameter struct. This is not an argument if
    /// [`CachedKernel::has_params`] returns false. The kernel only writes to the last buffer.
    ///
    /// # Safety
    ///
    /// - Until the command has completed, buffers must not be freed. If it writes to a
    ///   buffer, other [`Commands`] must not use that buffer, including to
    ///   [`read`](Self::read) it. If it reads a buffer, other [`Commands`] must not
    ///   write to that buffer.
    /// - The number and types of buffers, and the type of `params`, must match the
    ///   kernel.
    /// - Elements that the kernel accesses, given `params` and the grid, must be inside
    ///   the buffers.
    unsafe fn dispatch(
        &mut self,
        kernel: &CachedKernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: ThreadGrid,
    ) -> Result<(), GpuError>;

    /// Multiply matrices using a BLAS library. Fails if there isn't one.
    ///
    /// # Safety
    ///
    /// The requirements for buffers are the same as for [`dispatch`](Self::dispatch). The
    /// matrices must be inside the buffers, and the output must not overlap an input.
    unsafe fn blas_matmul(
        &mut self,
        _op: &BlasMatMul,
        _inputs: [BufferSlice; 2],
        _output: BufferSlice,
    ) -> Result<(), GpuError> {
        Err(GpuError::Unsupported("BLAS"))
    }

    /// Set the label for commands recorded after this call.
    fn set_label(&mut self, label: Option<u32>);

    /// Wait for the commands recorded so far to complete.
    ///
    /// Returns the time that the GPU spent on them, in seconds.
    fn finish(&mut self) -> Result<f64, GpuError>;

    /// Wait for commands which have been submitted to complete. Other commands may
    /// be discarded.
    fn cancel(&mut self);

    /// Return the label and GPU time in seconds of labeled commands which
    /// completed since the last call.
    fn take_timings(&mut self) -> Vec<(u32, f64)>;

    /// Copy data from the GPU, after waiting for the commands recorded so far.
    ///
    /// This initializes all of `dest` if it succeeds, and does nothing if `dest` is
    /// empty. The time that the GPU spent on the commands is not returned by later
    /// calls to [`finish`](Self::finish), so call that first if it is needed.
    ///
    /// Panics if `dest` is larger than `src`.
    fn read(&mut self, src: BufferSlice, dest: &mut [MaybeUninit<u8>]) -> Result<(), GpuError>;
}
