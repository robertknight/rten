//! Interfaces that are implemented by each backend.

use std::any::Any;
use std::fmt::Debug;
use std::mem::MaybeUninit;
use std::sync::Arc;

use rten_tile::Language;

use crate::GpuError;
use crate::encoder::BufferPool;
use crate::tensor::{Element, Tensor, as_bytes, checked_len};
use crate::tiles::TileKernel;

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
}

impl<'a> BufferSlice<'a> {
    /// Return the part of this slice after the first `byte_len` bytes.
    pub(crate) fn offset(self, byte_len: usize) -> BufferSlice<'a> {
        BufferSlice {
            byte_offset: self.byte_offset + byte_len,
            ..self
        }
    }

    /// Return the buffer as the type used by a backend.
    ///
    /// Panics if the buffer was created by a different backend.
    pub fn downcast<B: Buffer>(&self) -> &'a B {
        self.buffer.downcast()
    }
}

/// A connection to a GPU.
///
/// # Safety
///
/// Buffers must not be used by anything else when they are allocated, and must be
/// initialized if they are created from data.
pub unsafe trait Device: Debug + Send + Sync {
    /// Return the name of the GPU.
    fn name(&self) -> String;

    /// Return the language of the kernels that the device runs.
    fn language(&self) -> Language;

    /// Allocate a buffer with at least the given size, which can be zero.
    ///
    /// The content is unspecified.
    fn alloc(&self, byte_len: usize) -> Result<Arc<dyn Buffer>, GpuError>;

    /// Allocate a buffer and copy `data`, which can be empty, to the start of it.
    fn alloc_with_data(&self, data: &[u8]) -> Result<Arc<dyn Buffer>, GpuError>;

    /// Start recording commands.
    fn commands(&self) -> Result<Box<dyn Commands + '_>, GpuError>;
}

impl dyn Device + '_ {
    /// Create a tensor by copying elements from `data`.
    ///
    /// Panics if the length of `data` does not match the shape.
    pub fn tensor<T: Element>(&self, data: &[T], shape: &[usize]) -> Result<Tensor, GpuError> {
        assert_eq!(Some(data.len()), checked_len(shape));
        let buffer = self.alloc_with_data(as_bytes(data))?;
        Ok(Tensor::from_buffer(buffer, T::DTYPE, shape, None))
    }
}

/// Describes how the work done by a kernel is divided.
///
/// A grid is empty if any of its sizes are zero, except for `row_len`. Kernels
/// don't run if the grid is empty, so it must cover everything that they write.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Grid {
    /// Each thread computes one element of a grid with this width, height and
    /// depth.
    Elements([usize; 3]),

    /// A group of threads works together on each row. Rows can have a length of
    /// zero.
    Rows { count: usize, row_len: usize },

    /// A group of `threads` threads computes each tile in a batch of matrices.
    ///
    /// `count` is the number of tiles in the columns and rows of each matrix, and the number
    /// of matrices.
    Tiles { count: [usize; 3], threads: usize },
}

/// Source of kernels which are written in the language of a type of GPU, instead of using
/// rten-tile.
///
/// The source can use the definitions that [`Language`] lists. In Metal, the function constant
/// with index 1 is an `int` which is set to [`NativeKernel::variant`].
#[derive(Debug)]
pub struct NativeLibrary {
    /// Return the source. This is only called when compiling it.
    pub source: fn() -> String,
}

/// Identifies a kernel in a [`NativeLibrary`].
#[derive(Copy, Clone, Debug)]
pub struct NativeKernel {
    pub library: &'static NativeLibrary,

    /// Name of the function.
    pub name: &'static str,

    /// Selects between versions of the kernel. The meaning is specific to each kernel.
    pub variant: i32,
}

/// Describes how a matrix is stored, in the way that BLAS libraries use.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BlasLayout {
    /// If true, the elements of each column are contiguous. Otherwise those of each row are.
    pub transposed: bool,

    /// Offset between rows, or columns if `transposed` is true. This is at least the
    /// number of elements in each, and is not zero.
    pub leading_dim: usize,
}

/// An input of a [`BlasMatMul`].
#[derive(Copy, Clone)]
pub struct BlasMatrix<'a> {
    pub data: BufferSlice<'a>,
    pub layout: BlasLayout,

    /// Offset between matrices in the batch, in elements.
    pub batch_stride: usize,
}

/// A batch of matrix multiplications which compute `out = a @ b * alpha`.
///
/// The output is written contiguously, and is filled with zeros if the depth is zero. Other
/// sizes are not zero.
#[derive(Copy, Clone)]
pub struct BlasMatMul<'a> {
    pub a: BlasMatrix<'a>,
    pub b: BlasMatrix<'a>,
    pub out: BufferSlice<'a>,
    pub alpha: f32,
    pub rows: usize,
    pub cols: usize,
    pub depth: usize,
    pub batch: usize,

    /// Allow inputs to be rounded to the TF32 format, if this is faster.
    pub tf32: bool,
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
    /// contains the kernel's parameter struct. The kernel only writes to the last buffer.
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
        kernel: &TileKernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: Grid,
    ) -> Result<(), GpuError>;

    /// Run a kernel which is written in the language returned by [`Device::language`].
    ///
    /// The arguments are the same as for [`dispatch`](Self::dispatch). Fails if the backend
    /// doesn't support this.
    ///
    /// # Safety
    ///
    /// The requirements are the same as for [`dispatch`](Self::dispatch), and the kernel must
    /// only write to the last buffer.
    unsafe fn dispatch_native(
        &mut self,
        _kernel: &NativeKernel,
        _buffers: &[BufferSlice],
        _params: &[u8],
        _grid: Grid,
    ) -> Result<(), GpuError> {
        Err(GpuError::Unsupported("native kernels"))
    }

    /// Multiply matrices using a BLAS library. Fails if there isn't one.
    ///
    /// # Safety
    ///
    /// The requirements for buffers are the same as for [`dispatch`](Self::dispatch). The
    /// matrices must be inside the buffers.
    unsafe fn blas_matmul(&mut self, _op: &BlasMatMul) -> Result<(), GpuError> {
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
