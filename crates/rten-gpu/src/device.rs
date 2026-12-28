//! Interfaces that are implemented by each backend.

use std::any::Any;
use std::fmt::Debug;
use std::mem::MaybeUninit;
use std::sync::Arc;

use crate::GpuError;
use crate::elementwise::UnaryOp;
use crate::encoder::BufferPool;
use crate::interface::{AttentionParams, MatMulParams, WindowParams};
use crate::tensor::{Element, Tensor, as_bytes, checked_len};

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

/// Identifies a kernel.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Kernel {
    pub name: &'static str,

    /// Selects between versions of the kernel. The meaning is specific to each
    /// kernel.
    pub variant: i32,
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

/// Contiguous values to add to the output of a matrix multiplication. These are the
/// same for every matrix in the batch.
#[derive(Copy, Clone)]
pub enum MatMulBias<'a> {
    /// Contains an element to add to each row.
    Rows(BufferSlice<'a>),

    /// Contains an element to add to each column.
    Columns(BufferSlice<'a>),
}

/// A batch of matrix multiplications which compute
/// `out = activation(a @ b * alpha + bias + addend)`.
///
/// The output is written contiguously. If the depth is zero, `a @ b` is filled with
/// zeros.
#[derive(Copy, Clone)]
pub struct MatMul<'a> {
    pub a: BufferSlice<'a>,
    pub b: BufferSlice<'a>,
    pub out: BufferSlice<'a>,

    pub bias: Option<MatMulBias<'a>>,

    /// Contiguous tensor with the same shape as the output, which is added to it before
    /// applying the activation.
    pub addend: Option<BufferSlice<'a>>,

    /// Operation to apply to the output, or [`UnaryOp::Identity`] if there isn't one.
    pub activation: UnaryOp,
    pub params: MatMulParams,
}

/// A 2D convolution.
///
/// The input and weights must be contiguous, and the output is written
/// contiguously. The number of weights must fit in a `u32`.
#[derive(Copy, Clone)]
pub struct Conv<'a> {
    pub input: BufferSlice<'a>,
    pub weights: BufferSlice<'a>,
    pub out: BufferSlice<'a>,

    /// Contiguous values to add to each output channel. This must be `None` if there
    /// are several groups.
    pub bias: Option<BufferSlice<'a>>,

    /// Contiguous tensor with the same shape as the output, which is added to it before
    /// applying the activation.
    pub addend: Option<BufferSlice<'a>>,

    /// Operation to apply to the output, or [`UnaryOp::Identity`] if there isn't one.
    pub activation: UnaryOp,
    pub batch: u32,

    /// Number of groups. This must not be zero, and must divide the number of input
    /// and output channels.
    pub groups: u32,
    pub params: WindowParams,
}

/// A batch of attention operations, which compute
/// `out = softmax(q @ k * scale + bias) @ v * out_scale`.
///
/// The output is written contiguously. No dimensions are empty.
#[derive(Copy, Clone)]
pub struct Attention<'a> {
    pub q: BufferSlice<'a>,
    pub k: BufferSlice<'a>,
    pub v: BufferSlice<'a>,
    pub out: BufferSlice<'a>,

    /// Values to add to the scores, which can be negative infinity.
    pub bias: Option<BufferSlice<'a>>,

    /// If true, the output is zero for rows where all scores are negative infinity.
    /// Otherwise it is NaN.
    pub flush_nans: bool,
    pub params: AttentionParams,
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
        kernel: Kernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: Grid,
    ) -> Result<(), GpuError>;

    /// Return true if [`matmul`](Self::matmul) supports matrices with a given
    /// size and `[row, column]` strides.
    fn supports_matrix(&self, rows: usize, cols: usize, strides: [usize; 2]) -> bool;

    /// Multiply matrices. This does nothing if the output is empty.
    ///
    /// Fails if [`supports_matrix`](Self::supports_matrix) returns false for an
    /// input. Temporary buffers can be allocated from `pool`.
    ///
    /// # Safety
    ///
    /// The requirements for buffers are the same as for [`dispatch`](Self::dispatch).
    /// The matrices and bias must be inside the buffers. `pool` must not be dropped until the
    /// command has completed.
    unsafe fn matmul(&mut self, op: &MatMul, pool: &mut BufferPool) -> Result<(), GpuError>;

    /// Compute a convolution. This does nothing if the output is empty.
    ///
    /// Temporary buffers can be allocated from `pool`.
    ///
    /// # Safety
    ///
    /// The requirements for buffers are the same as for [`dispatch`](Self::dispatch).
    /// The input, weights, output and bias must be inside the buffers. `pool` must not
    /// be dropped until the command has completed.
    unsafe fn conv(&mut self, op: &Conv, pool: &mut BufferPool) -> Result<(), GpuError>;

    /// Return true if [`attention`](Self::attention) is supported for inputs with the given
    /// layout, and is expected to be faster than separate operations.
    fn use_attention(&self, _params: &AttentionParams) -> bool {
        false
    }

    /// Compute attention.
    ///
    /// Fails if [`use_attention`](Self::use_attention) returns false.
    ///
    /// # Safety
    ///
    /// The requirements for buffers are the same as for [`dispatch`](Self::dispatch).
    /// The inputs, output and bias must be inside the buffers.
    unsafe fn attention(&mut self, _op: &Attention) -> Result<(), GpuError> {
        Err(GpuError::Unsupported("attention"))
    }

    /// Set whether [`matmul`](Self::matmul) can round its inputs to the TF32 format,
    /// if this is faster.
    ///
    /// This is disabled by default, and has no effect if the backend doesn't
    /// support it.
    fn set_tf32(&mut self, _enabled: bool) {}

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
