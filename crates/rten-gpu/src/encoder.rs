use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

use crate::GpuError;
use crate::device::{Buffer, Commands, Device, Grid};
use crate::interface::{KernelDef, Params};
use crate::tensor::{Batch, DataType, Element, Tensor, as_bytes, checked_len};

/// Buffers for temporary values which can be reused by later operations.
///
/// A pool must only be used with one device.
#[derive(Debug, Default)]
pub struct BufferPool {
    buffers: Vec<PoolBuffer>,

    /// Number of times [`trim`](Self::trim) has been called.
    generation: u64,
}

#[derive(Debug)]
struct PoolBuffer {
    buffer: Arc<dyn Buffer>,

    /// Generation when the buffer was last used.
    last_used: u64,
}

/// Number of calls to [`BufferPool::trim`] that unused buffers are kept for.
const MAX_UNUSED_GENERATIONS: u64 = 8;

impl BufferPool {
    pub fn new() -> BufferPool {
        BufferPool::default()
    }

    /// Return true if there are no buffers in the pool.
    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }

    /// Return true if a buffer was allocated from this pool.
    fn contains(&self, buffer: &Arc<dyn Buffer>) -> bool {
        self.buffers
            .iter()
            .any(|pb| std::ptr::addr_eq(Arc::as_ptr(&pb.buffer), Arc::as_ptr(buffer)))
    }

    /// Return a buffer with at least the given size.
    ///
    /// The buffer may still be used by commands which have not completed, so it
    /// must only be modified by commands that run after them.
    pub fn alloc(
        &mut self,
        device: &dyn Device,
        byte_len: usize,
    ) -> Result<Arc<dyn Buffer>, GpuError> {
        // Find the smallest buffer which is large enough and no longer used by
        // any tensors, but don't waste a large buffer on a small tensor.
        let unused = self
            .buffers
            .iter_mut()
            .filter(|pb| Arc::strong_count(&pb.buffer) == 1)
            .filter(|pb| (byte_len..=byte_len.max(4096) * 2).contains(&pb.buffer.byte_len()))
            .min_by_key(|pb| pb.buffer.byte_len());
        if let Some(unused) = unused {
            // Pair with the release when other threads dropped their references.
            fence(Ordering::Acquire);
            unused.last_used = self.generation;
            return Ok(unused.buffer.clone());
        }

        let buffer = device.alloc(byte_len)?;
        self.buffers.push(PoolBuffer {
            buffer: buffer.clone(),
            last_used: self.generation,
        });
        Ok(buffer)
    }

    /// Free buffers which have not been used recently.
    ///
    /// This should be called after each use of a model. It allows buffers to be
    /// reused by later calls, but stops the pool growing if input sizes vary.
    pub fn trim(&mut self) {
        self.generation += 1;
        self.buffers
            .retain(|pb| self.generation - pb.last_used <= MAX_UNUSED_GENERATIONS);
    }
}

const NOT_COMPLETE: GpuError =
    GpuError::InvalidArgument("operations which write to the tensor have not completed");

/// Records operations to run on the GPU.
///
/// The results of operations can be used by later operations in the same encoder.
/// They can only be used by other encoders after calling [`finish`](Self::finish).
///
/// Operations run in the order they are recorded. The GPU can start running them
/// before [`finish`](Self::finish) is called.
pub struct Encoder<'a> {
    device: &'a dyn Device,

    // This is dropped before `pool` and `retained`, so that commands complete before
    // the buffers which they use are freed.
    pub(crate) commands: Box<dyn Commands + 'a>,
    pub(crate) pool: BufferPool,

    /// Buffers used by pending operations, which may not be kept alive by `pool`.
    retained: Vec<Arc<dyn Buffer>>,

    /// Operations recorded since the last call to [`finish`](Self::finish).
    batch: Batch,

    /// GPU time in seconds that has not been returned by [`finish`](Self::finish).
    unreported_time: f64,
}

impl<'a> Encoder<'a> {
    /// Start recording operations.
    ///
    /// Temporary buffers are allocated from `pool`. This can be retrieved for
    /// use by a later encoder with [`take_pool`](Self::take_pool).
    pub fn new(device: &'a dyn Device, pool: BufferPool) -> Result<Encoder<'a>, GpuError> {
        Ok(Encoder {
            device,
            commands: device.commands()?,
            pool,
            retained: Vec::new(),
            batch: Batch::default(),
            unreported_time: 0.,
        })
    }

    /// Set whether matrix multiplications can round their inputs to the TF32
    /// format, if this is faster.
    ///
    /// This is disabled by default, and has no effect if the backend doesn't
    /// support it.
    pub fn set_tf32(&mut self, enabled: bool) {
        self.commands.set_tf32(enabled);
    }

    /// Create a tensor by copying elements from `data`.
    ///
    /// Panics if the length of `data` does not match the shape.
    pub fn tensor<T: Element>(&mut self, data: &[T], shape: &[usize]) -> Result<Tensor, GpuError> {
        assert_eq!(Some(data.len()), checked_len(shape));
        // Safety: The buffer is kept alive by `pool` or `retained`.
        let buffer = unsafe { self.commands.upload(as_bytes(data), &mut self.pool) }?;
        if !self.pool.contains(&buffer) {
            self.retained.push(buffer.clone());
        }
        Ok(Tensor::from_buffer(
            buffer,
            T::DTYPE,
            shape,
            Some(self.batch.clone()),
        ))
    }

    /// Allocate a tensor for the output of an operation, which contains floats.
    ///
    /// The content is unspecified until an operation writes to it.
    pub(crate) fn alloc(&mut self, shape: &[usize]) -> Result<Tensor, GpuError> {
        let len = checked_len(shape).ok_or(GpuError::Unsupported("tensor is too large"))?;
        let dtype = DataType::Float32;
        let buffer = self.pool.alloc(self.device, len * dtype.size())?;
        Ok(Tensor::from_buffer(
            buffer,
            dtype,
            shape,
            Some(self.batch.clone()),
        ))
    }

    /// Prepare to record a command which uses some tensors.
    ///
    /// This keeps their buffers alive until the command has completed. It fails if a
    /// tensor is too large, is the result of an operation in another encoder which has
    /// not completed, or doesn't have the corresponding type in `dtypes`.
    pub(crate) fn use_tensors<const N: usize>(
        &mut self,
        tensors: [&Tensor; N],
        dtypes: [DataType; N],
    ) -> Result<(), GpuError> {
        for (tensor, dtype) in tensors.into_iter().zip(dtypes) {
            if tensor.dtype() != dtype {
                return Err(GpuError::Unsupported("tensor has unsupported type"));
            }
            // Kernels use 32-bit integers for the indices of elements.
            if tensor.max_index() > u32::MAX as usize {
                return Err(GpuError::Unsupported("tensor is too large"));
            }
            match tensor.pending_batch() {
                // The buffer is in `pool` or `retained`.
                Some(batch) if batch.is_same(&self.batch) => {}
                Some(_) => return Err(NOT_COMPLETE),
                None => self.retained.push(tensor.buffer().clone()),
            }
        }
        Ok(())
    }

    /// Record a kernel. This does nothing if the grid is empty, and fails if
    /// [`use_tensors`](Self::use_tensors) does.
    ///
    /// The kernel must only access elements of `tensors`, given `params` and `grid`.
    pub(crate) fn dispatch<P: Params, const N: usize>(
        &mut self,
        kernel: &KernelDef<P, N>,
        variant: i32,
        tensors: [&Tensor; N],
        params: &P,
        grid: Grid,
    ) -> Result<(), GpuError> {
        self.use_tensors(tensors, kernel.dtypes())?;
        let buffers = tensors.map(|tensor| tensor.data());
        // Safety: `use_tensors` keeps the buffers alive. Callers only pass parameters
        // for which the kernel's accesses are inside the tensors.
        unsafe { kernel.dispatch(self.commands.as_mut(), variant, buffers, params, grid) }
    }

    /// Set the label for operations recorded after this call.
    ///
    /// The time spent running labeled operations is available from
    /// [`take_timings`](Self::take_timings). Changing the label adds some
    /// overhead.
    pub fn set_label(&mut self, label: Option<u32>) {
        self.commands.set_label(label);
    }

    /// Return the label and GPU time in seconds of labeled operations which
    /// completed since the last call.
    ///
    /// A label can have multiple entries. Call [`finish`](Self::finish) first to
    /// include all operations recorded so far.
    pub fn take_timings(&mut self) -> Vec<(u32, f64)> {
        self.commands.take_timings()
    }

    /// Wait for the operations recorded so far to complete.
    ///
    /// More operations can be recorded afterwards. Returns the time the GPU spent
    /// running operations since the last call, in seconds.
    pub fn finish(&mut self) -> Result<f64, GpuError> {
        self.wait()?;
        Ok(std::mem::take(&mut self.unreported_time))
    }

    /// Wait for the operations recorded so far, and update `unreported_time`.
    fn wait(&mut self) -> Result<(), GpuError> {
        self.unreported_time += self.commands.finish()?;
        self.retained.clear();
        std::mem::take(&mut self.batch).set_complete();
        Ok(())
    }

    /// Append the elements of a tensor to `dest` in row-major order.
    ///
    /// This waits for the operations recorded so far. It fails if the tensor has a
    /// different type, or is the result of an operation in another encoder which has not
    /// completed.
    ///
    /// Panics if the tensor is not contiguous.
    pub fn read<T: Element>(&mut self, tensor: &Tensor, dest: &mut Vec<T>) -> Result<(), GpuError> {
        assert!(tensor.is_contiguous());
        if tensor.dtype() != T::DTYPE {
            return Err(GpuError::InvalidArgument("tensor has a different type"));
        }
        if tensor
            .pending_batch()
            .is_some_and(|batch| !batch.is_same(&self.batch))
        {
            return Err(NOT_COMPLETE);
        }
        // Wait here, because `Commands::read` discards the time spent on operations.
        self.wait()?;
        let len = tensor.len();
        dest.reserve(len);
        let uninit = &mut dest.spare_capacity_mut()[..len];
        // Safety: `uninit` is valid for this many bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                uninit.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                size_of_val(uninit),
            )
        };
        map_pages(bytes);
        self.commands.read(tensor.data(), bytes)?;
        // Safety: `read` initialized the elements, and `Element` types can have
        // any bit pattern.
        unsafe { dest.set_len(dest.len() + len) };
        Ok(())
    }

    /// Wait for operations which have been submitted to complete and return the
    /// buffer pool.
    ///
    /// Operations which have not been submitted may be discarded. Call
    /// [`finish`](Self::finish) first if their results are needed.
    ///
    /// The encoder continues with an empty pool.
    pub fn take_pool(&mut self) -> BufferPool {
        self.commands.cancel();
        self.retained.clear();
        // Results of operations which were discarded can't be used.
        self.batch = Batch::default();
        std::mem::take(&mut self.pool)
    }
}

/// Map the pages of newly allocated memory, before it is used as the destination
/// of a copy from the GPU.
///
/// This is much faster than mapping pages during the copy. If the GPU does the
/// copy, a page fault can take tens of microseconds.
fn map_pages(memory: &mut [MaybeUninit<u8>]) {
    const PAGE_SIZE: usize = 4096;

    // Use huge pages for large buffers, so there are fewer to map.
    #[cfg(target_os = "linux")]
    {
        const MIN_HUGE_PAGES_SIZE: usize = 4 * 1024 * 1024;
        if memory.len() >= MIN_HUGE_PAGES_SIZE {
            let start = memory.as_mut_ptr();
            let offset = start.align_offset(PAGE_SIZE);
            let len = (memory.len() - offset) / PAGE_SIZE * PAGE_SIZE;
            // Safety: The range is inside `memory`. This doesn't change its
            // contents.
            //
            // Errors are ignored because this is only an optimization.
            unsafe { libc::madvise(start.add(offset).cast(), len, libc::MADV_HUGEPAGE) };
        }
    }

    for page in memory.chunks_mut(PAGE_SIZE) {
        // Safety: `page` is not empty. The write is volatile so it is not removed.
        unsafe { page.as_mut_ptr().write_volatile(MaybeUninit::new(0)) };
    }
}
