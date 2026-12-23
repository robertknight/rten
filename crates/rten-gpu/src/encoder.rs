use std::mem::MaybeUninit;
use std::sync::Arc;

use crate::GpuError;
use crate::device::{Buffer, Commands, Device, Grid};
use crate::interface::{KernelDef, Params};
use crate::tensor::{Element, Tensor, as_bytes};

/// Buffers for temporary values which can be reused by later operations.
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

/// Records operations to run on the GPU.
///
/// Operations run in the order they are recorded. The GPU can start running them
/// before [`finish`](Self::finish) is called.
pub struct Encoder<'a> {
    device: &'a dyn Device,

    // This is dropped before `pool`, so that commands which use the pool's
    // buffers complete before they are freed.
    pub(crate) commands: Box<dyn Commands + 'a>,
    pub(crate) pool: BufferPool,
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
        assert_eq!(data.len(), shape.iter().product::<usize>());
        let buffer = self.commands.upload(as_bytes(data), &mut self.pool)?;
        Ok(Tensor::from_buffer(buffer, shape))
    }

    /// Allocate a tensor for the output of an operation.
    ///
    /// The content is unspecified until an operation writes to it.
    pub(crate) fn alloc(&mut self, shape: &[usize]) -> Result<Tensor, GpuError> {
        let len: usize = shape.iter().product();
        let buffer = self.pool.alloc(self.device, len * size_of::<f32>())?;
        Ok(Tensor::from_buffer(buffer, shape))
    }

    /// Record a kernel. This does nothing if the grid is empty, and fails if a tensor is
    /// too large.
    pub(crate) fn dispatch<P: Params, const N: usize>(
        &mut self,
        kernel: &KernelDef<P, N>,
        variant: i32,
        tensors: [&Tensor; N],
        params: &P,
        grid: Grid,
    ) -> Result<(), GpuError> {
        let is_empty = match grid {
            Grid::Elements(size) => size.contains(&0),
            Grid::Rows { count, .. } => count == 0,
        };
        if is_empty {
            return Ok(());
        }
        // Kernels use 32-bit integers for the indices of elements.
        if tensors
            .iter()
            .any(|tensor| tensor.max_index() > u32::MAX as usize)
        {
            return Err(GpuError::Unsupported("tensor is too large"));
        }
        let buffers = tensors.map(|tensor| tensor.data());
        kernel.dispatch(self.commands.as_mut(), variant, buffers, params, grid)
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
    /// More operations can be recorded afterwards. Returns the time the GPU
    /// spent running the operations, in seconds.
    pub fn finish(&mut self) -> Result<f64, GpuError> {
        self.commands.finish()
    }

    /// Append the elements of a tensor to `dest` in row-major order.
    ///
    /// Operations which write to the tensor must have completed, by calling
    /// [`finish`](Self::finish).
    ///
    /// Panics if the tensor is not contiguous.
    pub fn read<T: Element>(&mut self, tensor: &Tensor, dest: &mut Vec<T>) -> Result<(), GpuError> {
        assert!(tensor.is_contiguous());
        let len = tensor.len();
        if len == 0 {
            return Ok(());
        }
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

    /// Discard operations which have not been submitted, wait for the others and
    /// return the buffer pool.
    ///
    /// The encoder continues with an empty pool.
    pub fn take_pool(&mut self) -> BufferPool {
        self.commands.cancel();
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
