use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

use smallvec::SmallVec;

use crate::GpuError;
use crate::device::{Buffer, BufferSlice, Commands, Device, Grid};
use crate::elementwise::UnaryOp;
use crate::matmul::MatMulMethod;
use crate::pending::{Computation, PendingOp};
use crate::tensor::{Batch, DataType, Element, Tensor, as_bytes, checked_len};
use crate::tiles::{TileOp, tile_kernel};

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

/// Records commands for operations which use temporary buffers, or have several
/// implementations.
pub(crate) struct Recorder<'a> {
    pub device: &'a dyn Device,
    pub commands: &'a mut dyn Commands,
    pub pool: &'a mut BufferPool,
    pub matmul_method: MatMulMethod,

    /// Whether matrix multiplications can use TF32. See [`Encoder::set_tf32`].
    pub tf32: bool,
}

impl Recorder<'_> {
    /// Allocate a temporary buffer from the pool.
    pub fn alloc(&mut self, byte_len: usize) -> Result<Arc<dyn Buffer>, GpuError> {
        self.pool.alloc(self.device, byte_len)
    }
}

/// Maximum number of operations to keep in [`Encoder::pending`].
///
/// These keep the buffers for their inputs in use.
const MAX_PENDING_OPS: usize = 8;

const NOT_COMPLETE: GpuError =
    GpuError::InvalidArgument("operations which write to the tensor have not completed");

/// Records operations to run on the GPU.
///
/// The results of operations can be used by later operations in the same encoder.
/// They can only be used by other encoders after calling [`finish`](Self::finish).
///
/// Operations behave as if they run in the order they are recorded. The GPU can start running them
/// before [`finish`](Self::finish) is called.
pub struct Encoder<'a> {
    device: &'a dyn Device,

    // This is dropped before `pool` and `retained`, so that commands complete before
    // the buffers which they use are freed.
    pub(crate) commands: Box<dyn Commands + 'a>,
    pub(crate) pool: BufferPool,

    /// Buffers used by pending operations, which may not be kept alive by `pool`.
    retained: Vec<Arc<dyn Buffer>>,

    /// Operations which have not been passed to `commands` yet, so that later operations
    /// can be combined with them.
    ///
    /// These don't depend on each other. They are passed to `commands` before recording an
    /// operation that depends on them.
    pub(crate) pending: Vec<PendingOp>,

    pub(crate) matmul_method: MatMulMethod,
    tf32: bool,

    /// Label for operations which are recorded next.
    label: Option<u32>,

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
            pending: Vec::new(),
            matmul_method: MatMulMethod::for_language(device.language()),
            tf32: false,
            label: None,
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
        self.tf32 = enabled;
    }

    /// Return the operations which are waiting to be recorded, and a recorder for them.
    fn recorder(&mut self) -> (&mut Vec<PendingOp>, Recorder<'_>) {
        let recorder = Recorder {
            device: self.device,
            commands: self.commands.as_mut(),
            pool: &mut self.pool,
            matmul_method: self.matmul_method,
            tf32: self.tf32,
        };
        (&mut self.pending, recorder)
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

    /// Prepare to record a command which uses a tensor.
    ///
    /// This keeps its buffer alive until the command has completed. It fails if the tensor
    /// is too large, is the result of an operation in another encoder which has not
    /// completed, or doesn't have the given type.
    pub(crate) fn use_tensor(&mut self, tensor: &Tensor, dtype: DataType) -> Result<(), GpuError> {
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
        Ok(())
    }

    /// Record a kernel. This does nothing if the grid is empty, and fails if
    /// [`use_tensor`](Self::use_tensor) does.
    ///
    /// The kernel must only access elements of the tensors, given `params` and `grid`.
    pub(crate) fn dispatch<K: TileOp>(
        &mut self,
        op: &K,
        inputs: &[&Tensor],
        output: &Tensor,
        params: &K::Params,
        grid: Grid,
    ) -> Result<(), GpuError> {
        self.record_dependencies(inputs, output)?;
        let tensors = || inputs.iter().copied().chain([output]);
        for (tensor, dtype) in tensors().zip(tile_kernel(op).dtypes()) {
            self.use_tensor(tensor, *dtype)?;
        }
        let buffers: SmallVec<BufferSlice, 5> = tensors().map(|tensor| tensor.data()).collect();
        // Safety: `use_tensor` checked the types and keeps the buffers alive.
        unsafe { (self.commands.as_mut()).dispatch_op(op, &buffers, params, grid) }
    }

    /// Record an operation, but wait before passing it to the backend if it could be
    /// combined with a later one.
    ///
    /// Fails if [`use_tensor`](Self::use_tensor) does.
    pub(crate) fn defer(&mut self, computation: Computation, out: &Tensor) -> Result<(), GpuError> {
        self.defer_op(PendingOp::new(computation, out.clone(), self.label))
    }

    /// Record an operation. See [`defer`](Self::defer).
    pub(crate) fn defer_op(&mut self, op: PendingOp) -> Result<(), GpuError> {
        let inputs: Vec<&Tensor> = op.inputs().collect();
        self.record_dependencies(&inputs, &op.out)?;
        for tensor in inputs.into_iter().chain([&op.out]) {
            self.use_tensor(tensor, DataType::Float32)?;
        }
        if !op.can_combine() {
            // Safety: `use_tensor` keeps the buffers alive.
            return unsafe { op.record(&mut self.recorder().1) };
        }
        self.pending.push(op);
        if self.pending.len() > MAX_PENDING_OPS {
            self.record_pending(|index, _| index == 0)?;
        }
        Ok(())
    }

    /// Pass pending operations to the backend which must run before an operation that
    /// reads `inputs` and writes to `output`.
    fn record_dependencies(&mut self, inputs: &[&Tensor], output: &Tensor) -> Result<(), GpuError> {
        self.record_pending(|_, op| op.must_run_before(inputs, output))
    }

    /// Pass pending operations to the backend for which a function returns true, given
    /// their index.
    fn record_pending(
        &mut self,
        mut should_record: impl FnMut(usize, &PendingOp) -> bool,
    ) -> Result<(), GpuError> {
        let mut index = 0;
        let (pending, mut recorder) = self.recorder();
        let ready = pending.extract_if(.., |op| {
            index += 1;
            should_record(index - 1, op)
        });
        for op in ready {
            recorder.commands.set_label(op.label);
            // Safety: `defer` called `use_tensor`, which keeps the buffers alive.
            unsafe { op.record(&mut recorder) }.map_err(|err| match err {
                // Callers would think that a later operation is unsupported.
                GpuError::Unsupported(details) => GpuError::Framework(details.to_string()),
                err => err,
            })?;
        }
        self.commands.set_label(self.label);
        Ok(())
    }

    /// Apply an operation to each element of a tensor whose content is not needed
    /// afterwards.
    ///
    /// This is the same as [`unary`](Self::unary), except that it can overwrite `a` and
    /// any tensors which share its buffer. It is faster if it can be combined with the
    /// operation that computes `a`. This requires that no other operations have used `a`,
    /// and few were recorded in between.
    pub fn unary_overwrite(&mut self, op: UnaryOp, a: &Tensor) -> Result<Tensor, GpuError> {
        let is_combined = self
            .pending
            .iter_mut()
            .any(|pending| pending.set_activation(op, a));
        if is_combined {
            return Ok(a.clone());
        }
        self.unary(op, a)
    }

    /// Set the label for operations recorded after this call.
    ///
    /// The time spent running labeled operations is available from
    /// [`take_timings`](Self::take_timings). If operations are combined, this uses the
    /// label of the first one. Changing the label adds some
    /// overhead.
    pub fn set_label(&mut self, label: Option<u32>) {
        self.label = label;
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
        self.record_pending(|_, _| true)?;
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
        self.pending.clear();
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
