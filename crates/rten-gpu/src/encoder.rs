use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

use rten_gpu_kernel::KernelTemplate;
use rten_gpu_kernel::args::{InputValues, Inputs, Params};
use smallvec::SmallVec;

use crate::GpuError;
use crate::device::{BlasMatMul, Buffer, BufferSlice, Commands, Device, Grid};
use crate::kernel::{DynKernelTemplate, recorded_kernel};
use crate::tensor::{Batch, DataType, Element, Tensor, as_bytes, checked_len};

/// A tensor for each input of a kernel.
pub type InputTensors<'t, K> = <<K as KernelTemplate>::Inputs as Inputs>::Values<&'t Tensor>;

/// A kernel, with the inputs and parameters to run it with.
///
/// This doesn't depend on the type of the kernel, so code which uses it is only compiled once.
pub struct KernelCall<'a> {
    template: &'a dyn DynKernelTemplate,

    /// The tensor for each input, or `None` for optional inputs which are missing.
    inputs: SmallVec<Option<&'a Tensor>, 5>,

    /// The bytes of the kernel's parameters.
    params: &'a [u8],
}

impl<'a> KernelCall<'a> {
    pub fn new<K: KernelTemplate>(
        template: &'a K,
        inputs: InputTensors<'a, K>,
        params: &'a K::Params,
    ) -> KernelCall<'a> {
        KernelCall {
            template,
            inputs: inputs.values().collect(),
            params: params.as_bytes(),
        }
    }

    /// Return the tensors that are used as inputs.
    pub fn inputs(&self) -> impl Iterator<Item = &'a Tensor> + '_ {
        self.inputs.iter().copied().flatten()
    }
}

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

/// Records kernels to run on the GPU.
///
/// The outputs of kernels can be used by later ones in the same encoder. They can only be used by
/// other encoders after calling [`finish`](Self::finish).
///
/// Kernels behave as if they run in the order they are recorded. The GPU can start running them
/// before [`finish`](Self::finish) is called.
pub struct Encoder<'a> {
    device: &'a dyn Device,

    // This is dropped before `pool` and `retained`, so that commands complete before
    // the buffers which they use are freed.
    commands: Box<dyn Commands + 'a>,
    pool: BufferPool,

    /// Buffers used by kernels which have not completed, which may not be kept alive by `pool`.
    retained: Vec<Arc<dyn Buffer>>,

    /// Kernels recorded since the last call to [`finish`](Self::finish).
    batch: Batch,

    /// GPU time in seconds that has not been returned by [`finish`](Self::finish).
    unreported_time: f64,
}

impl<'a> Encoder<'a> {
    /// Start recording kernels.
    ///
    /// Outputs are allocated from `pool`. This can be retrieved for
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
    /// See [`alloc_with_type`](Self::alloc_with_type).
    pub fn alloc(&mut self, shape: &[usize]) -> Result<Tensor, GpuError> {
        self.alloc_with_type(DataType::Float32, shape)
    }

    /// Allocate a tensor for the output of an operation.
    ///
    /// The content is unspecified until an operation writes to it. It can be zeros, or values from
    /// an earlier use of the same memory.
    pub fn alloc_with_type(
        &mut self,
        dtype: DataType,
        shape: &[usize],
    ) -> Result<Tensor, GpuError> {
        let len = checked_len(shape).ok_or(GpuError::Unsupported("tensor is too large"))?;
        let buffer = self.pool.alloc(self.device, len * dtype.size())?;
        Ok(Tensor::from_buffer(
            buffer,
            dtype,
            shape,
            Some(self.batch.clone()),
        ))
    }

    /// Return an error if a tensor can't be used by a kernel.
    ///
    /// This happens if it is too large, is the output of a kernel in another encoder which has
    /// not completed, or doesn't have the given type.
    pub fn check_tensor(&self, tensor: &Tensor, dtype: DataType) -> Result<(), GpuError> {
        if tensor.dtype() != dtype {
            return Err(GpuError::Unsupported("tensor has unsupported type"));
        }
        // Kernels use 32-bit integers for the indices of elements.
        if tensor.max_index() > u32::MAX as usize {
            return Err(GpuError::Unsupported("tensor is too large"));
        }
        if (tensor.pending_batch()).is_some_and(|batch| !batch.is_same(&self.batch)) {
            return Err(NOT_COMPLETE);
        }
        Ok(())
    }

    /// Return the buffers to pass to a kernel, after checking the tensors.
    ///
    /// This keeps the buffers alive until the kernel has completed. Fails if
    /// [`check_tensor`](Self::check_tensor) does, or if the output was not allocated by this
    /// encoder since the last call to [`finish`](Self::finish). Other encoders could be using it
    /// in that case.
    fn use_tensors<'t>(
        &mut self,
        inputs: &[&'t Tensor],
        output: &'t Tensor,
        dtypes: impl IntoIterator<Item = DataType>,
    ) -> Result<SmallVec<BufferSlice<'t>, 6>, GpuError> {
        let tensors = || inputs.iter().copied().chain([output]);
        for (tensor, dtype) in tensors().zip(dtypes) {
            self.check_tensor(tensor, dtype)?;
        }
        if output.pending_batch().is_none() {
            return Err(GpuError::InvalidArgument("output is already in use"));
        }
        // Buffers which are used by the current batch are in `pool` or `retained`.
        let completed = tensors().filter(|tensor| tensor.pending_batch().is_none());
        (self.retained).extend(completed.map(|tensor| tensor.buffer().clone()));
        Ok(tensors().map(|tensor| tensor.data()).collect())
    }

    /// Record a kernel. This does nothing if the grid is empty.
    ///
    /// `output` must have been returned by [`alloc`](Self::alloc) since the last call to
    /// [`finish`](Self::finish), and must not overlap an input. This fails if a tensor has the
    /// wrong type, or if the kernel would access elements outside of the tensors.
    ///
    /// Panics if an optional input that the kernel uses is missing.
    pub fn dispatch(
        &mut self,
        call: &KernelCall,
        output: &Tensor,
        grid: Grid,
    ) -> Result<(), GpuError> {
        check_overlap(call.inputs(), output)?;
        // Safety: No elements are used for both an input and the output.
        unsafe { self.dispatch_in_place(call, output, grid) }
    }

    /// Record a kernel whose output can overlap its inputs. See [`dispatch`](Self::dispatch).
    ///
    /// # Safety
    ///
    /// Threads must not read elements that other threads write to. In kernels which process rows,
    /// this applies to groups of threads instead, and a group must not write to elements that it
    /// reads later.
    pub unsafe fn dispatch_in_place(
        &mut self,
        call: &KernelCall,
        output: &Tensor,
        grid: Grid,
    ) -> Result<(), GpuError> {
        let kernel = recorded_kernel(call.template);
        let inputs: SmallVec<&Tensor, 5> = kernel.bind_inputs(&call.inputs).collect();
        let buffers = self.use_tensors(&inputs, output, kernel.dtypes().iter().copied())?;
        kernel.check_launch(&buffers, call.params, grid)?;
        // Safety: `use_tensors` checked the types and keeps the buffers alive. `check_launch`
        // checked which elements are accessed.
        unsafe { (self.commands).dispatch(&kernel, &buffers, call.params, grid) }
    }

    /// Multiply matrices using a BLAS library. Fails if the backend doesn't have one, or if the
    /// matrices are not inside the tensors.
    ///
    /// The requirements for `output` are the same as for [`dispatch`](Self::dispatch).
    pub fn blas_matmul(
        &mut self,
        op: &BlasMatMul,
        inputs: [&Tensor; 2],
        output: &Tensor,
    ) -> Result<(), GpuError> {
        check_overlap(inputs, output)?;
        let buffers = self.use_tensors(&inputs, output, [DataType::Float32; 3])?;
        let mut lens = buffers.iter().zip(op.min_lens()?);
        if !lens.all(|(buffer, len)| len <= buffer.byte_len / size_of::<f32>()) {
            return Err(GpuError::InvalidArgument("matrix is outside of its tensor"));
        }
        // Safety: `use_tensors` keeps the buffers alive, and the sizes were checked above.
        unsafe { (self.commands).blas_matmul(op, [buffers[0], buffers[1]], buffers[2]) }
    }

    /// Set the label for kernels recorded after this call.
    ///
    /// The time spent running labeled kernels is available from
    /// [`take_timings`](Self::take_timings). Changing the label adds some overhead.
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
        if (tensor.pending_batch()).is_some_and(|batch| !batch.is_same(&self.batch)) {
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
        // Safety: `read` initialized the elements, as buffers are always initialized, and
        // `Element` types can have any bit pattern.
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

fn check_overlap<'t>(
    inputs: impl IntoIterator<Item = &'t Tensor>,
    output: &Tensor,
) -> Result<(), GpuError> {
    if inputs.into_iter().any(|input| input.overlaps(output)) {
        return Err(GpuError::InvalidArgument("output overlaps an input"));
    }
    Ok(())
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
