use std::mem::MaybeUninit;
use std::sync::Arc;

use cuda_core::event::Event;
use cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT;
use cuda_core::{Context, Stream, memory};
use rten_gpu::util::{HostMemory, Staging, Timer, finish_matmul};
use rten_gpu::winograd::conv_with_matmul;
use rten_gpu::{Buffer, BufferPool, BufferSlice, Commands, Conv, GpuError, Grid, Kernel, MatMul};

use crate::device::{CutileBuffer, CutileDevice, driver_error};
use crate::launch::Launcher;

pub(crate) const TOO_LARGE: GpuError = GpuError::Unsupported("tensor is too large");

/// Memory on the CPU which the GPU can copy from asynchronously.
struct HostBuffer {
    ptr: *mut u8,
    byte_len: usize,
}

impl HostBuffer {
    /// Allocate memory. A context must be bound to the current thread.
    fn new(byte_len: usize) -> Result<HostBuffer, GpuError> {
        // Safety: The caller ensures that a context is bound.
        let ptr = unsafe { memory::malloc_host(byte_len) }.map_err(driver_error)?;
        Ok(HostBuffer {
            ptr: ptr.cast(),
            byte_len,
        })
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        // Safety: Copies from the buffer have completed.
        let _ = unsafe { memory::free_host(self.ptr.cast()) };
    }
}

// Safety: `ptr` is valid for `byte_len` bytes.
unsafe impl HostMemory for HostBuffer {
    fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }
}

/// Resources for running commands, which can be reused once they complete.
pub(crate) struct Queue {
    stream: Arc<Stream>,
    staging: Staging<HostBuffer>,

    /// Events that are not in use.
    events: Vec<Event>,
}

// Safety: These resources can be used from any thread, one at a time.
unsafe impl Send for Queue {}

impl Queue {
    pub fn new(context: &Arc<Context>) -> Result<Queue, GpuError> {
        Ok(Queue {
            stream: context.new_stream().map_err(driver_error)?,
            staging: Staging::default(),
            events: Vec::new(),
        })
    }

    /// Record an event which contains the time when earlier commands complete.
    fn record_event(&mut self) -> Result<Event, GpuError> {
        match self.events.pop() {
            Some(event) => event.record(&self.stream).map(|_| event),
            None => self
                .stream
                .record_event(Some(CUevent_flags_enum_CU_EVENT_DEFAULT)),
        }
        .map_err(driver_error)
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // Memory is freed after this, which needs the context.
        let _ = self.stream.context().bind_to_thread();
    }
}

pub(crate) struct CutileCommands<'a> {
    device: &'a CutileDevice,

    /// This is only `None` while dropping.
    queue: Option<Queue>,
    timer: Timer<Event>,

    /// Whether matrix multiplications can use TF32.
    tf32: bool,
}

/// Return whether the columns of a matrix are contiguous instead of the rows, and the
/// offset between them, if kernels support the strides.
pub(crate) fn matrix_layout(
    rows: usize,
    cols: usize,
    [row_stride, col_stride]: [usize; 2],
) -> Option<(bool, usize)> {
    // The strides of an empty matrix, or a dimension with one element, don't matter.
    if rows == 0 || cols == 0 {
        return Some((false, cols.max(1)));
    }
    if col_stride == 1 || cols == 1 {
        if rows == 1 {
            return Some((false, cols));
        } else if row_stride >= cols {
            return Some((false, row_stride));
        }
    }
    if row_stride == 1 || rows == 1 {
        if cols == 1 {
            return Some((true, rows));
        } else if col_stride >= rows {
            return Some((true, col_stride));
        }
    }
    None
}

impl<'a> CutileCommands<'a> {
    /// Create commands for a queue with no pending commands.
    pub fn new(device: &'a CutileDevice, queue: Queue) -> CutileCommands<'a> {
        CutileCommands {
            device,
            queue: Some(queue),
            timer: Timer::default(),
            tf32: false,
        }
    }

    fn queue(&mut self) -> &mut Queue {
        self.queue.as_mut().expect("queue should exist")
    }

    /// Prepare to run a command.
    fn begin_command(&mut self) -> Result<(), GpuError> {
        let queue = self.queue.as_mut().expect("queue should exist");
        self.timer.begin_command(|| queue.record_event())
    }

    /// Record the end of commands with the current label.
    fn end_section(&mut self) -> Result<(), GpuError> {
        let queue = self.queue.as_mut().expect("queue should exist");
        self.timer.end_section(|| queue.record_event())
    }

    /// Return an object which launches kernels.
    fn launcher(&self) -> Launcher<'_> {
        Launcher {
            stream: &self.queue.as_ref().expect("queue should exist").stream,
            unused: BufferSlice {
                buffer: self.device.unused_buffer(),
                byte_offset: 0,
            },
        }
    }

    /// Wait for all commands to complete, and measure the time they took.
    fn wait(&mut self) -> Result<f64, GpuError> {
        let queue = self.queue.as_mut().expect("queue should exist");
        let result = queue.stream.synchronize().map_err(driver_error);
        queue.staging.reset();
        let time = self.timer.complete(|start, end| {
            let elapsed = start.elapsed_ms(&end).map_err(driver_error);
            queue.events.extend([start, end]);
            elapsed.map(|millis| millis as f64 / 1000.)
        });
        result.and(time)
    }
}

// Safety: `finish`, `cancel` and `drop` wait for submitted commands, and `read` copies
// to the whole destination.
unsafe impl Commands for CutileCommands<'_> {
    unsafe fn upload(
        &mut self,
        data: &[u8],
        pool: &mut BufferPool,
    ) -> Result<Arc<dyn Buffer>, GpuError> {
        let buffer = pool.alloc(self.device, data.len())?;
        if data.is_empty() {
            return Ok(buffer);
        }
        self.begin_command()?;
        let dest = buffer.downcast::<CutileBuffer>().address(0);
        let queue = self.queue();
        let (src, offset) = queue.staging.push(data, HostBuffer::new)?;
        // Safety: `offset` is inside the buffer.
        let src = unsafe { src.ptr.add(offset) };
        // Safety: `src` is valid until the stream is synchronized, and the buffer
        // is at least as large as `data`.
        unsafe { memory::memcpy_htod_async(dest, src, data.len(), queue.stream.cu_stream()) }
            .map_err(driver_error)?;
        Ok(buffer)
    }

    unsafe fn dispatch(
        &mut self,
        kernel: Kernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: Grid,
    ) -> Result<(), GpuError> {
        let params: Vec<u32> = params
            .as_chunks()
            .0
            .iter()
            .map(|bytes| u32::from_ne_bytes(*bytes))
            .collect();
        self.begin_command()?;
        // Safety: The caller ensures that this is safe.
        unsafe {
            self.launcher()
                .dispatch(kernel.name, kernel.variant, buffers, &params, grid)
        }
    }

    fn supports_matrix(&self, rows: usize, cols: usize, strides: [usize; 2]) -> bool {
        matrix_layout(rows, cols, strides).is_some()
    }

    unsafe fn matmul(&mut self, op: &MatMul, _pool: &mut BufferPool) -> Result<(), GpuError> {
        let params = &op.params;
        if params.rows == 0 || params.cols == 0 || params.batch_size() == 0 {
            return Ok(());
        }
        let buffers = [op.a, op.b, op.out];
        // Safety: The caller ensures that this is safe.
        unsafe {
            self.begin_command()?;
            self.launcher().matmul(params, buffers, self.tf32)?;
            finish_matmul(self, op)
        }
    }

    unsafe fn conv(&mut self, op: &Conv, pool: &mut BufferPool) -> Result<(), GpuError> {
        let device = self.device;
        // Safety: The caller ensures that this is safe.
        unsafe { conv_with_matmul(self, device, op, pool) }
    }

    fn set_tf32(&mut self, enabled: bool) {
        self.tf32 = enabled;
    }

    fn set_label(&mut self, label: Option<u32>) {
        if label != self.timer.label() {
            // If this fails then later commands will fail too.
            let _ = self.end_section();
            self.timer.set_label(label);
        }
    }

    fn finish(&mut self) -> Result<f64, GpuError> {
        let ended = self.end_section();
        let time = self.wait();
        ended.and(time)
    }

    fn cancel(&mut self) {
        // All commands have already been submitted.
        let _ = self.finish();
    }

    fn take_timings(&mut self) -> Vec<(u32, f64)> {
        self.timer.take_timings()
    }

    fn read(&mut self, src: BufferSlice, dest: &mut [MaybeUninit<u8>]) -> Result<(), GpuError> {
        let buffer = src.downcast::<CutileBuffer>();
        assert!(src.byte_offset + dest.len() <= buffer.byte_len());
        self.finish()?;
        if dest.is_empty() {
            return Ok(());
        }
        let stream = &self.queue().stream;
        // Safety: The source and destination are valid for this length, and
        // commands which write to the source have completed. The copy completes before
        // this returns, even if there is an error.
        let copied = unsafe {
            memory::memcpy_dtoh_async(
                dest.as_mut_ptr(),
                buffer.address(src.byte_offset),
                dest.len(),
                stream.cu_stream(),
            )
        };
        let completed = stream.synchronize();
        copied.and(completed).map_err(driver_error)
    }
}

impl Drop for CutileCommands<'_> {
    fn drop(&mut self) {
        self.cancel();
        if let Some(queue) = self.queue.take() {
            self.device.release_queue(queue);
        }
    }
}
