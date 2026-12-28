use std::ffi::{c_int, c_longlong, c_void};
use std::mem::MaybeUninit;
use std::ptr::null_mut;
use std::sync::Arc;

use cudarc::cublas::sys as blas;
use cudarc::driver::sys as cuda;
use rten_gpu::util::Timer;
use rten_gpu::{
    BlasMatMul, BlasMatrix, Buffer, BufferPool, BufferSlice, Commands, GpuError, Grid, TileKernel,
    checked_len,
};

use crate::device::{CudaBuffer, CudaDevice, check, check_blas};

/// Number of threads in a warp.
const WARP_SIZE: usize = 32;

/// Number of threads in each block for kernels where each thread computes one
/// element.
const BLOCK_SIZE: usize = 256;

/// Maximum number of threads in each block for kernels which process rows.
const MAX_ROW_BLOCK_SIZE: usize = 256;

/// Memory on the CPU which the GPU can copy from asynchronously.
///
/// `ptr` is valid for `byte_len` bytes.
struct HostBuffer {
    ptr: *mut u8,
    byte_len: usize,
}

impl HostBuffer {
    fn new(byte_len: usize) -> Result<HostBuffer, GpuError> {
        let mut ptr = null_mut();
        // Safety: `ptr` is valid.
        check(unsafe { cuda::cuMemHostAlloc(&mut ptr, byte_len, 0) })?;
        Ok(HostBuffer {
            ptr: ptr.cast(),
            byte_len,
        })
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        // Safety: Copies from the buffer have completed.
        unsafe { cuda::cuMemFreeHost(self.ptr.cast()) };
    }
}

/// Holds data that is being copied to the GPU.
#[derive(Default)]
struct Staging {
    buffers: Vec<HostBuffer>,

    /// Number of bytes used in the last entry of `buffers`.
    used: usize,
}

impl Staging {
    const MIN_BUFFER_SIZE: usize = 1 << 20;

    /// Copy data to host memory and return its address, which is valid until
    /// [`reset`](Self::reset) is called.
    fn push(&mut self, data: &[u8]) -> Result<*const u8, GpuError> {
        let has_space = self
            .buffers
            .last()
            .is_some_and(|buffer| buffer.byte_len - self.used >= data.len());
        if !has_space {
            // Only the largest buffer is kept by `reset`. Increase the size each
            // time, so that similar runs later will fit in one buffer.
            let prev_size = self.buffers.last().map_or(0, |buffer| buffer.byte_len);
            let min_size = Self::MIN_BUFFER_SIZE.max(prev_size * 2);
            self.buffers
                .push(HostBuffer::new(data.len().max(min_size))?);
            self.used = 0;
        }
        let buffer = self.buffers.last().unwrap();
        // Safety: There is enough unused space after `used`.
        let dest = unsafe {
            let dest = buffer.ptr.add(self.used);
            dest.copy_from_nonoverlapping(data.as_ptr(), data.len());
            dest
        };
        self.used += data.len();
        Ok(dest)
    }

    /// Allow the memory to be reused. The caller must wait for copies from it to
    /// complete first.
    fn reset(&mut self) {
        // Keep the largest buffer.
        self.buffers.sort_by_key(|buffer| buffer.byte_len);
        self.buffers.drain(..self.buffers.len().saturating_sub(1));
        self.used = 0;
    }
}

/// Resources for running commands, which can be reused once they complete.
pub(crate) struct Queue {
    stream: cuda::CUstream,
    blas: blas::cublasHandle_t,
    staging: Staging,

    /// Events that are not in use.
    events: Vec<cuda::CUevent>,
}

// Safety: These resources can be used from any thread, one at a time.
unsafe impl Send for Queue {}

impl Queue {
    pub fn new() -> Result<Queue, GpuError> {
        let mut queue = Queue {
            stream: null_mut(),
            blas: null_mut(),
            staging: Staging::default(),
            events: Vec::new(),
        };
        // Safety: Pointers are valid.
        unsafe {
            check(cuda::cuStreamCreate(&mut queue.stream, 0))?;
            check_blas(blas::cublasCreate_v2(&mut queue.blas))?;
            check_blas(blas::cublasSetStream_v2(queue.blas, queue.stream.cast()))?;
        }
        Ok(queue)
    }

    /// Record an event which contains the time when earlier commands complete.
    fn record_event(&mut self) -> Result<cuda::CUevent, GpuError> {
        let event = match self.events.pop() {
            Some(event) => event,
            None => {
                let mut event = null_mut();
                // Safety: `event` is valid.
                check(unsafe { cuda::cuEventCreate(&mut event, 0) })?;
                event
            }
        };
        // Safety: The event and stream are valid.
        check(unsafe { cuda::cuEventRecord(event, self.stream) })?;
        Ok(event)
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // Safety: Commands have completed, and these are not used again.
        unsafe {
            for event in self.events.drain(..) {
                cuda::cuEventDestroy_v2(event);
            }
            if !self.blas.is_null() {
                blas::cublasDestroy_v2(self.blas);
            }
            if !self.stream.is_null() {
                cuda::cuStreamDestroy_v2(self.stream);
            }
        }
    }
}

pub(crate) struct CudaCommands<'a> {
    device: &'a CudaDevice,

    /// This is only `None` while dropping.
    queue: Option<Queue>,
    timer: Timer<cuda::CUevent>,
}

const TOO_LARGE: GpuError = GpuError::Unsupported("tensor is too large");

fn to_int(value: usize) -> Result<c_int, GpuError> {
    value.try_into().map_err(|_| TOO_LARGE)
}

impl<'a> CudaCommands<'a> {
    /// Create commands for a queue with no pending commands.
    pub fn new(device: &'a CudaDevice, queue: Queue) -> CudaCommands<'a> {
        CudaCommands {
            device,
            queue: Some(queue),
            timer: Timer::default(),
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

    /// Run a kernel with a given number of blocks, which can be zero, and threads in
    /// each block.
    fn launch(
        &mut self,
        kernel: &TileKernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: [u32; 3],
        blocks: u32,
        block_size: usize,
    ) -> Result<(), GpuError> {
        if blocks == 0 {
            return Ok(());
        }
        let function = self.device.kernel(kernel)?;
        self.begin_command()?;

        let addresses: Vec<cuda::CUdeviceptr> = buffers
            .iter()
            .map(|slice| slice.downcast::<CudaBuffer>().address(slice.byte_offset))
            .collect();
        let mut args: Vec<*mut c_void> = addresses
            .iter()
            .map(|address| (&raw const *address).cast_mut().cast())
            .collect();
        args.push(params.as_ptr().cast_mut().cast());
        args.push(grid.as_ptr().cast_mut().cast());

        // Safety: The arguments match the kernel's parameters. They are copied by
        // the call. The caller keeps the buffers alive until the kernel has
        // completed.
        check(unsafe {
            cuda::cuLaunchKernel(
                function,
                blocks,
                1,
                1,
                block_size as u32,
                1,
                1,
                0,
                self.queue().stream,
                args.as_mut_ptr(),
                null_mut(),
            )
        })
    }

    /// Wait for all commands to complete, and measure the time they took.
    fn wait(&mut self) -> Result<f64, GpuError> {
        let queue = self.queue.as_mut().expect("queue should exist");
        // Safety: The stream is valid.
        let result = check(unsafe { cuda::cuStreamSynchronize(queue.stream) });
        queue.staging.reset();
        let time = self.timer.complete(|start, end| {
            let mut millis = 0f32;
            // Safety: Both events have been recorded.
            let elapsed = check(unsafe { cuda::cuEventElapsedTime(&mut millis, start, end) });
            queue.events.extend([start, end]);
            elapsed.map(|_| millis as f64 / 1000.)
        });
        result.and(time)
    }
}

// Safety: `finish`, `cancel` and `drop` wait for submitted commands, and `read` copies
// to the whole destination.
unsafe impl Commands for CudaCommands<'_> {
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
        let dest = buffer.downcast::<CudaBuffer>().address(0);
        let queue = self.queue();
        let src = queue.staging.push(data)?;
        // Safety: `src` is valid until the stream is synchronized, and the buffer
        // is at least as large as `data`.
        check(unsafe { cuda::cuMemcpyHtoDAsync_v2(dest, src.cast(), data.len(), queue.stream) })?;
        Ok(buffer)
    }

    unsafe fn dispatch(
        &mut self,
        kernel: &TileKernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: Grid,
    ) -> Result<(), GpuError> {
        match grid {
            Grid::Elements(size) => {
                // Kernels use 32-bit thread indices.
                let n_threads = checked_len(&size)
                    .filter(|len| *len <= u32::MAX as usize - BLOCK_SIZE)
                    .ok_or(TOO_LARGE)?;
                let blocks = n_threads.div_ceil(BLOCK_SIZE) as u32;
                let size = size.map(|size| size as u32);
                self.launch(kernel, buffers, params, size, blocks, BLOCK_SIZE)
            }
            Grid::Rows { count, row_len } => {
                let blocks = to_int(count)? as u32;
                let block_size = (row_len / 4)
                    .next_multiple_of(WARP_SIZE)
                    .clamp(WARP_SIZE, MAX_ROW_BLOCK_SIZE);
                let grid = [blocks, 1, 1];
                self.launch(kernel, buffers, params, grid, blocks, block_size)
            }
            Grid::Tiles(count) => {
                let blocks = to_int(checked_len(&count).ok_or(TOO_LARGE)?)? as u32;
                let grid = count.map(|size| size as u32);
                self.launch(kernel, buffers, params, grid, blocks, kernel.tile_threads())
            }
        }
    }

    unsafe fn blas_matmul(
        &mut self,
        op: &BlasMatMul,
        [a, b]: [BufferSlice; 2],
        out: BufferSlice,
    ) -> Result<(), GpuError> {
        use blas::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T};

        let (rows, cols) = (to_int(op.rows)?, to_int(op.cols)?);
        let (depth, batch) = (to_int(op.depth)?, to_int(op.batch)?);
        let math_mode = if op.tf32 {
            blas::cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH
        } else {
            blas::cublasMath_t::CUBLAS_DEFAULT_MATH
        };
        // Safety: The handle is valid.
        check_blas(unsafe { blas::cublasSetMathMode(self.queue().blas, math_mode) })?;

        let address = |slice: BufferSlice, offset: usize| {
            let byte_offset = slice.byte_offset + offset * size_of::<f32>();
            slice.downcast::<CudaBuffer>().address(byte_offset) as *mut f32
        };
        let transpose = |matrix: &BlasMatrix| match matrix.layout.transposed {
            true => CUBLAS_OP_T,
            false => CUBLAS_OP_N,
        };
        self.begin_command()?;
        // cuBLAS matrices are column-major, so a row-major matrix is treated as its transpose.
        // Compute `out^T = b^T @ a^T`.
        //
        // Safety: Matrices are inside their buffers, which the caller keeps alive until the
        // command has completed.
        check_blas(unsafe {
            blas::cublasSgemmStridedBatched(
                self.queue().blas,
                transpose(&op.b),
                transpose(&op.a),
                cols,
                rows,
                depth,
                &op.alpha,
                address(b, op.b.offset),
                to_int(op.b.layout.leading_dim)?,
                op.b.batch_stride as c_longlong,
                address(a, op.a.offset),
                to_int(op.a.layout.leading_dim)?,
                op.a.batch_stride as c_longlong,
                &0.,
                address(out, op.out_offset),
                cols,
                (op.rows * op.cols) as c_longlong,
                batch,
            )
        })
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
        let buffer = src.downcast::<CudaBuffer>();
        assert!(src.byte_offset + dest.len() <= buffer.byte_len());
        self.finish()?;
        // Safety: The source and destination are valid for this length, and
        // commands which write to the source have completed.
        check(unsafe {
            cuda::cuMemcpyDtoH_v2(
                dest.as_mut_ptr().cast(),
                buffer.address(src.byte_offset),
                dest.len(),
            )
        })
    }
}

impl Drop for CudaCommands<'_> {
    fn drop(&mut self) {
        self.cancel();
        if let Some(queue) = self.queue.take() {
            self.device.release_queue(queue);
        }
    }
}
