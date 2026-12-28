use std::ffi::{c_int, c_longlong, c_void};
use std::mem::MaybeUninit;
use std::ptr::null_mut;
use std::sync::Arc;

use cudarc::cublas::sys as blas;
use cudarc::driver::sys as cuda;
use rten_gpu::util::{HostMemory, Staging, Timer, finish_matmul, matmul_with_tiles};
use rten_gpu::winograd::conv_with_matmul;
use rten_gpu::{Buffer, BufferPool, BufferSlice, Commands, Conv, GpuError, Grid, Kernel, MatMul};

use crate::device::{CudaBuffer, CudaDevice, check, check_blas};

/// Number of threads in a warp.
const WARP_SIZE: usize = 32;

/// Number of threads in each block for kernels where each thread computes one
/// element.
const BLOCK_SIZE: usize = 256;

/// Maximum number of threads in each block for kernels which process rows.
const MAX_ROW_BLOCK_SIZE: usize = 256;

/// Memory on the CPU which the GPU can copy from asynchronously.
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
    stream: cuda::CUstream,
    blas: blas::cublasHandle_t,
    staging: Staging<HostBuffer>,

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

    /// Whether matrix multiplications can use TF32.
    tf32: bool,
}

/// Return the `transpose` and leading dimension arguments for a cuBLAS matrix,
/// if it supports the strides.
///
/// cuBLAS matrices are column-major, so a row-major matrix is treated as its
/// transpose.
fn matrix_layout(
    rows: usize,
    cols: usize,
    [row_stride, col_stride]: [usize; 2],
) -> Option<(blas::cublasOperation_t, usize)> {
    use blas::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T};

    // The strides of an empty matrix don't matter.
    if rows == 0 || cols == 0 {
        return Some((CUBLAS_OP_N, cols.max(1)));
    }

    // The stride of a dimension with one element doesn't matter.
    if col_stride == 1 || cols == 1 {
        if rows == 1 {
            return Some((CUBLAS_OP_N, cols));
        } else if row_stride >= cols {
            return Some((CUBLAS_OP_N, row_stride));
        }
    }
    if row_stride == 1 || rows == 1 {
        if cols == 1 {
            return Some((CUBLAS_OP_T, rows));
        } else if col_stride >= rows {
            return Some((CUBLAS_OP_T, col_stride));
        }
    }
    None
}

fn to_int(value: impl TryInto<c_int>) -> Result<c_int, GpuError> {
    value
        .try_into()
        .map_err(|_| GpuError::Unsupported("tensor is too large"))
}

impl<'a> CudaCommands<'a> {
    /// Create commands for a queue with no pending commands.
    pub fn new(device: &'a CudaDevice, queue: Queue) -> CudaCommands<'a> {
        CudaCommands {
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

    /// Run a kernel with a given number of blocks, which can be zero, and threads in
    /// each block.
    fn launch(
        &mut self,
        kernel: Kernel,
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
        args.push((&raw const kernel.variant).cast_mut().cast());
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
        let (src, offset) = queue.staging.push(data, HostBuffer::new)?;
        // Safety: `offset` is inside the buffer.
        let src = unsafe { src.ptr.add(offset) };
        // Safety: `src` is valid until the stream is synchronized, and the buffer
        // is at least as large as `data`.
        check(unsafe { cuda::cuMemcpyHtoDAsync_v2(dest, src.cast(), data.len(), queue.stream) })?;
        Ok(buffer)
    }

    unsafe fn dispatch(
        &mut self,
        kernel: Kernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: Grid,
    ) -> Result<(), GpuError> {
        const ERROR: GpuError = GpuError::Unsupported("tensor is too large");
        match grid {
            Grid::Elements(size) => {
                // Kernels use 32-bit thread indices.
                let n_threads = size
                    .iter()
                    .try_fold(1usize, |len, size| len.checked_mul(*size))
                    .filter(|len| *len <= u32::MAX as usize - BLOCK_SIZE)
                    .ok_or(ERROR)?;
                let blocks = n_threads.div_ceil(BLOCK_SIZE) as u32;
                let size = size.map(|size| size as u32);
                self.launch(kernel, buffers, params, size, blocks, BLOCK_SIZE)
            }
            Grid::Rows { count, row_len } => {
                let blocks = c_int::try_from(count).map_err(|_| ERROR)? as u32;
                let block_size = (row_len / 4)
                    .next_multiple_of(WARP_SIZE)
                    .clamp(WARP_SIZE, MAX_ROW_BLOCK_SIZE);
                let grid = [blocks, 1, 1];
                self.launch(kernel, buffers, params, grid, blocks, block_size)
            }
            Grid::Tiles { count, threads } => {
                let blocks = count
                    .iter()
                    .try_fold(1usize, |len, size| len.checked_mul(*size))
                    .and_then(|len| c_int::try_from(len).ok())
                    .ok_or(ERROR)?;
                let grid = count.map(|size| size as u32);
                self.launch(kernel, buffers, params, grid, blocks as u32, threads)
            }
        }
    }

    fn supports_matrix(&self, rows: usize, cols: usize, strides: [usize; 2]) -> bool {
        matrix_layout(rows, cols, strides).is_some()
    }

    unsafe fn matmul(&mut self, op: &MatMul, _pool: &mut BufferPool) -> Result<(), GpuError> {
        if let Some(implementation) = self.device.tile_matmul {
            // Safety: This has the same requirements.
            return unsafe { matmul_with_tiles(self, op, implementation) };
        }
        const ERROR: GpuError = GpuError::Unsupported("matrix strides");
        let params = &op.params;
        // cuBLAS reports an error if the leading dimension of the output is zero.
        if params.rows == 0 || params.cols == 0 || params.batch_size() == 0 {
            return Ok(());
        }
        let layout = |rows: u32, cols: u32, strides: [u32; 2]| {
            let strides = strides.map(|stride| stride as usize);
            let (trans, stride) =
                matrix_layout(rows as usize, cols as usize, strides).ok_or(ERROR)?;
            Ok((trans, to_int(stride)?))
        };
        let (a_trans, a_ld) = layout(params.rows, params.depth, params.a_strides)?;
        let (b_trans, b_ld) = layout(params.depth, params.cols, params.b_strides)?;
        let (rows, cols, depth) = (
            to_int(params.rows)?,
            to_int(params.cols)?,
            to_int(params.depth)?,
        );
        let [inner_batch, outer_shape @ ..] = params.batch_shape;
        let inner_batch_size = to_int(inner_batch)?;
        let out_size = params.rows as usize * params.cols as usize;

        let math_mode = if self.tf32 {
            blas::cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH
        } else {
            blas::cublasMath_t::CUBLAS_DEFAULT_MATH
        };
        // Safety: The handle is valid.
        check_blas(unsafe { blas::cublasSetMathMode(self.queue().blas, math_mode) })?;

        self.begin_command()?;
        for outer in 0..outer_shape.iter().product() {
            let indices = [0, outer % outer_shape[0], outer / outer_shape[0]];
            let address = |slice: &BufferSlice, strides: [u32; 3]| {
                let offset: usize = indices
                    .iter()
                    .zip(strides)
                    .map(|(index, stride)| *index as usize * stride as usize)
                    .sum();
                slice
                    .downcast::<CudaBuffer>()
                    .address(slice.byte_offset + offset * size_of::<f32>())
            };
            let a = address(&op.a, params.a_batch_strides) as *const f32;
            let b = address(&op.b, params.b_batch_strides) as *const f32;
            let out_offset = outer as usize * inner_batch as usize * out_size * size_of::<f32>();
            let out = op
                .out
                .downcast::<CudaBuffer>()
                .address(op.out.byte_offset + out_offset) as *mut f32;

            // The matrices are treated as their transposes, so compute
            // `out^T = b^T @ a^T`.
            //
            // Safety: Matrices are inside their buffers, which the caller keeps
            // alive until the command has completed.
            check_blas(unsafe {
                blas::cublasSgemmStridedBatched(
                    self.queue().blas,
                    b_trans,
                    a_trans,
                    cols,
                    rows,
                    depth,
                    &params.alpha,
                    b,
                    b_ld,
                    params.b_batch_strides[0] as c_longlong,
                    a,
                    a_ld,
                    params.a_batch_strides[0] as c_longlong,
                    &0.,
                    out,
                    cols,
                    out_size as c_longlong,
                    inner_batch_size,
                )
            })?;
        }
        // Safety: The caller ensures that this is safe.
        unsafe { finish_matmul(self, op) }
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
