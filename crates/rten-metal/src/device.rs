use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLFunctionConstantValues, MTLGPUFamily,
    MTLLibrary, MTLResourceOptions, MTLSize,
};

use rten_gpu::{
    Buffer, BufferPool, BufferSlice, Commands, Conv, Device, GpuError, Grid, Kernel, MatMul,
    MatMulParams, Params, WindowParams, params, params_source,
};

/// Number of threads in a SIMD group.
const SIMD_WIDTH: usize = 32;

/// Maximum number of SIMD groups in each threadgroup in the `softmax` kernel.
const MAX_SOFTMAX_SIMD_GROUPS: usize = 8;

/// Size of the tiles computed by each threadgroup in the `matmul` kernel.
const MATMUL_TILE: usize = 32;

/// Maximum number of output rows for which the `matmul_few_rows` kernel is used.
///
/// With more rows, the `matmul` kernel is faster for some shapes.
const MAX_FEW_ROWS: u32 = 4;

/// Number of SIMD groups in each threadgroup in the `matmul_few_rows` kernel.
const FEW_ROWS_SIMD_GROUPS: usize = 16;

/// Number of operations to record before starting to run them.
///
/// Smaller values allow the GPU to start sooner, but add overhead.
const OPS_PER_COMMAND_BUFFER: usize = 64;

/// Return the maximum number of SIMD groups that work together on a row.
///
/// The softmax kernel reads rows several times, which is much slower if there are
/// too many concurrent rows for them to stay in the cache.
fn max_simd_groups(kernel_name: &str) -> usize {
    if kernel_name == "softmax" {
        MAX_SOFTMAX_SIMD_GROUPS
    } else {
        1
    }
}

/// Memory that is accessible from the CPU and GPU.
struct MetalBuffer(Retained<ProtocolObject<dyn MTLBuffer>>);

// Safety: `MTLBuffer` methods can be called from any thread. The content is only
// modified by GPU commands, which `Commands::finish` waits for.
unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MetalBuffer({} bytes)", self.byte_len())
    }
}

impl Buffer for MetalBuffer {
    fn byte_len(&self) -> usize {
        self.0.length()
    }
}

fn framework_error(err: Retained<NSError>) -> GpuError {
    GpuError::Framework(err.localizedDescription().to_string())
}

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// A connection to the GPU and a cache of compiled kernels.
pub struct MetalDevice {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// Pipelines for each kernel and number of threads in each threadgroup.
    pipelines: Mutex<HashMap<(Kernel, u32), Pipeline>>,
}

impl fmt::Debug for MetalDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalDevice")
            .field("name", &self.name())
            .finish_non_exhaustive()
    }
}

impl MetalDevice {
    /// Connect to the default GPU and compile the kernels.
    pub fn new() -> Result<MetalDevice, GpuError> {
        let error = |details: &str| GpuError::Framework(details.to_string());

        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| error("no GPU available"))?;
        // The first Apple GPU family with SIMD group matrix operations.
        if !device.supportsFamily(MTLGPUFamily::Apple7) {
            return Err(error("GPU is not supported"));
        }
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| error("failed to create queue"))?;

        // Fast math is disabled because it assumes that there are no infinities,
        // which are commonly used in attention masks.
        let options = MTLCompileOptions::new();
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let params = params_source() + &MatMulKernelParams::source();
        let source = include_str!("kernels.metal")
            .replace("#include \"params.h\"", &params)
            .replace(
                "#include \"wgsl_kernels.metal\"",
                include_str!("wgsl_kernels.metal"),
            );
        let source = NSString::from_str(&source);
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(framework_error)?;

        Ok(MetalDevice {
            device,
            queue,
            library,
            pipelines: Mutex::new(HashMap::new()),
        })
    }

    /// Return a compiled kernel.
    ///
    /// `workgroup_size` is zero if the kernel doesn't depend on the number of threads in
    /// each threadgroup.
    fn pipeline(&self, kernel: Kernel, workgroup_size: u32) -> Result<Pipeline, GpuError> {
        let key = (kernel, workgroup_size);
        let mut pipelines = self.pipelines.lock().unwrap();
        if let Some(pipeline) = pipelines.get(&key) {
            return Ok(pipeline.clone());
        }

        let values = MTLFunctionConstantValues::new();
        // Safety: The pointers are valid and have the specified types.
        unsafe {
            values.setConstantValue_type_atIndex(
                NonNull::from(&kernel.variant).cast::<c_void>(),
                MTLDataType::Int,
                0,
            );
            values.setConstantValue_type_atIndex(
                NonNull::from(&workgroup_size).cast::<c_void>(),
                MTLDataType::UInt,
                1,
            );
        }
        let function = self
            .library
            .newFunctionWithName_constantValues_error(&NSString::from_str(kernel.name), &values)
            .map_err(framework_error)?;
        let pipeline = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(framework_error)?;
        // Kernels assume this size, which is the same for all Apple GPUs.
        if pipeline.threadExecutionWidth() != SIMD_WIDTH {
            return Err(GpuError::Unsupported("GPU has a different SIMD width"));
        }
        pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }
}

// Safety: Buffers are newly allocated, and are initialized from `data`.
unsafe impl Device for MetalDevice {
    fn name(&self) -> String {
        self.device.name().to_string()
    }

    fn alloc(&self, byte_len: usize) -> Result<Arc<dyn Buffer>, GpuError> {
        // Buffers can't be empty.
        let buffer = self
            .device
            .newBufferWithLength_options(byte_len.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| GpuError::Framework("out of memory".to_string()))?;
        Ok(Arc::new(MetalBuffer(buffer)))
    }

    fn alloc_with_data(&self, data: &[u8]) -> Result<Arc<dyn Buffer>, GpuError> {
        if data.is_empty() {
            return self.alloc(0);
        }
        // Safety: `data` is valid for the given length.
        let buffer = unsafe {
            self.device.newBufferWithBytes_length_options(
                NonNull::from(data).cast::<c_void>(),
                data.len(),
                MTLResourceOptions::StorageModeShared,
            )
        };
        let buffer = buffer.ok_or_else(|| GpuError::Framework("out of memory".to_string()))?;
        Ok(Arc::new(MetalBuffer(buffer)))
    }

    fn commands(&self) -> Result<Box<dyn Commands + '_>, GpuError> {
        Ok(Box::new(MetalCommands {
            device: self,
            current: None,
            command_buffers: Vec::new(),
            label: None,
            last_end_time: 0.,
            timings: Vec::new(),
        }))
    }
}

params! {
    /// Parameters for the `matmul` and `matmul_few_rows` kernels.
    struct MatMulKernelParams {
        matmul: MatMulParams,

        /// Parameters of the convolution, if the kernel is computing one.
        window: WindowParams,
    }
}

/// Number of threadgroups and number of threads in each, or the total number of
/// threads if the size of threadgroups should be chosen automatically.
enum ThreadGrid {
    Threads([usize; 3]),
    Groups([usize; 3], usize),
}

/// Return the grid for the `matmul` kernel, given the size of the output.
fn matmul_grid(rows: u32, cols: u32, batch: usize) -> ThreadGrid {
    let groups = [
        (cols as usize).div_ceil(MATMUL_TILE),
        (rows as usize).div_ceil(MATMUL_TILE),
        batch,
    ];
    ThreadGrid::Groups(groups, 2 * SIMD_WIDTH)
}

type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

struct CurrentCommandBuffer {
    commands: CommandBuffer,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    n_ops: usize,
}

struct MetalCommands<'a> {
    device: &'a MetalDevice,
    current: Option<CurrentCommandBuffer>,

    /// Command buffers which have been submitted, and the label that was set when
    /// their operations were recorded.
    command_buffers: Vec<(CommandBuffer, Option<u32>)>,

    /// Label for operations in `current`.
    label: Option<u32>,

    /// Time when the GPU finished the last completed operation.
    last_end_time: f64,

    /// Labels and GPU times in seconds of completed operations.
    timings: Vec<(u32, f64)>,
}

fn mtl_size([width, height, depth]: [usize; 3]) -> MTLSize {
    MTLSize {
        width,
        height,
        depth,
    }
}

impl MetalCommands<'_> {
    /// Run a kernel. This does nothing if the grid is empty.
    fn dispatch_threads(
        &mut self,
        kernel: Kernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: ThreadGrid,
    ) -> Result<(), GpuError> {
        let (size, workgroup_size) = match grid {
            ThreadGrid::Threads(size) => (size, 0),
            ThreadGrid::Groups(groups, threads) => (groups, threads as u32),
        };
        if size.contains(&0) {
            return Ok(());
        }
        let pipeline = self.device.pipeline(kernel, workgroup_size)?;
        let current = match &mut self.current {
            Some(current) => current,
            None => {
                let error = || GpuError::Framework("failed to create commands".to_string());
                let (commands, encoder) = autoreleasepool(|_| {
                    let commands = self.device.queue.commandBuffer().ok_or_else(error)?;
                    let encoder = commands.computeCommandEncoder().ok_or_else(error)?;
                    Ok::<_, GpuError>((commands, encoder))
                })?;
                self.current.insert(CurrentCommandBuffer {
                    commands,
                    encoder,
                    n_ops: 0,
                })
            }
        };

        let encoder = &current.encoder;
        encoder.setComputePipelineState(&pipeline);
        for (i, slice) in buffers.iter().enumerate() {
            // Safety: The offset is inside the buffer. The command buffer
            // retains the buffer until it completes.
            unsafe {
                encoder.setBuffer_offset_atIndex(
                    Some(&slice.downcast::<MetalBuffer>().0),
                    slice.byte_offset,
                    i,
                );
            }
        }
        // Safety: The pointer is valid for the given length and the data is
        // copied by the call.
        unsafe {
            encoder.setBytes_length_atIndex(
                NonNull::from(params).cast::<c_void>(),
                params.len(),
                buffers.len(),
            );
        }
        match grid {
            ThreadGrid::Threads(size) => {
                let max_threads = pipeline.maxTotalThreadsPerThreadgroup().min(256);
                let width = size[0].min(max_threads);
                let height = size[1].min(max_threads / width);
                encoder.dispatchThreads_threadsPerThreadgroup(
                    mtl_size(size),
                    mtl_size([width, height, 1]),
                );
            }
            ThreadGrid::Groups(groups, threads) => {
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(groups),
                    mtl_size([threads, 1, 1]),
                );
            }
        }

        current.n_ops += 1;
        if current.n_ops >= OPS_PER_COMMAND_BUFFER {
            self.submit();
        }
        Ok(())
    }

    /// Start running the operations recorded so far.
    fn submit(&mut self) {
        if let Some(current) = self.current.take() {
            current.encoder.endEncoding();
            current.commands.commit();
            self.command_buffers.push((current.commands, self.label));
        }
    }

    fn wait(&mut self) -> Result<f64, GpuError> {
        let mut result = Ok(0.);
        for (commands, label) in self.command_buffers.drain(..) {
            commands.waitUntilCompleted();
            if commands.status() == MTLCommandBufferStatus::Error {
                let details = commands
                    .error()
                    .map(|err| err.localizedDescription().to_string())
                    .unwrap_or_default();
                result = Err(GpuError::Framework(details));
            }
            // The GPU can start preparing commands before the previous ones finish.
            // Count the time when they overlap once.
            let end = commands.GPUEndTime();
            let elapsed = (end - commands.GPUStartTime().max(self.last_end_time)).max(0.);
            self.last_end_time = end.max(self.last_end_time);
            if let Some(label) = label {
                self.timings.push((label, elapsed));
            }
            result = result.map(|time| time + elapsed);
        }
        result
    }
}

// Safety: `finish`, `cancel` and `drop` wait for submitted commands, and `read` copies
// to the whole destination.
unsafe impl Commands for MetalCommands<'_> {
    unsafe fn upload(
        &mut self,
        data: &[u8],
        _pool: &mut BufferPool,
    ) -> Result<Arc<dyn Buffer>, GpuError> {
        // The CPU writes to the buffer immediately, so this can't reuse one which
        // is needed by an earlier command.
        self.device.alloc_with_data(data)
    }

    unsafe fn dispatch(
        &mut self,
        kernel: Kernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: Grid,
    ) -> Result<(), GpuError> {
        let grid = match grid {
            Grid::Elements(size) => ThreadGrid::Threads(size),
            Grid::Rows { count, row_len } => {
                let n_simd_groups = (row_len / 256).clamp(1, max_simd_groups(kernel.name));
                ThreadGrid::Groups([count, 1, 1], n_simd_groups * SIMD_WIDTH)
            }
        };
        self.dispatch_threads(kernel, buffers, params, grid)
    }

    fn supports_matrix(&self, _rows: usize, _cols: usize, _strides: [usize; 2]) -> bool {
        true
    }

    unsafe fn matmul(&mut self, op: &MatMul, _pool: &mut BufferPool) -> Result<(), GpuError> {
        let params = MatMulKernelParams {
            matmul: op.params,
            window: WindowParams::default(),
        };
        let MatMulParams {
            rows,
            cols,
            b_strides: [b_row_stride, b_col_stride],
            ..
        } = op.params;
        let buffers = [op.a, op.b, op.out];
        let variant = op.params.contiguous_rows();
        let batch = op.params.batch_size();

        if rows <= MAX_FEW_ROWS && (b_row_stride == 1 || b_col_stride == 1) {
            // Number of columns computed by each threadgroup.
            let group_cols = if b_col_stride == 1 {
                4 * SIMD_WIDTH
            } else {
                FEW_ROWS_SIMD_GROUPS
            };
            let groups = [(cols as usize).div_ceil(group_cols), rows as usize, batch];
            let grid = ThreadGrid::Groups(groups, FEW_ROWS_SIMD_GROUPS * SIMD_WIDTH);
            let kernel = Kernel {
                name: "matmul_few_rows",
                variant,
            };
            return self.dispatch_threads(kernel, &buffers, params.as_bytes(), grid);
        }

        let kernel = Kernel {
            name: "matmul",
            variant,
        };
        let grid = matmul_grid(rows, cols, batch);
        self.dispatch_threads(kernel, &buffers, params.as_bytes(), grid)
    }

    unsafe fn conv(&mut self, op: &Conv, _pool: &mut BufferPool) -> Result<(), GpuError> {
        let &Conv {
            batch,
            groups,
            params: window,
            ..
        } = op;
        let rows = window.out_channels / groups;
        let cols = window.out_h * window.out_w;
        let group_in_channels = window.in_channels / groups;
        let depth = group_in_channels * window.kernel_h * window.kernel_w;
        let in_len = window.in_h * window.in_w;
        let params = MatMulKernelParams {
            matmul: MatMulParams {
                alpha: 1.,
                rows,
                cols,
                depth,
                a_strides: [depth, 1],
                b_strides: [0, 0],
                batch_shape: [groups, batch, 1],
                a_batch_strides: [rows * depth, 0, 0],
                b_batch_strides: [group_in_channels * in_len, window.in_channels * in_len, 0],
            },
            window,
        };
        let kernel = Kernel {
            name: "matmul",
            variant: 1 | 4,
        };
        let grid = matmul_grid(rows, cols, batch as usize * groups as usize);
        let buffers = [op.weights, op.input, op.out];
        self.dispatch_threads(kernel, &buffers, params.as_bytes(), grid)
    }

    fn set_label(&mut self, label: Option<u32>) {
        if label != self.label {
            self.submit();
            self.label = label;
        }
    }

    fn finish(&mut self) -> Result<f64, GpuError> {
        self.submit();
        self.wait()
    }

    fn cancel(&mut self) {
        // An encoder must be ended before it is released, and buffers can't be
        // reused until submitted operations have completed.
        if let Some(current) = self.current.take() {
            current.encoder.endEncoding();
        }
        let _ = self.wait();
    }

    fn take_timings(&mut self) -> Vec<(u32, f64)> {
        std::mem::take(&mut self.timings)
    }

    unsafe fn read(
        &mut self,
        src: BufferSlice,
        dest: &mut [MaybeUninit<u8>],
    ) -> Result<(), GpuError> {
        let buffer = src.downcast::<MetalBuffer>();
        assert!(src.byte_offset + dest.len() <= buffer.byte_len());
        // Safety: The buffer uses shared storage, so `contents` is valid for
        // `byte_len` bytes. Commands which modify it have completed.
        unsafe {
            let start = buffer.0.contents().cast().add(src.byte_offset);
            start.copy_to_nonoverlapping(NonNull::from(&mut *dest).cast::<u8>(), dest.len());
        }
        Ok(())
    }
}

impl Drop for MetalCommands<'_> {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[cfg(test)]
mod tests {
    use rten_gpu::{Device, testing};

    use super::MetalDevice;

    fn device() -> MetalDevice {
        MetalDevice::new().unwrap()
    }

    fn run_test(test: fn(&dyn Device)) {
        test(&device());
    }

    rten_gpu::device_tests!(run_test);

    #[test]
    fn test_concurrent_encoders() {
        testing::test_concurrent_encoders(&device());
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_matmul_few_rows() {
        testing::bench_matmul_few_rows(&device());
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_matmul() {
        testing::bench_matmul(&device());
    }
}
