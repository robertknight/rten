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
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLDispatchType,
    MTLFunctionConstantValues, MTLGPUFamily, MTLLibrary, MTLResourceOptions, MTLSize,
};

use rten_gpu::util::matmul_with_tiles;
use rten_gpu::winograd::{conv_with_matmul, use_winograd};
use rten_gpu::{
    Attention, AttentionParams, Buffer, BufferPool, BufferSlice, Commands, Conv, Device, GpuError,
    Grid, KernelId, Language, MAX_DIMS, MatMul, MatMulBias, MatMulParams, N_ARGS, Params,
    TileKernel, TileMatMul, UnaryOp, WindowParams, params, unary_op_constants,
};

/// Number of threads in a SIMD group.
const SIMD_WIDTH: usize = 32;

/// Maximum number of SIMD groups that work together on a row, for kernels where
/// [`TileKernel::split_rows`] is true.
const MAX_ROW_SIMD_GROUPS: usize = 8;

/// Rows and columns in the tiles computed by each threadgroup in the `matmul` kernel.
const MATMUL_TILE: [usize; 2] = [16, 32];

/// Number of rows and keys that are processed together in the `attention` kernel.
const ATTENTION_TILE: [usize; 2] = [16, 32];

/// Return the name of the kernel for attention where each head has a given size.
fn attention_kernel(depth: u32) -> Option<&'static str> {
    match depth {
        16 => Some("attention_16"),
        32 => Some("attention_32"),
        64 => Some("attention_64"),
        _ => None,
    }
}

/// Size of the blocks in the `matmul` kernel.
const MATMUL_BLOCK: usize = 8;

/// Minimum size of the part of the depth dimension which is computed by each SIMD
/// group in the `matmul` kernel, if there are several.
const MIN_MATMUL_DEPTH: usize = 32;

/// Total number of SIMD groups to use in the `matmul` kernel, if possible.
///
/// If the output has fewer tiles than this, the work for each is divided between
/// several SIMD groups.
const TARGET_MATMUL_SIMD_GROUPS: usize = 1024;

/// Return true if the `matmul_few_rows` kernel supports a matrix multiplication and is
/// expected to be faster than the `matmul` kernel.
fn use_few_rows_kernel(params: &MatMulParams) -> bool {
    let &MatMulParams {
        rows,
        cols,
        depth,
        b_strides: [b_row_stride, b_col_stride],
        ..
    } = params;
    if rows as usize >= MATMUL_BLOCK || (b_row_stride != 1 && b_col_stride != 1) {
        return false;
    }

    // The `matmul` kernel is limited by how fast `b` can be read, as long as the output is
    // large enough. `matmul_few_rows` can read it faster, but its speed is limited by
    // computation if the depth is small. These limits were measured on an M3 Pro.
    let [rows, cols, depth] = [rows, cols, depth].map(u64::from);
    let min_depth_per_row = if b_col_stride == 1 { 16 } else { 128 };
    let is_read_limited = rows == 1 || rows * min_depth_per_row <= depth;
    let has_small_output = rows * cols <= depth * 32;
    is_read_limited || has_small_output
}

/// Number of SIMD groups in each threadgroup in the `matmul_few_rows` kernel.
const FEW_ROWS_SIMD_GROUPS: usize = 16;

/// Number of operations to record before starting to run them.
///
/// Smaller values allow the GPU to start sooner, but add overhead. The first command buffer
/// has the minimum number, so that the GPU is not idle for long, and later ones have more.
const MIN_OPS_PER_COMMAND_BUFFER: usize = 8;
const MAX_OPS_PER_COMMAND_BUFFER: usize = 64;

/// Identifies a kernel which is not written using rten-tile.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct NativeKernel {
    name: &'static str,

    /// Selects between versions of the kernel. The meaning is specific to each kernel.
    variant: i32,
}

#[derive(Copy, Clone)]
enum MetalKernel<'a> {
    Tile(&'a TileKernel),
    Native(NativeKernel),
}

/// Identifies a [`MetalKernel`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum PipelineKey {
    Tile(KernelId),
    Native(NativeKernel),
}

impl MetalKernel<'_> {
    fn key(self) -> PipelineKey {
        match self {
            Self::Tile(kernel) => PipelineKey::Tile(kernel.id()),
            Self::Native(kernel) => PipelineKey::Native(kernel),
        }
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

    /// Library for kernels that are not written using rten-tile.
    library: Retained<ProtocolObject<dyn MTLLibrary>>,

    /// Libraries for kernels that are written using rten-tile, which are compiled when they
    /// are first used.
    tile_libraries: Mutex<HashMap<KernelId, Retained<ProtocolObject<dyn MTLLibrary>>>>,

    /// Pipelines for each kernel and number of threads in each threadgroup.
    pipelines: Mutex<HashMap<(PipelineKey, u32), Pipeline>>,

    /// Implementation of matrix multiplication to use instead of the `matmul` kernel. This is
    /// only set by tests.
    tile_matmul: Option<TileMatMul>,
}

impl fmt::Debug for MetalDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalDevice")
            .field("name", &self.name())
            .finish_non_exhaustive()
    }
}

/// Definitions used by all kernels.
const PRELUDE: &str = include_str!("prelude.metal");

/// Return the source of the kernels that are not written using rten-tile.
fn native_kernels() -> String {
    let mut params = vec![format!("#define MAX_DIMS {MAX_DIMS}\n")];
    MatMulKernelParams::add_definitions(&mut params);
    AttentionParams::add_definitions(&mut params);
    let unary_ops = unary_op_constants() + include_str!("unary_ops.metal");
    include_str!("kernels.metal")
        .replace("#include \"prelude.metal\"", PRELUDE)
        .replace("#include \"params.h\"", &params.concat())
        .replace("#include \"unary_ops.metal\"", &unary_ops)
}

/// Return the source of a kernel that is written using rten-tile.
fn tile_source(kernel: &TileKernel) -> Result<String, GpuError> {
    Ok(PRELUDE.to_string() + &kernel.source(Language::Metal)?)
}

fn compile_library(
    device: &ProtocolObject<dyn MTLDevice>,
    source: &str,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, GpuError> {
    // Fast math is disabled because it assumes that there are no infinities, which are commonly
    // used in attention masks.
    let options = MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    device
        .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
        .map_err(framework_error)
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

        let library = compile_library(&device, &native_kernels())?;

        Ok(MetalDevice {
            device,
            queue,
            library,
            tile_libraries: Mutex::new(HashMap::new()),
            pipelines: Mutex::new(HashMap::new()),
            tile_matmul: None,
        })
    }

    /// Return a library that contains a kernel which is written using rten-tile.
    fn tile_library(
        &self,
        kernel: &TileKernel,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, GpuError> {
        let mut libraries = self.tile_libraries.lock().unwrap();
        if let Some(library) = libraries.get(&kernel.id()) {
            return Ok(library.clone());
        }
        let library = compile_library(&self.device, &tile_source(kernel)?)?;
        libraries.insert(kernel.id(), library.clone());
        Ok(library)
    }

    /// Return a compiled kernel.
    ///
    /// `workgroup_size` is zero if the kernel doesn't depend on the number of threads in
    /// each threadgroup.
    fn pipeline(&self, kernel: MetalKernel, workgroup_size: u32) -> Result<Pipeline, GpuError> {
        let key = (kernel.key(), workgroup_size);
        let mut pipelines = self.pipelines.lock().unwrap();
        if let Some(pipeline) = pipelines.get(&key) {
            return Ok(pipeline.clone());
        }

        let (library, name, variant) = match kernel {
            MetalKernel::Tile(kernel) => (self.tile_library(kernel)?, kernel.name(), 0),
            MetalKernel::Native(kernel) => (self.library.clone(), kernel.name, kernel.variant),
        };
        let values = MTLFunctionConstantValues::new();
        // Safety: The pointers are valid and have the specified types.
        unsafe {
            values.setConstantValue_type_atIndex(
                NonNull::from(&workgroup_size).cast::<c_void>(),
                MTLDataType::UInt,
                0,
            );
            values.setConstantValue_type_atIndex(
                NonNull::from(&variant).cast::<c_void>(),
                MTLDataType::Int,
                1,
            );
        }
        let function = library
            .newFunctionWithName_constantValues_error(&NSString::from_str(name), &values)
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

        activation_args: [f32; N_ARGS],
    }
}

/// Number of threadgroups and number of threads in each, or the total number of
/// threads if the size of threadgroups should be chosen automatically.
enum ThreadGrid {
    Threads([usize; 3]),
    Groups([usize; 3], usize),
}

/// Return true if a convolution is expected to be faster if the input is first converted to a
/// matrix.
///
/// The `matmul` kernel can read elements for a convolution from the image, but this is slower
/// than reading a matrix. The time saved is proportional to the number of output channels,
/// and the time to create the matrix is not.
fn use_im2col(op: &Conv) -> bool {
    // These limits were measured on an M3 Pro.
    const MIN_CHANNELS: usize = 384;
    const MIN_OUTPUT_LEN: usize = 256 * 1024;

    // Limit on the memory used for the matrix.
    const MAX_MATRIX_BYTES: usize = 256 * 1024 * 1024;

    let window = &op.params;
    let channels = (window.out_channels / op.groups) as usize;
    let positions = window.out_h as usize * window.out_w as usize;
    let depth = [
        window.in_channels,
        window.kernel_h,
        window.kernel_w,
        op.batch,
    ];
    let matrix_bytes = depth
        .iter()
        .fold(positions * size_of::<f32>(), |size, &dim| {
            size.saturating_mul(dim as usize)
        });
    channels >= MIN_CHANNELS
        && channels * positions >= MIN_OUTPUT_LEN
        && matrix_bytes <= MAX_MATRIX_BYTES
}

/// Return the version of the `matmul` kernel and the grid for matrices with a given
/// size.
///
/// `flags` specifies the layout of the inputs and the operations to combine with the matmul.
fn matmul_kernel(
    flags: i32,
    rows: u32,
    cols: u32,
    depth: u32,
    batch: usize,
) -> (NativeKernel, ThreadGrid) {
    let [rows, cols, depth] = [rows, cols, depth].map(|size| size as usize);
    let [tile_rows, tile_cols] = MATMUL_TILE;
    let groups = [cols.div_ceil(tile_cols), rows.div_ceil(tile_rows), batch];

    let n_groups = groups.iter().product::<usize>().max(1);
    let max_simd_groups = TARGET_MATMUL_SIMD_GROUPS
        .div_ceil(n_groups)
        .min(depth / MIN_MATMUL_DEPTH);
    let (name, n_simd_groups) = match max_simd_groups {
        0..=1 => ("matmul_1", 1),
        2..=3 => ("matmul_2", 2),
        _ => ("matmul_4", 4),
    };

    let small_output = rows < tile_rows || cols < tile_cols;
    let partial_depth = !depth.is_multiple_of(MATMUL_BLOCK);
    let kernel = NativeKernel {
        name,
        variant: flags | (small_output as i32 * 8) | (partial_depth as i32 * 16),
    };
    (
        kernel,
        ThreadGrid::Groups(groups, n_simd_groups * SIMD_WIDTH),
    )
}

/// Return the flags for the bias, addend and activation in matmul kernels.
fn combined_op_flags(
    bias: Option<MatMulBias>,
    addend: Option<BufferSlice>,
    activation: UnaryOp,
) -> i32 {
    let bias = match bias {
        Some(MatMulBias::Rows(_)) => 32,
        Some(MatMulBias::Columns(_)) => 64,
        None => 0,
    };
    bias | ((addend.is_some() as i32) << 7) | (activation.code() << 8)
}

type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// Identifies a buffer that is kept alive by a command buffer.
type BufferId = *const ProtocolObject<dyn MTLBuffer>;

struct CurrentCommandBuffer {
    commands: CommandBuffer,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    n_ops: usize,

    /// Buffers which are read and written by commands since the last barrier.
    reads: Vec<BufferId>,
    writes: Vec<BufferId>,
}

impl CurrentCommandBuffer {
    /// Wait for earlier commands to complete if a command depends on them.
    ///
    /// Commands can run at the same time otherwise. The command only writes to the last
    /// buffer.
    fn add_barrier(&mut self, buffers: &[BufferSlice]) {
        let ids = buffers
            .iter()
            .map(|slice| Retained::as_ptr(&slice.downcast::<MetalBuffer>().0));
        let out = ids.clone().next_back().expect("should have an output");
        let has_conflict = ids.clone().any(|id| self.writes.contains(&id));
        if has_conflict || self.reads.contains(&out) {
            self.encoder
                .memoryBarrierWithScope(MTLBarrierScope::Buffers);
            self.reads.clear();
            self.writes.clear();
        }
        self.reads.extend(ids);
        self.writes.push(out);
    }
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
    /// Run a kernel, which only writes to the last buffer. This does nothing if the grid is
    /// empty.
    fn dispatch_threads(
        &mut self,
        kernel: MetalKernel,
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
                    let encoder = commands
                        .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                        .ok_or_else(error)?;
                    Ok::<_, GpuError>((commands, encoder))
                })?;
                self.current.insert(CurrentCommandBuffer {
                    commands,
                    encoder,
                    n_ops: 0,
                    reads: Vec::new(),
                    writes: Vec::new(),
                })
            }
        };

        current.add_barrier(buffers);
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
        let max_ops = (MIN_OPS_PER_COMMAND_BUFFER * (self.command_buffers.len() + 1))
            .min(MAX_OPS_PER_COMMAND_BUFFER);
        if current.n_ops >= max_ops {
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
        kernel: &TileKernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: Grid,
    ) -> Result<(), GpuError> {
        let grid = match grid {
            Grid::Elements(size) => ThreadGrid::Threads(size),
            Grid::Rows { count, row_len } => {
                let n_simd_groups = if kernel.split_rows() {
                    (row_len / 256).clamp(1, MAX_ROW_SIMD_GROUPS)
                } else {
                    1
                };
                ThreadGrid::Groups([count, 1, 1], n_simd_groups * SIMD_WIDTH)
            }
            Grid::Tiles { count, threads } => ThreadGrid::Groups(count, threads),
        };
        self.dispatch_threads(MetalKernel::Tile(kernel), buffers, params, grid)
    }

    fn supports_matrix(&self, rows: usize, cols: usize, strides: [usize; 2]) -> bool {
        rows.min(cols) < MATMUL_BLOCK || strides.contains(&1)
    }

    unsafe fn matmul(&mut self, op: &MatMul, _pool: &mut BufferPool) -> Result<(), GpuError> {
        if let Some(implementation) = self.device.tile_matmul
            && !use_few_rows_kernel(&op.params)
        {
            // Safety: This has the same requirements.
            return unsafe { matmul_with_tiles(self, op, implementation) };
        }

        let params = MatMulKernelParams {
            matmul: op.params,
            window: WindowParams::default(),
            activation_args: op.activation.args(),
        };
        let MatMulParams {
            rows,
            cols,
            depth,
            b_strides: [_, b_col_stride],
            ..
        } = op.params;
        // Pass any buffer in place of the bias and addend if they are not used.
        let bias = match op.bias {
            Some(MatMulBias::Rows(bias) | MatMulBias::Columns(bias)) => bias,
            None => op.a,
        };
        let buffers = [op.a, op.b, bias, op.addend.unwrap_or(op.a), op.out];
        let variant =
            op.params.contiguous_rows() | combined_op_flags(op.bias, op.addend, op.activation);
        let batch = op.params.batch_size();

        if use_few_rows_kernel(&op.params) {
            // Number of columns computed by each threadgroup.
            let group_cols = if b_col_stride == 1 {
                4 * SIMD_WIDTH
            } else {
                FEW_ROWS_SIMD_GROUPS
            };
            let groups = [(cols as usize).div_ceil(group_cols), rows as usize, batch];
            let grid = ThreadGrid::Groups(groups, FEW_ROWS_SIMD_GROUPS * SIMD_WIDTH);
            let kernel = NativeKernel {
                name: "matmul_few_rows",
                variant,
            };
            return self.dispatch_threads(
                MetalKernel::Native(kernel),
                &buffers,
                params.as_bytes(),
                grid,
            );
        }

        let (kernel, grid) = matmul_kernel(variant, rows, cols, depth, batch);
        self.dispatch_threads(
            MetalKernel::Native(kernel),
            &buffers,
            params.as_bytes(),
            grid,
        )
    }

    unsafe fn conv(&mut self, op: &Conv, pool: &mut BufferPool) -> Result<(), GpuError> {
        if use_winograd(op) || use_im2col(op) {
            let device = self.device;
            // Safety: This has the same requirements.
            return unsafe { conv_with_matmul(self, device, op, pool) };
        }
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
            activation_args: op.activation.args(),
        };
        let n_matrices = batch as usize * groups as usize;
        let flags =
            1 | 4 | combined_op_flags(op.bias.map(MatMulBias::Rows), op.addend, op.activation);
        let (kernel, grid) = matmul_kernel(flags, rows, cols, depth, n_matrices);
        // Pass any buffer in place of the bias and addend if they are not used.
        let buffers = [
            op.weights,
            op.input,
            op.bias.unwrap_or(op.weights),
            op.addend.unwrap_or(op.weights),
            op.out,
        ];
        self.dispatch_threads(
            MetalKernel::Native(kernel),
            &buffers,
            params.as_bytes(),
            grid,
        )
    }

    fn use_attention(&self, params: &AttentionParams) -> bool {
        attention_kernel(params.depth).is_some()
            && params.rows as usize >= ATTENTION_TILE[0]
            && params.keys as usize >= ATTENTION_TILE[1]
            && params.has_contiguous_inputs()
    }

    unsafe fn attention(&mut self, op: &Attention) -> Result<(), GpuError> {
        let params = &op.params;
        let name = attention_kernel(params.depth)
            .filter(|_| self.use_attention(params))
            .ok_or(GpuError::Unsupported("attention with these shapes"))?;
        let kernel = NativeKernel {
            name,
            variant: (params.q_strides[1] == 1) as i32
                | ((params.k_strides[1] == 1) as i32) << 1
                | ((params.v_strides[1] == 1) as i32) << 2
                | (op.bias.is_some() as i32) << 3
                | (op.flush_nans as i32) << 4,
        };
        let groups = [
            (params.rows as usize).div_ceil(ATTENTION_TILE[0]),
            params.batch_size(),
            1,
        ];
        // Pass any buffer in place of the bias if there isn't one.
        let buffers = [op.q, op.k, op.v, op.bias.unwrap_or(op.q), op.out];
        let grid = ThreadGrid::Groups(groups, SIMD_WIDTH);
        self.dispatch_threads(
            MetalKernel::Native(kernel),
            &buffers,
            params.as_bytes(),
            grid,
        )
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

    fn read(&mut self, src: BufferSlice, dest: &mut [MaybeUninit<u8>]) -> Result<(), GpuError> {
        let buffer = src.downcast::<MetalBuffer>();
        assert!(src.byte_offset + dest.len() <= buffer.byte_len());
        self.finish()?;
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
    use objc2_metal::MTLCreateSystemDefaultDevice;
    use rten_gpu::{Device, TileMatMul, testing, tile_kernel_variants};

    use super::{MetalDevice, compile_library, tile_source};

    fn device() -> MetalDevice {
        MetalDevice::new().unwrap()
    }

    fn run_test(test: fn(&dyn Device)) {
        test(&device());
    }

    rten_gpu::device_tests!(run_test);

    fn tile_device(implementation: TileMatMul) -> MetalDevice {
        let mut device = device();
        device.tile_matmul = Some(implementation);
        device
    }

    #[test]
    fn test_tile_matmul() {
        for implementation in [TileMatMul::Blocks, TileMatMul::Shared] {
            let device = tile_device(implementation);
            testing::test_matmul(&device);
            testing::test_matmul_bias(&device);
        }
    }

    #[test]
    fn test_compile_tile_kernels() {
        let device = MTLCreateSystemDefaultDevice().unwrap();
        testing::for_each_parallel(tile_kernel_variants(), |kernel| {
            compile_library(&device, &tile_source(&kernel).unwrap())
                .unwrap_or_else(|err| panic!("{kernel:?}: {err}"));
        });
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_tile_matmul() {
        testing::bench_matmul(&tile_device(TileMatMul::Blocks));
    }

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
    fn bench_conv_depthwise() {
        testing::bench_conv_depthwise(&device());
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_conv_transpose() {
        testing::bench_conv_transpose(&device());
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_attention() {
        testing::bench_attention(&device());
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_conv() {
        testing::bench_conv(&device());
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_matmul() {
        testing::bench_matmul(&device());
    }
}
