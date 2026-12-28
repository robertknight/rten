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

use rten_gpu::{
    Buffer, BufferPool, BufferSlice, Commands, Device, GpuError, Grid, KernelId, Language,
    NativeKernel, NativeLibrary, TileKernel,
};

/// Number of threads in a SIMD group.
const SIMD_WIDTH: usize = 32;

/// Maximum number of SIMD groups that work together on a row, for kernels where
/// [`TileKernel::split_rows`] is true.
const MAX_ROW_SIMD_GROUPS: usize = 8;

/// Number of operations to record before starting to run them.
///
/// Smaller values allow the GPU to start sooner, but add overhead. The first command buffer
/// has the minimum number, so that the GPU is not idle for long, and later ones have more.
const MIN_OPS_PER_COMMAND_BUFFER: usize = 8;
const MAX_OPS_PER_COMMAND_BUFFER: usize = 64;

/// Identifies a kernel.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum KernelKey {
    Tile(KernelId),
    Native {
        library: LibraryId,
        name: &'static str,
        variant: i32,
    },
}

/// Address of a [`NativeLibrary`]. These are never freed, so it is unique.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct LibraryId(usize);

impl LibraryId {
    fn new(library: &'static NativeLibrary) -> LibraryId {
        LibraryId(std::ptr::from_ref(library).addr())
    }
}

#[derive(Copy, Clone)]
enum MetalKernel<'a> {
    Tile(&'a TileKernel),
    Native(&'a NativeKernel),
}

impl MetalKernel<'_> {
    fn key(self) -> KernelKey {
        match self {
            Self::Tile(kernel) => KernelKey::Tile(kernel.id()),
            Self::Native(kernel) => KernelKey::Native {
                library: LibraryId::new(kernel.library),
                name: kernel.name,
                variant: kernel.variant,
            },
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

type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// A connection to the GPU and a cache of compiled kernels.
pub struct MetalDevice {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,

    /// Libraries for kernels that are written using rten-tile, which are compiled when they
    /// are first used.
    tile_libraries: Mutex<HashMap<KernelId, Library>>,

    /// Compiled [`NativeLibrary`]s.
    native_libraries: Mutex<HashMap<LibraryId, Library>>,

    /// Pipelines for each kernel and number of threads in each threadgroup.
    pipelines: Mutex<HashMap<(KernelKey, u32), Pipeline>>,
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

/// Return the source of a kernel that is written using rten-tile.
fn tile_source(kernel: &TileKernel) -> Result<String, GpuError> {
    Ok(PRELUDE.to_string() + &kernel.source(Language::Metal)?)
}

fn compile_library(
    device: &ProtocolObject<dyn MTLDevice>,
    source: &str,
) -> Result<Library, GpuError> {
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
    /// Connect to the default GPU.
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

        Ok(MetalDevice {
            device,
            queue,
            tile_libraries: Mutex::new(HashMap::new()),
            native_libraries: Mutex::new(HashMap::new()),
            pipelines: Mutex::new(HashMap::new()),
        })
    }

    /// Return a library that contains a kernel which is written using rten-tile.
    fn tile_library(&self, kernel: &TileKernel) -> Result<Library, GpuError> {
        let existing = self
            .tile_libraries
            .lock()
            .unwrap()
            .get(&kernel.id())
            .cloned();
        if let Some(library) = existing {
            return Ok(library);
        }
        // Unlock the map, so that other threads can compile kernels at the same time.
        let library = compile_library(&self.device, &tile_source(kernel)?)?;
        let mut libraries = self.tile_libraries.lock().unwrap();
        libraries.insert(kernel.id(), library.clone());
        Ok(library)
    }

    fn native_library(&self, library: &'static NativeLibrary) -> Result<Library, GpuError> {
        let mut libraries = self.native_libraries.lock().unwrap();
        let id = LibraryId::new(library);
        if let Some(library) = libraries.get(&id) {
            return Ok(library.clone());
        }
        let source = PRELUDE.to_string() + &(library.source)();
        let library = compile_library(&self.device, &source)?;
        libraries.insert(id, library.clone());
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
            MetalKernel::Native(kernel) => {
                let library = self.native_library(kernel.library)?;
                (library, kernel.name, kernel.variant)
            }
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

    fn language(&self) -> Option<Language> {
        Some(Language::Metal)
    }

    fn compile(&self, kernel: &TileKernel) -> Result<(), GpuError> {
        self.tile_library(kernel)?;
        Ok(())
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

/// Number of threadgroups and number of threads in each, or the total number of
/// threads if the size of threadgroups should be chosen automatically.
enum ThreadGrid {
    Threads([usize; 3]),
    Groups([usize; 3], usize),
}

impl ThreadGrid {
    /// `row_simd_groups` returns the number of SIMD groups to use for a row with a given length.
    fn new(grid: Grid, row_simd_groups: impl Fn(usize) -> usize) -> ThreadGrid {
        match grid {
            Grid::Elements(size) => Self::Threads(size),
            Grid::Rows { count, row_len } => {
                Self::Groups([count, 1, 1], row_simd_groups(row_len) * SIMD_WIDTH)
            }
            Grid::Tiles { count, threads } => Self::Groups(count, threads),
        }
    }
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
        let n_simd_groups = |row_len: usize| {
            if kernel.split_rows() {
                (row_len / 256).clamp(1, MAX_ROW_SIMD_GROUPS)
            } else {
                1
            }
        };
        let grid = ThreadGrid::new(grid, n_simd_groups);
        self.dispatch_threads(MetalKernel::Tile(kernel), buffers, params, grid)
    }

    unsafe fn dispatch_native(
        &mut self,
        kernel: &NativeKernel,
        buffers: &[BufferSlice],
        params: &[u8],
        grid: Grid,
    ) -> Result<(), GpuError> {
        let grid = ThreadGrid::new(grid, |_| 1);
        self.dispatch_threads(MetalKernel::Native(kernel), buffers, params, grid)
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
    use rten_gpu::{BufferPool, Device, Encoder, Grid, NativeKernel, NativeLibrary, params};

    use super::MetalDevice;

    fn run_test(test: fn(&dyn Device)) {
        test(&MetalDevice::new().unwrap());
    }

    rten_gpu::device_tests!(run_test);

    #[test]
    fn test_native_kernel() {
        params! {
            struct OffsetParams {
                offset: f32,
            }
        }

        static LIBRARY: NativeLibrary = NativeLibrary {
            source: || {
                "constant int VARIANT [[function_constant(1)]];
                kernel void add_offset(
                    device const float* a [[buffer(0)]],
                    device float* result [[buffer(1)]],
                    constant float& offset [[buffer(2)]],
                    uint index [[thread_position_in_grid]]
                ) {
                    result[index] = a[index] + offset + VARIANT;
                }"
                .to_string()
            },
        };

        let device = MetalDevice::new().unwrap();
        let mut encoder = Encoder::new(&device, BufferPool::new()).unwrap();
        let a = encoder.tensor(&[1f32, 2., 3.], &[3]).unwrap();
        let grid = Grid::Elements([3, 1, 1]);
        for variant in [0, 10] {
            let kernel = NativeKernel {
                library: &LIBRARY,
                name: "add_offset",
                variant,
            };
            let out = encoder.alloc(&[3]).unwrap();
            let params = OffsetParams { offset: 0.5 };
            // Safety: The arguments match the kernel, which accesses three elements.
            unsafe { encoder.dispatch_native(&kernel, &[&a], &out, &params, grid) }.unwrap();
            let mut data: Vec<f32> = Vec::new();
            encoder.read(&out, &mut data).unwrap();
            assert_eq!(data, [1.5, 2.5, 3.5].map(|x| x + variant as f32));
        }
    }
}
