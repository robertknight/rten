use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int};
use std::fmt;
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex};

use cudarc::cublas::sys as blas;
use cudarc::driver::sys as cuda;
use cudarc::nvrtc::sys as nvrtc;
use rten_gpu::{
    Buffer, Commands, Device, GpuError, Kernel, Language, TileMatMul, kernel_signatures,
    params_source, tile_kernel,
};

use crate::commands::{CudaCommands, Queue};

/// Convert the result of a driver function.
pub(crate) fn check(result: cuda::CUresult) -> Result<(), GpuError> {
    if result == cuda::CUresult::CUDA_SUCCESS {
        return Ok(());
    }
    let mut message = null();
    // Safety: `message` is set to a static string if this succeeds.
    let details = unsafe {
        if cuda::cuGetErrorString(result, &mut message) == cuda::CUresult::CUDA_SUCCESS {
            CStr::from_ptr(message).to_string_lossy().into_owned()
        } else {
            format!("{result:?}")
        }
    };
    Err(GpuError::Framework(details))
}

/// Convert the result of a cuBLAS function.
pub(crate) fn check_blas(result: blas::cublasStatus_t) -> Result<(), GpuError> {
    if result == blas::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(GpuError::Framework(format!("cuBLAS error {result:?}")))
    }
}

/// Connection to a GPU's driver.
///
/// This is the device's primary context. It is not released until the process
/// exits, so buffers can outlive the [`CudaDevice`].
#[derive(Copy, Clone)]
pub(crate) struct Context(cuda::CUcontext);

// Safety: Contexts can be used from any thread.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    /// Use this context for driver calls made by the current thread.
    pub fn bind(self) -> Result<(), GpuError> {
        // Safety: The context is valid.
        check(unsafe { cuda::cuCtxSetCurrent(self.0) })
    }
}

/// Memory on the GPU.
pub(crate) struct CudaBuffer {
    ptr: cuda::CUdeviceptr,
    byte_len: usize,
    context: Context,
}

impl CudaBuffer {
    /// Return the address of a byte in the buffer.
    ///
    /// Panics if the offset is past the end of the buffer.
    pub fn address(&self, byte_offset: usize) -> cuda::CUdeviceptr {
        assert!(byte_offset <= self.byte_len);
        self.ptr + byte_offset as cuda::CUdeviceptr
    }
}

impl fmt::Debug for CudaBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CudaBuffer({} bytes)", self.byte_len)
    }
}

impl Buffer for CudaBuffer {
    fn byte_len(&self) -> usize {
        self.byte_len
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.context.bind().is_ok() {
            // Safety: Commands which use the buffer have completed.
            unsafe { cuda::cuMemFree_v2(self.ptr) };
        }
    }
}

/// Return the definitions used by all kernels.
fn prelude() -> String {
    let params = params_source();
    include_str!("prelude.cu").replace("\n#include \"params.h\"", &format!("\n{params}"))
}

/// Compiled kernels. This is not unloaded until the process exits.
struct Module(cuda::CUmodule);

impl Module {
    /// Compile kernels for a version of the GPU architecture.
    fn compile(source: String, (major, minor): (c_int, c_int)) -> Result<Module, GpuError> {
        let check = |result: nvrtc::nvrtcResult| {
            if result == nvrtc::nvrtcResult::NVRTC_SUCCESS {
                Ok(())
            } else {
                Err(GpuError::Framework(format!("NVRTC error {result:?}")))
            }
        };

        let source = CString::new(source).expect("source contains null");
        let mut program = null_mut();
        // Safety: Strings are null-terminated.
        check(unsafe {
            nvrtc::nvrtcCreateProgram(
                &mut program,
                source.as_ptr(),
                c"kernels.cu".as_ptr(),
                0,
                null(),
                null(),
            )
        })?;

        let arch = CString::new(format!("--gpu-architecture=sm_{major}{minor}")).unwrap();
        let options = [arch.as_ptr()];
        // Safety: `program` is valid until it is destroyed below. Buffers have
        // the sizes returned by NVRTC.
        let result = unsafe {
            let compiled =
                nvrtc::nvrtcCompileProgram(program, options.len() as c_int, options.as_ptr());
            if compiled == nvrtc::nvrtcResult::NVRTC_SUCCESS {
                let mut size = 0;
                check(nvrtc::nvrtcGetCUBINSize(program, &mut size)).and_then(|_| {
                    let mut binary = vec![0u8; size];
                    check(nvrtc::nvrtcGetCUBIN(
                        program,
                        binary.as_mut_ptr().cast::<c_char>(),
                    ))?;
                    Ok(binary)
                })
            } else {
                let mut size = 0;
                nvrtc::nvrtcGetProgramLogSize(program, &mut size);
                let mut log = vec![0u8; size];
                nvrtc::nvrtcGetProgramLog(program, log.as_mut_ptr().cast::<c_char>());
                Err(GpuError::Framework(format!(
                    "failed to compile kernels: {compiled:?} {}",
                    String::from_utf8_lossy(&log).trim_end_matches('\0')
                )))
            }
        };
        // Safety: The program is not used again.
        unsafe { nvrtc::nvrtcDestroyProgram(&mut program) };
        let binary = result?;

        let mut module = null_mut();
        // Safety: `binary` is a valid module.
        self::check(unsafe { cuda::cuModuleLoadData(&mut module, binary.as_ptr().cast()) })?;
        Ok(Module(module))
    }

    fn function(&self, name: &str) -> Result<cuda::CUfunction, GpuError> {
        let name = CString::new(name).unwrap();
        let mut function = null_mut();
        // Safety: The module is valid and the name is null-terminated.
        check(unsafe { cuda::cuModuleGetFunction(&mut function, self.0, name.as_ptr()) })?;
        Ok(function)
    }
}

/// A connection to a GPU and its compiled kernels.
pub struct CudaDevice {
    context: Context,
    name: String,

    /// Version of the GPU's architecture.
    arch: (c_int, c_int),
    kernels: HashMap<&'static str, cuda::CUfunction>,

    /// Kernels that are written using rten-tile, which are compiled when they are first used.
    tile_kernels: Mutex<HashMap<Kernel, cuda::CUfunction>>,

    /// Queues that are not in use.
    queues: Mutex<Vec<Queue>>,

    /// Implementation of matrix multiplication to use instead of cuBLAS. This is only set by
    /// tests.
    pub(crate) tile_matmul: Option<TileMatMul>,
}

// Safety: Functions can be launched from any thread.
unsafe impl Send for CudaDevice {}
unsafe impl Sync for CudaDevice {}

impl fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaDevice")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl CudaDevice {
    /// Connect to the first GPU and compile the kernels.
    pub fn new() -> Result<CudaDevice, GpuError> {
        // Calling a function in a missing library panics.
        //
        // Safety: Loading these libraries has no preconditions.
        let missing = unsafe {
            if !cuda::is_culib_present() {
                Some("the NVIDIA driver")
            } else if !nvrtc::is_culib_present() {
                Some("NVRTC")
            } else if !blas::is_culib_present() {
                Some("cuBLAS")
            } else {
                None
            }
        };
        if let Some(name) = missing {
            return Err(GpuError::Framework(format!("{name} is not installed")));
        }

        let mut device = 0;
        let mut context = null_mut();
        let mut name = [0 as c_char; 256];
        let mut version = (0, 0);
        // Safety: Pointers are valid, and the driver is initialized first.
        unsafe {
            check(cuda::cuInit(0))?;
            check(cuda::cuDeviceGet(&mut device, 0))?;
            check(cuda::cuDevicePrimaryCtxRetain(&mut context, device))?;
            check(cuda::cuDeviceGetName(
                name.as_mut_ptr(),
                name.len() as c_int,
                device,
            ))?;
            use cuda::CUdevice_attribute_enum as Attribute;
            check(cuda::cuDeviceGetAttribute(
                &mut version.0,
                Attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                device,
            ))?;
            check(cuda::cuDeviceGetAttribute(
                &mut version.1,
                Attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                device,
            ))?;
        }
        let context = Context(context);
        context.bind()?;

        let kernels = include_str!("kernels.cu").replace(
            "#include \"wgsl_kernels.cu\"",
            include_str!("wgsl_kernels.cu"),
        );
        let source = kernels.replace("#include \"prelude.cu\"", &prelude());
        let module = Module::compile(source, version)?;
        let kernels = kernel_signatures()
            .iter()
            .map(|kernel| Ok((kernel.name, module.function(kernel.name)?)))
            .collect::<Result<_, GpuError>>()?;

        // Safety: The driver returns a null-terminated string.
        let name = unsafe { CStr::from_ptr(name.as_ptr()) };
        Ok(CudaDevice {
            context,
            name: name.to_string_lossy().into_owned(),
            arch: version,
            kernels,
            tile_kernels: Mutex::new(HashMap::new()),
            queues: Mutex::new(Vec::new()),
            tile_matmul: None,
        })
    }

    /// Return a compiled kernel. The device's context must be bound.
    pub(crate) fn kernel(&self, kernel: Kernel) -> Result<cuda::CUfunction, GpuError> {
        if let Some(tile_kernel) = tile_kernel(kernel) {
            let mut kernels = self.tile_kernels.lock().unwrap();
            if let Some(function) = kernels.get(&kernel) {
                return Ok(*function);
            }
            let source = prelude() + &tile_kernel.source(Language::Cuda)?;
            let function = Module::compile(source, self.arch)?.function(kernel.name)?;
            kernels.insert(kernel, function);
            return Ok(function);
        }
        self.kernels
            .get(kernel.name)
            .copied()
            .ok_or(GpuError::Unsupported("kernel is not available"))
    }

    /// Return a queue which can be used by later commands.
    pub(crate) fn release_queue(&self, queue: Queue) {
        self.queues.lock().unwrap().push(queue);
    }
}

impl Drop for CudaDevice {
    fn drop(&mut self) {
        // Free queues here because the context must be bound.
        if self.context.bind().is_ok() {
            self.queues.lock().unwrap().clear();
        }
    }
}

// Safety: Buffers are newly allocated, and are initialized from `data`.
unsafe impl Device for CudaDevice {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn alloc(&self, byte_len: usize) -> Result<Arc<dyn Buffer>, GpuError> {
        self.context.bind()?;
        // Buffers can't be empty.
        let byte_len = byte_len.max(16);
        let mut ptr = 0;
        // Safety: `ptr` is valid.
        check(unsafe { cuda::cuMemAlloc_v2(&mut ptr, byte_len) })?;
        Ok(Arc::new(CudaBuffer {
            ptr,
            byte_len,
            context: self.context,
        }))
    }

    fn alloc_with_data(&self, data: &[u8]) -> Result<Arc<dyn Buffer>, GpuError> {
        let buffer = self.alloc(data.len())?;
        if !data.is_empty() {
            let dest = buffer.downcast::<CudaBuffer>().address(0);
            // Safety: The buffer is at least as large as `data`.
            check(unsafe { cuda::cuMemcpyHtoD_v2(dest, data.as_ptr().cast(), data.len()) })?;
        }
        Ok(buffer)
    }

    fn commands(&self) -> Result<Box<dyn Commands + '_>, GpuError> {
        self.context.bind()?;
        let unused = self.queues.lock().unwrap().pop();
        let queue = match unused {
            Some(queue) => queue,
            None => Queue::new()?,
        };
        Ok(Box::new(CudaCommands::new(self, queue)))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rten_gpu::{Device, TileMatMul, testing};

    use super::CudaDevice;

    static DEVICE: LazyLock<CudaDevice> = LazyLock::new(|| CudaDevice::new().unwrap());

    fn run_test(test: fn(&dyn Device)) {
        test(&*DEVICE);
    }

    rten_gpu::device_tests!(run_test);

    static TILE_DEVICE: LazyLock<CudaDevice> = LazyLock::new(|| {
        let mut device = CudaDevice::new().unwrap();
        device.tile_matmul = Some(TileMatMul::Shared);
        device
    });

    #[test]
    fn test_tile_matmul() {
        testing::test_matmul(&*TILE_DEVICE);
        testing::test_matmul_bias(&*TILE_DEVICE);
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_tile_matmul() {
        testing::bench_matmul(&*TILE_DEVICE);
    }

    #[test]
    fn test_concurrent_encoders() {
        testing::test_concurrent_encoders(&*DEVICE);
    }

    #[test]
    fn test_tf32() {
        testing::test_tf32(&*DEVICE);
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_matmul_few_rows() {
        testing::bench_matmul_few_rows(&*DEVICE);
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_matmul() {
        testing::bench_matmul(&*DEVICE);
    }
}
