use std::fmt;
use std::sync::{Arc, Mutex};

use cuda_core::sys::{CUdeviceptr, cuStreamSynchronize};
use cuda_core::{Context, DriverError, IntoResult, memory};
use rten_gpu::{Buffer, BufferSlice, Commands, Device, GpuError, Grid};

use crate::commands::{CutileCommands, Queue};
use crate::launch::Launcher;

/// Convert an error from the driver.
pub(crate) fn driver_error(err: DriverError) -> GpuError {
    GpuError::Framework(err.to_string())
}

/// Memory on the GPU.
pub(crate) struct CutileBuffer {
    ptr: CUdeviceptr,
    byte_len: usize,
    context: Arc<Context>,
}

impl CutileBuffer {
    fn new(context: &Arc<Context>, byte_len: usize) -> Result<CutileBuffer, GpuError> {
        context.bind_to_thread().map_err(driver_error)?;
        // Buffers can't be empty.
        let byte_len = byte_len.max(16);
        // Safety: The context is bound to this thread.
        let ptr = unsafe { memory::malloc_sync(byte_len) }.map_err(driver_error)?;
        Ok(CutileBuffer {
            ptr,
            byte_len,
            context: context.clone(),
        })
    }

    /// Return the address of a byte in the buffer.
    ///
    /// Panics if the offset is past the end of the buffer.
    pub fn address(&self, byte_offset: usize) -> CUdeviceptr {
        assert!(byte_offset <= self.byte_len);
        self.ptr + byte_offset as CUdeviceptr
    }
}

impl fmt::Debug for CutileBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CutileBuffer({} bytes)", self.byte_len)
    }
}

impl Buffer for CutileBuffer {
    fn byte_len(&self) -> usize {
        self.byte_len
    }
}

impl Drop for CutileBuffer {
    fn drop(&mut self) {
        if self.context.bind_to_thread().is_ok() {
            // Safety: Commands which use the buffer have completed.
            let _ = unsafe { memory::free_sync(self.ptr) };
        }
    }
}

/// A connection to a GPU.
pub struct CutileDevice {
    context: Arc<Context>,
    name: String,

    /// Buffer to use in place of inputs which a kernel does not use.
    unused_buffer: CutileBuffer,

    /// Queues that are not in use.
    queues: Mutex<Vec<Queue>>,
}

impl fmt::Debug for CutileDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CutileDevice")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl CutileDevice {
    /// Connect to the first GPU.
    pub fn new() -> Result<CutileDevice, GpuError> {
        let context = Context::new(0).map_err(driver_error)?;
        let name = context.device_name().map_err(driver_error)?;

        // Store compiled kernels on disk. If this fails, they are compiled in each process.
        let _ = cutile::jit_cache::enable_default();

        let device = CutileDevice {
            unused_buffer: CutileBuffer::new(&context, 0)?,
            context,
            name,
            queues: Mutex::new(Vec::new()),
        };

        // Run a small kernel, to check that the compiler is installed.
        let stream = device.context.new_stream().map_err(driver_error)?;
        let out = BufferSlice {
            buffer: &device.unused_buffer,
            byte_offset: 0,
        };
        let launcher = Launcher {
            stream: &stream,
            unused: out,
        };
        // Safety: The buffer has space for four elements. It is not used by other commands, and
        // is valid until the kernel completes because this waits for it, even if there is an
        // error.
        let launched =
            unsafe { launcher.dispatch("fill", 0, &[out], &[0], Grid::Elements([4, 1, 1])) };
        let completed = stream.synchronize().map_err(driver_error);
        launched.and(completed)?;
        Ok(device)
    }

    pub(crate) fn unused_buffer(&self) -> &CutileBuffer {
        &self.unused_buffer
    }

    /// Return a queue which can be used by later commands.
    pub(crate) fn release_queue(&self, queue: Queue) {
        self.queues.lock().unwrap().push(queue);
    }
}

// Safety: Buffers are newly allocated, and are initialized from `data`.
unsafe impl Device for CutileDevice {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn alloc(&self, byte_len: usize) -> Result<Arc<dyn Buffer>, GpuError> {
        Ok(Arc::new(CutileBuffer::new(&self.context, byte_len)?))
    }

    fn alloc_with_data(&self, data: &[u8]) -> Result<Arc<dyn Buffer>, GpuError> {
        let buffer = self.alloc(data.len())?;
        if !data.is_empty() {
            let dest = buffer.downcast::<CutileBuffer>().address(0);
            // Safety: The buffer is at least as large as `data`.
            unsafe { memory::memcpy_htod_sync(dest, data.as_ptr(), data.len()) }
                .map_err(driver_error)?;
            // The copy can return before the data has reached the GPU. It uses the default
            // stream, which the streams that `cuda-core` creates do not wait for.
            //
            // Safety: A null stream is the default stream.
            unsafe { cuStreamSynchronize(std::ptr::null_mut()).result() }.map_err(driver_error)?;
        }
        Ok(buffer)
    }

    fn commands(&self) -> Result<Box<dyn Commands + '_>, GpuError> {
        self.context.bind_to_thread().map_err(driver_error)?;
        let unused = self.queues.lock().unwrap().pop();
        let queue = match unused {
            Some(queue) => queue,
            None => Queue::new(&self.context)?,
        };
        Ok(Box::new(CutileCommands::new(self, queue)))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rten_gpu::{Device, testing};

    use super::CutileDevice;

    static DEVICE: LazyLock<CutileDevice> = LazyLock::new(|| CutileDevice::new().unwrap());

    fn run_test(test: fn(&dyn Device)) {
        testing::run_with_fewer_cases(test, &*DEVICE);
    }

    rten_gpu::device_tests!(run_test);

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
