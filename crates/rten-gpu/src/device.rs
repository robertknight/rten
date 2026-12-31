use std::fmt::Debug;
use std::sync::Arc;

use crate::GpuError;
use crate::backend::{Buffer, CachedKernel, Commands, KernelFormat};
use crate::tensor::{Element, Tensor, as_bytes, checked_len};

/// A connection to a GPU.
///
/// # Safety
///
/// Buffers must not be used by anything else when they are allocated, and their content
/// must be initialized.
pub unsafe trait Device: Debug + Send + Sync {
    /// Return the name of the GPU.
    fn name(&self) -> String;

    /// Return the format of the kernels that the device runs.
    fn kernel_format(&self) -> KernelFormat;

    /// Compile a kernel, if it has not been used before. This is done when it is first used
    /// otherwise.
    fn compile(&self, kernel: &CachedKernel) -> Result<(), GpuError>;

    /// Allocate a buffer with at least the given size, which can be zero.
    ///
    /// The content is initialized, so it is safe to read, but the values are unspecified. Devices
    /// should use zeros, unless there is a reason to use something else.
    fn alloc(&self, byte_len: usize) -> Result<Arc<dyn Buffer>, GpuError>;

    /// Allocate a buffer and copy `data`, which can be empty, to the start of it.
    fn alloc_with_data(&self, data: &[u8]) -> Result<Arc<dyn Buffer>, GpuError>;

    /// Start recording commands.
    fn commands(&self) -> Result<Box<dyn Commands + '_>, GpuError>;
}

impl dyn Device + '_ {
    /// Create a tensor by copying elements from `data`.
    ///
    /// Panics if the length of `data` does not match the shape.
    pub fn tensor<T: Element>(&self, data: &[T], shape: &[usize]) -> Result<Tensor, GpuError> {
        assert_eq!(Some(data.len()), checked_len(shape));
        let buffer = self.alloc_with_data(as_bytes(data))?;
        Ok(Tensor::from_buffer(buffer, T::DTYPE, shape, None))
    }
}
