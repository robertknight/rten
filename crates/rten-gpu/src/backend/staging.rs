use crate::GpuError;

/// Memory that is accessible from the CPU, which the GPU can copy from.
///
/// # Safety
///
/// `ptr` must return a pointer to `byte_len` bytes that are valid for writes
/// until this is dropped.
pub unsafe trait HostMemory: Sized {
    fn ptr(&self) -> *mut u8;
    fn byte_len(&self) -> usize;
}

/// Holds data that is being copied to the GPU.
pub struct Staging<M> {
    buffers: Vec<M>,

    /// Number of bytes used in the last entry of `buffers`.
    used: usize,
}

impl<M> Default for Staging<M> {
    fn default() -> Self {
        Staging {
            buffers: Vec::new(),
            used: 0,
        }
    }
}

impl<M: HostMemory> Staging<M> {
    const MIN_BUFFER_SIZE: usize = 1 << 20;

    /// Copy data to host memory and return its location.
    ///
    /// This is valid until [`reset`](Self::reset) is called. If more memory is
    /// needed, `alloc` is called with the minimum size to allocate.
    ///
    /// Panics if `alloc` returns less memory than this.
    pub fn push(
        &mut self,
        data: &[u8],
        alloc: impl FnOnce(usize) -> Result<M, GpuError>,
    ) -> Result<(&M, usize), GpuError> {
        let has_space = self
            .buffers
            .last()
            .is_some_and(|buffer| buffer.byte_len() - self.used >= data.len());
        if !has_space {
            // Only the largest buffer is kept by `reset`. Increase the size each
            // time, so that similar runs later will fit in one buffer.
            let prev_size = self.buffers.last().map_or(0, |buffer| buffer.byte_len());
            let min_size = Self::MIN_BUFFER_SIZE.max(prev_size * 2);
            let buffer = alloc(data.len().max(min_size))?;
            assert!(buffer.byte_len() >= data.len());
            self.buffers.push(buffer);
            self.used = 0;
        }
        let buffer = self.buffers.last().unwrap();
        let offset = self.used;
        // Safety: There is enough unused space after `offset`.
        unsafe {
            let dest = buffer.ptr().add(offset);
            dest.copy_from_nonoverlapping(data.as_ptr(), data.len());
        }
        self.used += data.len();
        Ok((buffer, offset))
    }

    /// Allow the memory to be reused. The caller must wait for copies from it to
    /// complete first.
    pub fn reset(&mut self) {
        // Keep the largest buffer.
        self.buffers.sort_by_key(|buffer| buffer.byte_len());
        self.buffers.drain(..self.buffers.len().saturating_sub(1));
        self.used = 0;
    }
}
