use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

use crate::backend::Buffer;
use crate::{Device, GpuError};

/// Buffers for temporary values which can be reused by later operations.
///
/// A pool must only be used with one device.
#[derive(Debug, Default)]
pub struct BufferPool {
    buffers: Vec<PoolBuffer>,

    /// Number of times [`trim`](Self::trim) has been called.
    generation: u64,
}

#[derive(Debug)]
struct PoolBuffer {
    buffer: Arc<dyn Buffer>,

    /// Generation when the buffer was last used.
    last_used: u64,
}

/// Number of calls to [`BufferPool::trim`] that unused buffers are kept for.
const MAX_UNUSED_GENERATIONS: u64 = 8;

impl BufferPool {
    pub fn new() -> BufferPool {
        BufferPool::default()
    }

    /// Return true if there are no buffers in the pool.
    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }

    /// Return true if a buffer was allocated from this pool.
    pub(crate) fn contains(&self, buffer: &Arc<dyn Buffer>) -> bool {
        self.buffers
            .iter()
            .any(|pb| std::ptr::addr_eq(Arc::as_ptr(&pb.buffer), Arc::as_ptr(buffer)))
    }

    /// Return a buffer with at least the given size.
    ///
    /// The buffer may still be used by commands which have not completed, so it
    /// must only be modified by commands that run after them.
    pub fn alloc(
        &mut self,
        device: &dyn Device,
        byte_len: usize,
    ) -> Result<Arc<dyn Buffer>, GpuError> {
        // Find the smallest buffer which is large enough and no longer used by
        // any tensors, but don't waste a large buffer on a small tensor.
        let unused = self
            .buffers
            .iter_mut()
            .filter(|pb| Arc::strong_count(&pb.buffer) == 1)
            .filter(|pb| (byte_len..=byte_len.max(4096) * 2).contains(&pb.buffer.byte_len()))
            .min_by_key(|pb| pb.buffer.byte_len());
        if let Some(unused) = unused {
            // Pair with the release when other threads dropped their references.
            fence(Ordering::Acquire);
            unused.last_used = self.generation;
            return Ok(unused.buffer.clone());
        }

        let buffer = device.alloc(byte_len)?;
        self.buffers.push(PoolBuffer {
            buffer: buffer.clone(),
            last_used: self.generation,
        });
        Ok(buffer)
    }

    /// Free buffers which have not been used recently.
    ///
    /// This should be called after each use of a model. It allows buffers to be
    /// reused by later calls, but stops the pool growing if input sizes vary.
    pub fn trim(&mut self) {
        self.generation += 1;
        self.buffers
            .retain(|pb| self.generation - pb.last_used <= MAX_UNUSED_GENERATIONS);
    }
}
