//! Utilities for implementing [`Device`](crate::Device) and [`Commands`](crate::Commands).

use std::path::Path;

use crate::{CachedKernel, GpuError, Language};

/// The code of a kernel that a device compiles.
pub enum ShaderCode<'a> {
    Source(Language, &'a str),
    SpirV(&'a [u32]),
}

/// Write the code of a kernel to a file, if the environment variable `RTEN_DUMP_GPU_SHADERS` is set
/// to the path of a directory.
///
/// Devices should call this before compiling a kernel, so that the code is available if this
/// fails. The directory is created if needed. Existing files are replaced.
pub fn dump_shader(kernel: &CachedKernel, code: ShaderCode) -> Result<(), GpuError> {
    let Some(dir) = std::env::var_os("RTEN_DUMP_GPU_SHADERS") else {
        return Ok(());
    };
    let (extension, content) = match code {
        ShaderCode::Source(language, source) => {
            let extension = match language {
                Language::Metal => "metal",
                Language::Cuda => "cu",
            };
            (extension, format!("// {kernel:?}\n{source}").into_bytes())
        }
        ShaderCode::SpirV(words) => {
            let bytes = words.iter().flat_map(|word| word.to_le_bytes());
            ("spv", bytes.collect())
        }
    };
    let dir = Path::new(&dir);
    // Variants of a kernel have the same name.
    let path = dir.join(format!(
        "{}_{}.{extension}",
        kernel.kernel().name(),
        kernel.id()
    ));
    std::fs::create_dir_all(dir)
        .and_then(|_| std::fs::write(&path, content))
        .map_err(|err| GpuError::Framework(format!("failed to write {}: {err}", path.display())))
}

/// Measures the time spent on commands with each label.
///
/// `E` identifies an event which records the time when the GPU reaches it.
pub struct Timer<E> {
    /// Label for the next command.
    label: Option<u32>,

    /// Event recorded before the first command with the current label.
    start: Option<E>,

    /// Events recorded before and after commands with the same label.
    sections: Vec<(E, E, Option<u32>)>,

    /// Labels and times in seconds of completed commands.
    timings: Vec<(u32, f64)>,
}

impl<E> Default for Timer<E> {
    fn default() -> Self {
        Timer {
            label: None,
            start: None,
            sections: Vec::new(),
            timings: Vec::new(),
        }
    }
}

impl<E> Timer<E> {
    /// Prepare to record a command, using `record` to record an event if needed.
    pub fn begin_command(
        &mut self,
        record: impl FnOnce() -> Result<E, GpuError>,
    ) -> Result<(), GpuError> {
        if self.start.is_none() {
            self.start = Some(record()?);
        }
        Ok(())
    }

    /// End the current section, if there are any commands in it.
    pub fn end_section(
        &mut self,
        record: impl FnOnce() -> Result<E, GpuError>,
    ) -> Result<(), GpuError> {
        if let Some(start) = self.start.take() {
            self.sections.push((start, record()?, self.label));
        }
        Ok(())
    }

    /// Return true if there are commands since the last call to
    /// [`end_section`](Self::end_section).
    pub fn in_section(&self) -> bool {
        self.start.is_some()
    }

    /// Return the label for the next command.
    pub fn label(&self) -> Option<u32> {
        self.label
    }

    /// Set the label for the next command. The caller must end the current section
    /// first.
    pub fn set_label(&mut self, label: Option<u32>) {
        debug_assert!(self.start.is_none());
        self.label = label;
    }

    /// Update the timings. The caller must end the current section and wait for all
    /// commands to complete first.
    ///
    /// `elapsed` returns the time in seconds between two events, which are not
    /// used again. This returns the total time.
    pub fn complete(
        &mut self,
        mut elapsed: impl FnMut(E, E) -> Result<f64, GpuError>,
    ) -> Result<f64, GpuError> {
        let mut total = Ok(0.);
        for (start, end, label) in self.sections.drain(..) {
            let seconds = elapsed(start, end);
            if let (Ok(seconds), Some(label)) = (&seconds, label) {
                self.timings.push((label, *seconds));
            }
            total = total.and_then(|total| Ok(total + seconds?));
        }
        total
    }

    /// Return the timings since the last call.
    pub fn take_timings(&mut self) -> Vec<(u32, f64)> {
        std::mem::take(&mut self.timings)
    }
}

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
