//! Utilities for implementing [`Commands`].

use crate::GpuError;
use crate::device::{BufferSlice, Commands, Conv, Device, Grid, MatMul, MatMulBias};
use crate::elementwise::UnaryOp;
use crate::encoder::BufferPool;
use crate::interface::{
    IM2COL, MATMUL_OUTPUT, MATMUL_TILES, MatMulOutputParams, MatMulParams, TileMatMulParams,
};
use crate::kernels::to_u32;
use crate::tiles::{BiasType, MatMulOp, TileMatMul};

/// Flag for the `matmul_output` kernel, indicating that there is a bias for each row.
pub(crate) const MATMUL_HAS_ROW_BIAS: i32 = 1;

/// Flag for the `matmul_output` kernel, indicating that there is a bias for each column.
pub(crate) const MATMUL_HAS_COLUMN_BIAS: i32 = 2;

/// Flag for the `matmul_output` kernel, indicating that there is a tensor to add to the
/// output.
pub(crate) const MATMUL_HAS_ADDEND: i32 = 4;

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

    /// Return true if there are any commands in the current section.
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

/// Apply the bias, addend and activation of a matrix multiplication to its output, which
/// must contain `a @ b * alpha`.
///
/// This does nothing if there are none of these.
///
/// # Safety
///
/// See [`Commands::matmul`].
pub unsafe fn finish_matmul(commands: &mut dyn Commands, op: &MatMul) -> Result<(), GpuError> {
    if op.bias.is_none() && op.addend.is_none() && op.activation == UnaryOp::Identity {
        return Ok(());
    }
    // Pass any buffer in place of the bias and addend if they are not used.
    let (mut variant, bias) = match op.bias {
        Some(MatMulBias::Rows(bias)) => (MATMUL_HAS_ROW_BIAS, bias),
        Some(MatMulBias::Columns(bias)) => (MATMUL_HAS_COLUMN_BIAS, bias),
        None => (0, op.out),
    };
    if op.addend.is_some() {
        variant |= MATMUL_HAS_ADDEND;
    }
    variant |= op.activation.code() << 8;
    let MatMulParams { rows, cols, .. } = op.params;
    let params = MatMulOutputParams {
        rows,
        cols,
        args: op.activation.args(),
    };
    let grid = Grid::Elements([cols as usize, rows as usize, op.params.batch_size()]);
    let buffers = [op.out, bias, op.addend.unwrap_or(op.out), op.out];
    // Safety: The grid covers the elements of the output. Each thread reads and then writes
    // one of them. The caller ensures that the buffers are valid.
    unsafe { MATMUL_OUTPUT.dispatch(commands, variant, buffers, &params, grid) }
}

/// Compute a matrix multiplication using a kernel which is written using rten-tile.
///
/// This does nothing if the output is empty.
///
/// # Safety
///
/// See [`Commands::matmul`].
pub unsafe fn matmul_with_tiles(
    commands: &mut dyn Commands,
    op: &MatMul,
    implementation: TileMatMul,
) -> Result<(), GpuError> {
    // Pass any buffer in place of the bias and addend if they are not used.
    let (bias_type, bias) = match op.bias {
        Some(MatMulBias::Rows(bias)) => (BiasType::Rows, bias),
        Some(MatMulBias::Columns(bias)) => (BiasType::Columns, bias),
        None => (BiasType::None, op.a),
    };
    let [rows, cols] = [op.params.rows, op.params.cols].map(|size| size as usize);
    let tile = implementation.tile_size(rows, cols);
    let variant = MatMulOp {
        tile,
        a_contiguous: op.params.a_strides.map(|stride| stride == 1),
        b_contiguous: op.params.b_strides.map(|stride| stride == 1),
        bias: bias_type,
        has_addend: op.addend.is_some(),
        activation: op.activation,
    };
    let params = TileMatMulParams {
        matmul: op.params,
        args: op.activation.args(),
    };
    let layout = tile.layout();
    let [tile_rows, tile_cols] = layout.tile();
    let grid = Grid::Tiles {
        count: [
            cols.div_ceil(tile_cols),
            rows.div_ceil(tile_rows),
            op.params.batch_size(),
        ],
        threads: layout.threads(),
    };
    let buffers = [op.a, op.b, bias, op.addend.unwrap_or(op.a), op.out];
    // Safety: The caller ensures that the buffers are valid. Accesses are checked by `dispatch`.
    unsafe { MATMUL_TILES.dispatch(commands, variant.code(), buffers, &params, grid) }
}

/// Compute a convolution using a matrix multiplication.
///
/// This creates a matrix for each group, with a column for each output position that
/// contains the input elements for that position. It does nothing if the output is
/// empty.
///
/// # Safety
///
/// See [`Commands::conv`].
pub(crate) unsafe fn conv_with_im2col(
    commands: &mut dyn Commands,
    device: &dyn Device,
    op: &Conv,
    pool: &mut BufferPool,
) -> Result<(), GpuError> {
    let &Conv {
        batch,
        groups,
        params: window,
        ..
    } = op;
    let rows = window.out_channels / groups;
    let cols = window.out_h * window.out_w;
    if batch == 0 || rows == 0 || cols == 0 {
        return Ok(());
    }
    let kernel_len = window.kernel_h * window.kernel_w;
    let depth = window.in_channels / groups * kernel_len;

    let matrix_len = depth as usize * cols as usize;
    let image_len = matrix_len * groups as usize;

    // The kernel uses 32-bit integers for the indices of elements.
    to_u32(image_len * batch as usize)?;
    let input_shape = [batch, window.in_channels, window.in_h, window.in_w];
    to_u32(input_shape.map(|size| size as usize).iter().product())?;

    let byte_len = image_len * batch as usize * size_of::<f32>();
    let columns = pool.alloc(device, byte_len)?;
    let columns = BufferSlice {
        buffer: columns.as_ref(),
        byte_offset: 0,
    };
    let grid = Grid::Elements([
        cols as usize,
        kernel_len as usize,
        batch as usize * window.in_channels as usize,
    ]);
    // Safety: The grid covers the elements of `columns`, which is kept alive by `pool`.
    // The caller ensures that the input is valid.
    unsafe { IM2COL.dispatch(commands, 0, [op.input, columns], &window, grid) }?;

    let matmul = MatMul {
        a: op.weights,
        b: columns,
        out: op.out,
        bias: op.bias.map(MatMulBias::Rows),
        addend: op.addend,
        activation: op.activation,
        params: MatMulParams {
            alpha: 1.,
            rows,
            cols,
            depth,
            a_strides: [depth, 1],
            b_strides: [cols, 1],
            batch_shape: [groups, batch, 1],
            a_batch_strides: [rows * depth, 0, 0],
            b_batch_strides: [to_u32(matrix_len)?, to_u32(image_len)?, 0],
        },
    };
    // Safety: The parameters match the size of `columns`. The caller ensures that the
    // other buffers are valid.
    unsafe { commands.matmul(&matmul, pool) }
}
