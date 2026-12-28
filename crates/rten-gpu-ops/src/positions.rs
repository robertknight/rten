//! Methods of [`OpEncoder`] for operations which use the positions of elements.

use rten_gpu::{GpuError, Grid, Tensor};

use crate::kernels::{elementwise_grid, merge_dims, split_last_dims, to_u32};
use crate::op_encoder::OpEncoder;
use crate::tiles::{
    DiagonalParams, Eye, GatherElements, GatherElementsParams, OneHot, OneHotParams, Range,
    RangeParams, ReverseSequence, ReverseSequenceParams, Triangle,
};

impl DiagonalParams {
    /// Return parameters for the diagonal which starts at column `k` of the first row, or at row
    /// `-k` of the first column.
    fn new([rows, cols]: [usize; 2], k: i32) -> Result<DiagonalParams, GpuError> {
        let [rows, cols] = [to_u32(rows)?, to_u32(cols)?];
        let end = rows
            .checked_add(cols)
            .ok_or(GpuError::Unsupported("tensor is too large"))?;
        // All diagonals outside of the matrix are equivalent.
        let offset = (i64::from(rows) + i64::from(k)).clamp(0, i64::from(end));
        Ok(DiagonalParams {
            rows,
            cols,
            offset: offset as u32,
        })
    }
}

impl OpEncoder<'_> {
    /// Copy the elements of matrices in the last two dimensions that are on or below a diagonal,
    /// or on or above it if `upper` is true. Other elements are set to zero.
    ///
    /// `k` is the offset of the diagonal from the main one. Positive offsets are above it.
    pub fn triangle(&mut self, a: &Tensor, k: i32, upper: bool) -> Result<Tensor, GpuError> {
        let (outer_shape, matrix_shape) = split_last_dims(a.shape(), 2)?;
        let [rows, cols] = [matrix_shape[0], matrix_shape[1]];
        let params = DiagonalParams::new([rows, cols], k)?;
        let grid = Grid::Elements([cols, rows, outer_shape.iter().product()]);
        let a = self.contiguous(a)?;
        let out = self.alloc(a.shape())?;
        self.dispatch(&Triangle { upper }, &[&a], &out, &params, grid)?;
        Ok(out)
    }

    /// Create a matrix which is one on a diagonal and zero elsewhere.
    ///
    /// `k` is described by [`triangle`](Self::triangle).
    pub fn eye(&mut self, shape: [usize; 2], k: i32) -> Result<Tensor, GpuError> {
        let params = DiagonalParams::new(shape, k)?;
        let out = self.alloc(&shape)?;
        let [rows, cols] = shape;
        self.dispatch(&Eye, &[], &out, &params, Grid::Elements([cols, rows, 1]))?;
        Ok(out)
    }

    /// Create a vector whose elements are `start + i * step`.
    pub fn range(&mut self, start: f32, step: f32, len: usize) -> Result<Tensor, GpuError> {
        let out = self.alloc(&[len])?;
        let params = RangeParams { start, step };
        self.dispatch(&Range, &[], &out, &params, Grid::Elements([len, 1, 1]))?;
        Ok(out)
    }

    /// Select an element for each index, from the same position in all dimensions except `dim`.
    ///
    /// Negative indices are relative to the end of the dimension. The result for an index which
    /// is out of range is an unspecified element of the input.
    pub fn gather_elements(
        &mut self,
        a: &Tensor,
        indices: &Tensor,
        dim: usize,
    ) -> Result<Tensor, GpuError> {
        let shape = indices.shape();
        if a.ndim() != shape.len() || dim >= a.ndim() {
            return Err(GpuError::InvalidArgument("invalid gather_elements inputs"));
        }
        // Only use the part of the input that corresponds to the indices.
        let mut a = a.clone();
        for (i, size) in shape.iter().enumerate() {
            if i != dim {
                a = a.slice(i, 0, *size)?;
            }
        }
        let out = self.alloc(shape)?;
        if out.is_empty() {
            return Ok(out);
        }
        let axis_size = a.shape()[dim];
        if axis_size == 0 {
            return Err(GpuError::InvalidArgument("indexed dimension is empty"));
        }
        let mut outer_strides = a.strides().to_vec();
        outer_strides[dim] = 0;
        let (shape, [out_strides, indices_strides, a_strides]) =
            merge_dims(shape, [out.strides(), indices.strides(), &outer_strides])?;
        let params = GatherElementsParams {
            shape,
            out_strides,
            indices_strides,
            a_strides,
            axis_size: to_u32(axis_size)?,
            axis_stride: to_u32(a.strides()[dim])?,
        };
        let grid = elementwise_grid(&shape);
        self.dispatch(&GatherElements, &[&a, indices], &out, &params, grid)?;
        Ok(out)
    }

    /// Create a vector of length `depth` for each index, which contains `on_value` at that
    /// position and `off_value` elsewhere.
    ///
    /// The vectors are the last dimension of the output. Negative indices are relative to the end.
    /// Vectors for indices which are out of range only contain `off_value`.
    pub fn one_hot(
        &mut self,
        indices: &Tensor,
        depth: usize,
        on_value: f32,
        off_value: f32,
    ) -> Result<Tensor, GpuError> {
        let indices = self.contiguous(indices)?;
        let out = self.alloc(&[indices.shape(), &[depth]].concat())?;
        let params = OneHotParams {
            depth: to_u32(depth)?,
            on_value,
            off_value,
        };
        let grid = Grid::Elements([depth, indices.len(), 1]);
        self.dispatch(&OneHot, &[&indices], &out, &params, grid)?;
        Ok(out)
    }

    /// Reverse the first `lengths[i]` steps of each sequence in an `[N, T, ...]` tensor.
    pub fn reverse_sequence(&mut self, a: &Tensor, lengths: &[i32]) -> Result<Tensor, GpuError> {
        let &[batch, seq_len, ref item_shape @ ..] = a.shape() else {
            return Err(GpuError::InvalidArgument("input has too few dimensions"));
        };
        let is_valid = |len: i32| usize::try_from(len).is_ok_and(|len| len <= seq_len);
        if lengths.len() != batch || !lengths.iter().all(|len| is_valid(*len)) {
            return Err(GpuError::InvalidArgument("invalid sequence lengths"));
        }
        // Allow the first two dimensions to be transposed without copying the input.
        let item_len: usize = item_shape.iter().product();
        let is_contiguous = a
            .slice(0, 0, batch.min(1))?
            .slice(1, 0, seq_len.min(1))?
            .is_contiguous();
        let a = if is_contiguous {
            a.clone()
        } else {
            self.contiguous(a)?
        };
        let out = self.alloc(a.shape())?;
        if out.is_empty() {
            return Ok(out);
        }
        let lengths = self.tensor(lengths, &[batch])?;
        let params = ReverseSequenceParams {
            item_len: to_u32(item_len)?,
            seq_len: to_u32(seq_len)?,
            batch: to_u32(batch)?,
            time_stride: to_u32(a.strides()[1])?,
            batch_stride: to_u32(a.strides()[0])?,
        };
        let grid = Grid::Elements([item_len, seq_len, batch]);
        self.dispatch(&ReverseSequence, &[&a, &lengths], &out, &params, grid)?;
        Ok(out)
    }
}
