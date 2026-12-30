//! Methods of [`OpEncoder`] for operations which use the positions of elements.

use rten_gpu::{GpuError, Grid, Tensor};
use rten_gpu_kernel::NoInputs;

use crate::elementwise::UnaryOp;
use crate::kernels::{
    DiagonalParams, DiagonalPart, FillDiagonal, GatherElements, GatherElementsParams, GatherInputs,
    OneHot, OneHotInputs, OneHotParams, Range, RangeParams, ReverseSequence, ReverseSequenceInputs,
    ReverseSequenceParams, RotaryEmbedding, RotaryEmbeddingInputs, RotaryEmbeddingParams,
    ScatterNd, ScatterNdInputs, ScatterNdParams, Triangle, UnaryInputs, WindowSum, WindowSumParams,
};
use crate::op_encoder::OpEncoder;
use crate::ops::{MAX_DIMS, elementwise_grid, merge_dims, split_last_dims, to_u32};

impl DiagonalParams {
    /// Return parameters for the diagonal which starts at column `k` of the first row, or at row
    /// `-k` of the first column.
    fn new([rows, cols]: [usize; 2], k: i32, value: f32) -> Result<DiagonalParams, GpuError> {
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
            value,
        })
    }
}

/// Convert the sizes or strides of `N` dimensions to kernel parameters.
///
/// Panics if `sizes` has fewer than `N` elements.
fn innermost_first<const N: usize>(sizes: &[usize]) -> Result<[u32; N], GpuError> {
    let mut result = [0; N];
    for (i, value) in result.iter_mut().enumerate() {
        *value = to_u32(sizes[N - 1 - i])?;
    }
    Ok(result)
}

impl OpEncoder<'_> {
    /// Copy the elements of matrices in the last two dimensions that are on or below a diagonal,
    /// or on or above it if `upper` is true. Other elements are set to `fill`.
    ///
    /// `k` is the offset of the diagonal from the main one. Positive offsets are above it.
    pub fn triangle(
        &mut self,
        a: &Tensor,
        k: i32,
        upper: bool,
        fill: f32,
    ) -> Result<Tensor, GpuError> {
        let (outer_shape, matrix_shape) = split_last_dims(a.shape(), 2)?;
        let [rows, cols] = [matrix_shape[0], matrix_shape[1]];
        let params = DiagonalParams::new([rows, cols], k, fill)?;
        let grid = Grid::Elements([cols, rows, outer_shape.iter().product()]);
        let a = self.contiguous(a)?;
        let out = self.alloc(a.shape())?;
        self.dispatch(
            &Triangle { upper },
            UnaryInputs { a: &a },
            &out,
            &params,
            grid,
        )?;
        Ok(out)
    }

    /// Create a matrix which is one on a diagonal and zero elsewhere.
    ///
    /// `k` is described by [`triangle`](Self::triangle).
    pub fn eye(&mut self, shape: [usize; 2], k: i32) -> Result<Tensor, GpuError> {
        self.fill_diagonal(DiagonalPart::On, shape, k, 1.)
    }

    /// Create a matrix which is `value` on or below a diagonal, or on or above it if `upper` is
    /// true, and zero elsewhere.
    ///
    /// `k` is described by [`triangle`](Self::triangle).
    pub fn fill_triangle(
        &mut self,
        shape: [usize; 2],
        k: i32,
        upper: bool,
        value: f32,
    ) -> Result<Tensor, GpuError> {
        let part = if upper {
            DiagonalPart::Above
        } else {
            DiagonalPart::Below
        };
        self.fill_diagonal(part, shape, k, value)
    }

    fn fill_diagonal(
        &mut self,
        part: DiagonalPart,
        shape: [usize; 2],
        k: i32,
        value: f32,
    ) -> Result<Tensor, GpuError> {
        let params = DiagonalParams::new(shape, k, value)?;
        let out = self.alloc(&shape)?;
        let [rows, cols] = shape;
        let grid = Grid::Elements([cols, rows, 1]);
        self.dispatch(&FillDiagonal { part }, NoInputs, &out, &params, grid)?;
        Ok(out)
    }

    /// Create a vector whose elements are `start + i * step`.
    pub fn range(&mut self, start: f32, step: f32, len: usize) -> Result<Tensor, GpuError> {
        let out = self.alloc(&[len])?;
        let params = RangeParams { start, step };
        self.dispatch(&Range, NoInputs, &out, &params, Grid::Elements([len, 1, 1]))?;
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
        self.dispatch(
            &GatherElements,
            GatherInputs { a: &a, indices },
            &out,
            &params,
            grid,
        )?;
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
        self.dispatch(
            &OneHot,
            OneHotInputs { indices: &indices },
            &out,
            &params,
            grid,
        )?;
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
        self.dispatch(
            &ReverseSequence,
            ReverseSequenceInputs {
                a: &a,
                lengths: &lengths,
            },
            &out,
            &params,
            grid,
        )?;
        Ok(out)
    }

    /// Copy a tensor, and replace slices of it.
    ///
    /// The last dimension of `indices` contains positions in the first dimensions of `a`. The
    /// shape of `updates` is the other dimensions of `indices`, followed by the dimensions of `a`
    /// which are not indexed.
    ///
    /// Negative indices are relative to the end of the dimension. Slices whose index is out of
    /// range are ignored. If several slices have the same index, each element of the result is
    /// from an unspecified one of them.
    pub fn scatter_nd(
        &mut self,
        a: &Tensor,
        indices: &Tensor,
        updates: &Tensor,
    ) -> Result<Tensor, GpuError> {
        const INVALID: GpuError = GpuError::InvalidArgument("invalid scatter_nd inputs");

        let (&index_len, outer_shape) = indices.shape().split_last().ok_or(INVALID)?;
        if index_len == 0 || index_len > a.ndim() {
            return Err(INVALID);
        }
        let (indexed_shape, slice_shape) = a.shape().split_at(index_len);
        if updates.shape() != [outer_shape, slice_shape].concat() {
            return Err(INVALID);
        }
        if index_len > MAX_DIMS {
            return Err(GpuError::Unsupported("too many dimensions"));
        }

        let out = self.unary(UnaryOp::Identity, a)?;
        if out.is_empty() || updates.is_empty() {
            return Ok(out);
        }
        let slice_len = slice_shape.iter().product();
        let mut params = ScatterNdParams {
            slice_len: to_u32(slice_len)?,
            sizes: [0; MAX_DIMS],
            strides: [0; MAX_DIMS],
        };
        for dim in 0..index_len {
            params.sizes[dim] = to_u32(indexed_shape[dim])?;
            params.strides[dim] = to_u32(out.strides()[dim])?;
        }
        let indices = self.contiguous(indices)?;
        let updates = self.contiguous(updates)?;
        let grid = Grid::Elements([slice_len, outer_shape.iter().product(), 1]);
        self.dispatch(
            &ScatterNd { index_len },
            ScatterNdInputs {
                indices: &indices,
                updates: &updates,
            },
            &out,
            &params,
            grid,
        )?;
        Ok(out)
    }

    /// Add each element to those before it in a dimension, or to those after it if `reverse` is
    /// true.
    ///
    /// If `exclusive` is true, the element itself is not included in the sum.
    pub fn cum_sum(
        &mut self,
        a: &Tensor,
        dim: usize,
        exclusive: bool,
        reverse: bool,
    ) -> Result<Tensor, GpuError> {
        /// Maximum number of elements to add in each step.
        const MAX_COUNT: usize = 16;

        let Some((&len, item_shape)) = a.shape().get(dim..).and_then(|dims| dims.split_first())
        else {
            return Err(GpuError::InvalidArgument("dimension is out of range"));
        };
        // The kernel uses 32-bit positions, which can be up to `len` outside of the input.
        if i32::try_from(len).is_err() {
            return Err(GpuError::Unsupported("tensor is too large"));
        }
        let mut result = self.contiguous(a)?;
        if a.is_empty() {
            return Ok(result);
        }
        let item_len: usize = item_shape.iter().product();
        let grid = Grid::Elements([item_len, len, a.shape()[..dim].iter().product()]);

        // Each step adds sums of `step` elements from the previous one, until they cover the whole
        // dimension.
        let mut step = 1;
        loop {
            let count = len.div_ceil(step).min(MAX_COUNT);
            let params = WindowSumParams {
                item_len: to_u32(item_len)?,
                len: to_u32(len)?,
                count: to_u32(count)?,
                step: to_u32(step)?,
                offset: (exclusive && step == 1).into(),
            };
            let out = self.alloc(a.shape())?;
            self.dispatch(
                &WindowSum { reverse },
                UnaryInputs { a: &result },
                &out,
                &params,
                grid,
            )?;
            result = out;
            step *= count;
            if step >= len {
                return Ok(result);
            }
        }
    }

    /// Apply rotary position embeddings to a `[batch, seq, heads, size]` tensor.
    ///
    /// `cos` and `sin` have shape `[batch, seq, pairs]`, and are broadcast to the first two
    /// dimensions of `a`. The first `pairs * 2` elements of each vector are rotated. If
    /// `interleaved` is true, pairs are adjacent elements. Otherwise, element `i` is paired with
    /// element `i + pairs`.
    pub fn rotary_embedding(
        &mut self,
        a: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        interleaved: bool,
    ) -> Result<Tensor, GpuError> {
        let &[batch, seq_len, heads, size] = a.shape() else {
            return Err(GpuError::InvalidArgument("input is not 4D"));
        };
        let pairs = cos.shape().last().copied().unwrap_or(0);
        if pairs == 0 || pairs > size / 2 {
            return Err(GpuError::InvalidArgument("invalid number of rotated pairs"));
        }
        let angle_shape = [batch, seq_len, pairs];
        let params = RotaryEmbeddingParams {
            shape: innermost_first(a.shape())?,
            a_strides: innermost_first(a.strides())?,
            pairs: to_u32(pairs)?,
            cos_strides: innermost_first(&cos.broadcast_strides(&angle_shape)?)?,
            sin_strides: innermost_first(&sin.broadcast_strides(&angle_shape)?)?,
        };
        let out = self.alloc(a.shape())?;
        let grid = Grid::Elements([size, heads, seq_len * batch]);
        let op = RotaryEmbedding { interleaved };
        self.dispatch(
            &op,
            RotaryEmbeddingInputs { a, cos, sin },
            &out,
            &params,
            grid,
        )?;
        Ok(out)
    }
}
