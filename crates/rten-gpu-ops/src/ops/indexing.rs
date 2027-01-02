//! Operations which use a tensor of indices or lengths to load or store elements.

use rten_gpu::{GpuError, Grid, KernelCall, Tensor};

use crate::kernels::gather::{Gather, GatherInputs, GatherParams};
use crate::kernels::positions::{
    GatherElements, GatherElementsInputs, GatherElementsParams, ReverseSequence,
    ReverseSequenceInputs, ReverseSequenceParams, ScatterElements, ScatterElementsParams,
    ScatterInputs, ScatterNd, ScatterNdParams,
};
use crate::op_encoder::OpEncoder;
use crate::options::UnaryOp;
use crate::shape::{MAX_DIMS, elementwise_grid, merge_dims, to_u32};

impl OpEncoder<'_> {
    /// Select entries from a dimension of a tensor.
    ///
    /// The dimension is replaced by the dimensions in `index_shape`. This
    /// fails if an index is negative or not less than the dimension's size.
    ///
    /// Panics if the length of `indices` does not match `index_shape`.
    pub fn gather(
        &mut self,
        a: &Tensor,
        dim: usize,
        indices: &[i32],
        index_shape: &[usize],
    ) -> Result<Tensor, GpuError> {
        let Some(&size) = a.shape().get(dim) else {
            return Err(GpuError::InvalidArgument("gather dimension is invalid"));
        };
        // The kernel would use the last entry for indices which are out of range.
        let is_valid = |index: i32| usize::try_from(index).is_ok_and(|index| index < size);
        if !indices.iter().all(|index| is_valid(*index)) {
            return Err(GpuError::InvalidArgument("gather index is out of range"));
        }
        let indices = self.tensor(indices, index_shape)?;
        let a = self.contiguous(a)?;
        let (outer_shape, entry_shape) = (&a.shape()[..dim], &a.shape()[dim + 1..]);
        let entry_len: usize = entry_shape.iter().product();
        let out = self.alloc(&[outer_shape, index_shape, entry_shape].concat())?;
        let params = GatherParams {
            entry_len: to_u32(entry_len)?,
            n_indices: to_u32(indices.len())?,
            axis_size: to_u32(size)?,
        };
        let grid = Grid::Elements([entry_len, indices.len(), outer_shape.iter().product()]);
        let inputs = GatherInputs {
            a: &a,
            indices: &indices,
        };
        self.dispatch_call(&KernelCall::from_ng(&Gather, inputs, &params), &out, grid)?;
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
            GatherElementsInputs { a: &a, indices },
            &out,
            &params,
            grid,
        )?;
        Ok(out)
    }

    /// Copy a tensor, and replace an element for each index. This is at the same position as the
    /// index in all dimensions except `dim`.
    ///
    /// `updates` contains the new elements, and has the same shape as `indices`. This can be smaller
    /// than the shape of `a`.
    ///
    /// Negative indices are relative to the end of the dimension. Updates whose index is out of
    /// range are ignored. If several updates are for the same element, the result is an unspecified
    /// one of them.
    pub fn scatter_elements(
        &mut self,
        a: &Tensor,
        indices: &Tensor,
        updates: &Tensor,
        dim: usize,
    ) -> Result<Tensor, GpuError> {
        let shape = indices.shape();
        let is_valid = dim < a.ndim()
            && shape.len() == a.ndim()
            && updates.shape() == shape
            && (0..a.ndim()).all(|i| i == dim || shape[i] <= a.shape()[i]);
        if !is_valid {
            return Err(GpuError::InvalidArgument("invalid scatter_elements inputs"));
        }

        let out = self.unary(UnaryOp::Identity, a)?;
        if out.is_empty() || updates.is_empty() {
            return Ok(out);
        }
        let mut outer_strides = out.strides().to_vec();
        outer_strides[dim] = 0;
        let (shape, [indices_strides, updates_strides, out_strides]) = merge_dims(
            shape,
            [indices.strides(), updates.strides(), &outer_strides],
        )?;
        let params = ScatterElementsParams {
            shape,
            indices_strides,
            updates_strides,
            out_strides,
            axis_size: to_u32(a.shape()[dim])?,
            axis_stride: to_u32(out.strides()[dim])?,
        };
        let grid = elementwise_grid(&shape);
        self.dispatch(
            &ScatterElements,
            ScatterInputs { indices, updates },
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
            ScatterInputs {
                indices: &indices,
                updates: &updates,
            },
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
}
