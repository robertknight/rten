//! Methods of [`OpEncoder`] for sorting.

use rten_gpu::{DataType, GpuError, Grid, Tensor};

use crate::kernels::{split_last_dims, to_u32};
use crate::op_encoder::OpEncoder;
use crate::tiles::{Sort, SortParams, SortStep};

impl OpEncoder<'_> {
    /// Return the first `k` elements of each vector in the last dimension after sorting it, and
    /// their indices.
    ///
    /// If `largest` is true, vectors are sorted from the largest to the smallest value, otherwise
    /// from the smallest to the largest. Elements which are equal are sorted by their index. The
    /// order is unspecified if there are NaNs. Fails if `k` exceeds the size of the dimension.
    pub fn top_k(&mut self, a: &Tensor, k: usize, largest: bool) -> Result<[Tensor; 2], GpuError> {
        let (outer_shape, last_dim) = split_last_dims(a.shape(), 1)?;
        let row_len = last_dim[0];
        if k > row_len {
            return Err(GpuError::InvalidArgument(
                "`k` is larger than the dimension",
            ));
        }
        if i32::try_from(row_len).is_err() {
            return Err(GpuError::Unsupported("tensor is too large"));
        }
        let dim = outer_shape.len();
        let grid = Grid::Elements([row_len, outer_shape.iter().product(), 1]);
        let a = self.contiguous(a)?;

        // Sort pairs of elements, then merge sorted blocks until there is one for each row. Each
        // step reads the indices from the previous one.
        let mut indices = self.alloc_with_type(DataType::Int32, a.shape())?;
        let mut next_indices = self.alloc_with_type(DataType::Int32, a.shape())?;
        let mut run_step = |step: SortStep, size: usize| -> Result<(), GpuError> {
            let op = Sort {
                descending: largest,
                step,
            };
            let params = SortParams {
                row_len: to_u32(row_len)?,
                size: to_u32(size)?,
            };
            let inputs = match step {
                SortStep::First => &[&a][..],
                SortStep::Merge | SortStep::Compare => &[&a, &indices],
            };
            self.dispatch(&op, inputs, &next_indices, &params, grid)?;
            std::mem::swap(&mut indices, &mut next_indices);
            Ok(())
        };
        run_step(SortStep::First, 1)?;
        let mut block = 2;
        while block < row_len {
            block *= 2;
            run_step(SortStep::Merge, block)?;
            let mut distance = block / 4;
            while distance > 0 {
                run_step(SortStep::Compare, distance)?;
                distance /= 2;
            }
        }

        let indices = self.contiguous(&indices.slice(dim, 0, k)?)?;
        let values = self.gather_elements(&a, &indices, dim)?;
        Ok([values, indices])
    }
}
