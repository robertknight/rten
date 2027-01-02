//! Reductions and cumulative sums.

use rten_gpu::{DataType, GpuError, Grid, KernelCall, Tensor};

use crate::kernels::elementwise::UnaryInputs;
use crate::kernels::positions::{WindowSum, WindowSumParams};
use crate::kernels::reduce::{Reduce, ReduceInputs, ReduceParams};
use crate::kernels::rows::{ArgMax, ArgMaxParams};
use crate::op_encoder::OpEncoder;
use crate::options::ReduceOp;
use crate::shape::{split_last_array, split_last_dims, to_u32};

/// Return the parameters and grid for an operation on rows of length `row_len`.
pub(super) fn reduce_params(
    outer_shape: &[usize],
    row_len: usize,
) -> Result<(ReduceParams, Grid), GpuError> {
    let params = ReduceParams {
        row_len: to_u32(row_len)?,
    };
    let grid = Grid::Rows {
        count: outer_shape.iter().product(),
        row_len,
    };
    Ok((params, grid))
}

impl OpEncoder<'_> {
    /// Reduce the last `n_dims` dimensions to one value, and remove them.
    ///
    /// If these dimensions are empty, the values are zero for [`ReduceOp::Sum`],
    /// [`ReduceOp::SumSquare`] and norms, one for [`ReduceOp::Product`], and unspecified for other
    /// operations.
    ///
    /// Fails if `n_dims` exceeds the number of dimensions.
    pub fn reduce(&mut self, op: ReduceOp, a: &Tensor, n_dims: usize) -> Result<Tensor, GpuError> {
        let a = self.contiguous(a)?;
        let (outer_shape, reduced_shape) = split_last_dims(a.shape(), n_dims)?;
        let out = self.alloc(outer_shape)?;
        let (params, grid) = reduce_params(outer_shape, reduced_shape.iter().product())?;
        let op = Reduce { op };
        let call = KernelCall::from_ng(&op, ReduceInputs { a: &a }, &params);
        self.dispatch_call(&call, &out, grid)?;
        Ok(out)
    }

    /// Return the position of the first maximum in the last dimension, and remove this dimension.
    ///
    /// If `min` is true, this returns the position of the first minimum instead.
    ///
    /// The result contains integers. It is unspecified where the input contains NaNs. Fails if the
    /// last dimension is empty.
    pub fn arg_max(&mut self, a: &Tensor, min: bool) -> Result<Tensor, GpuError> {
        let a = self.contiguous(a)?;
        let (outer_shape, [row_len]) = split_last_array(a.shape())?;
        if row_len == 0 {
            return Err(GpuError::InvalidArgument("arg_max dimension is empty"));
        }
        if i32::try_from(row_len).is_err() {
            return Err(GpuError::Unsupported("tensor is too large"));
        }
        let out = self.alloc_with_type(DataType::Int32, outer_shape)?;
        let params = ArgMaxParams {
            row_len: to_u32(row_len)?,
        };
        let grid = Grid::Rows {
            count: outer_shape.iter().product(),
            row_len,
        };
        self.dispatch(&ArgMax { min }, UnaryInputs { a: &a }, &out, &params, grid)?;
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
}
