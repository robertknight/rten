//! Methods of [`OpEncoder`] which record operations.

use rten_gpu::{DataType, DimVec, GpuError, Grid, Tensor, TileOp, checked_len};

use crate::elementwise::{BinaryOp, CompareOp, LogicalOp, N_ARGS, UnaryFn, UnaryOp};
use crate::matmul::Bias;
use crate::op_encoder::OpEncoder;
use crate::params::{AttentionParams, MatMulParams, WindowParams};
use crate::pending::{Computation, PendingOp, ScoreInputs};
use crate::tiles::{
    ArgMax, BatchNorm, BatchNormParams, Col2Im, Compare, Convert, ElementwiseParams, Fill,
    FillParams, Gather, GatherParams, GridSample, GridSampleParams, GruParams, GruStep, LayerNorm,
    LayerNormParams, Logical, LpNorm, Pool, Reduce, ReduceParams, ResizeLinear, ResizeParams,
    Select, SelectParams, Softmax, SoftmaxParams, Unary,
};

/// Maximum number of dimensions in elementwise operations.
pub const MAX_DIMS: usize = 5;

/// Operations applied to each position of a sliding window.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PoolOp {
    Max,
    /// Mean of the elements in the window that are inside the input.
    Average,
    /// Mean of all the elements in the window, including padding.
    AverageWithPadding,
}

impl PoolOp {
    #[cfg(test)]
    pub(crate) const ALL: [PoolOp; 3] = [Self::Max, Self::Average, Self::AverageWithPadding];
}

/// Operations which reduce a sequence of elements to one.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Mean,
    Sum,
    /// Square root of the sum of squares.
    L2,
    Max,
    Min,
    Product,
    /// Sum of absolute values.
    L1,
    SumSquare,
    /// Logarithm of the sum.
    LogSum,
    /// Logarithm of the sum of exponentials.
    LogSumExp,
}

impl ReduceOp {
    #[cfg(test)]
    pub(crate) const ALL: [ReduceOp; 10] = [
        Self::Mean,
        Self::Sum,
        Self::L2,
        Self::Max,
        Self::Min,
        Self::Product,
        Self::L1,
        Self::SumSquare,
        Self::LogSum,
        Self::LogSumExp,
    ];
}

/// How a sliding window is moved over the last two dimensions of an input.
///
/// Values for each dimension are in the order `[y, x]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Window {
    /// Distance between positions of the window. Operations fail if this is zero.
    pub strides: [usize; 2],
    pub dilations: [usize; 2],

    /// Padding before the start of each dimension.
    pub pad_start: [usize; 2],

    /// Size of the output.
    pub out_size: [usize; 2],
}

/// Order in which a recurrent operation processes a sequence.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Direction {
    Forward,
    Reverse,
    Bidirectional,
}

/// Height and width of the tiles that each thread computes in depthwise convolutions.
pub(crate) const DEPTHWISE_TILE: [usize; 2] = [2, 4];

/// Size of the largest kernel for which depthwise convolutions use tiles.
pub(crate) const DEPTHWISE_MAX_TILED_KERNEL: usize = 7;

/// How one dimension of an input is resized.
///
/// Element `i` of the output is sampled from coordinate `i * scale + offset` of the
/// input, after clamping it to the range of valid coordinates.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResizeAxis {
    pub out_size: usize,
    pub scale: f32,
    pub offset: f32,
}

impl WindowParams {
    fn new(
        [in_channels, in_h, in_w]: [usize; 3],
        out_channels: usize,
        kernel_size: [usize; 2],
        window: &Window,
    ) -> Result<WindowParams, GpuError> {
        // Kernels can divide by the strides.
        if window.strides.contains(&0) {
            return Err(GpuError::InvalidArgument("stride is zero"));
        }
        // Kernels calculate offsets within each image as 32-bit integers.
        to_u32(in_channels * in_h * in_w)?;
        to_u32(window.out_size.iter().product())?;
        Ok(WindowParams {
            in_channels: to_u32(in_channels)?,
            out_channels: to_u32(out_channels)?,
            in_h: to_u32(in_h)?,
            in_w: to_u32(in_w)?,
            out_h: to_u32(window.out_size[0])?,
            out_w: to_u32(window.out_size[1])?,
            kernel_h: to_u32(kernel_size[0])?,
            kernel_w: to_u32(kernel_size[1])?,
            stride_y: to_u32(window.strides[0])?,
            stride_x: to_u32(window.strides[1])?,
            dilation_y: to_u32(window.dilations[0])?,
            dilation_x: to_u32(window.dilations[1])?,
            pad_top: to_u32(window.pad_start[0])?,
            pad_left: to_u32(window.pad_start[1])?,
        })
    }
}

/// Convert a size or offset for use by kernels, which use 32-bit integers.
pub(crate) fn to_u32(value: usize) -> Result<u32, GpuError> {
    u32::try_from(value).map_err(|_| GpuError::Unsupported("tensor is too large"))
}

/// Split a shape into the last `n_dims` dimensions and the ones before them.
pub(crate) fn split_last_dims(
    shape: &[usize],
    n_dims: usize,
) -> Result<(&[usize], &[usize]), GpuError> {
    let n_outer = shape
        .len()
        .checked_sub(n_dims)
        .ok_or(GpuError::InvalidArgument("input has too few dimensions"))?;
    Ok(shape.split_at(n_outer))
}

/// Merge adjacent dimensions which can be iterated over as if they were one, and
/// convert the result to kernel parameters.
///
/// `strides` contains the strides of each tensor that is accessed. The returned
/// shape and strides have the innermost dimension first, and are padded to `N`
/// dimensions.
pub(crate) fn merge_dims<const N: usize, const T: usize>(
    shape: &[usize],
    strides: [&[usize]; T],
) -> Result<([u32; N], [[u32; N]; T]), GpuError> {
    let mut merged_shape: Vec<usize> = Vec::new();
    let mut merged_strides: Vec<[usize; T]> = Vec::new();
    for dim in (0..shape.len()).rev() {
        let size = shape[dim];
        if size == 1 {
            continue;
        }
        let dim_strides = strides.map(|strides| strides[dim]);
        if let (Some(inner_size), Some(inner_strides)) =
            (merged_shape.last_mut(), merged_strides.last())
            && (0..T).all(|i| dim_strides[i] == inner_strides[i] * *inner_size)
        {
            *inner_size *= size;
            continue;
        }
        merged_shape.push(size);
        merged_strides.push(dim_strides);
    }
    if merged_shape.len() > N {
        return Err(GpuError::Unsupported("too many dimensions"));
    }

    let mut out_shape = [1; N];
    let mut out_strides = [[0; N]; T];
    for (dim, (size, strides)) in merged_shape.into_iter().zip(merged_strides).enumerate() {
        out_shape[dim] = to_u32(size)?;
        for (out, stride) in out_strides.iter_mut().zip(strides) {
            out[dim] = to_u32(stride)?;
        }
    }
    Ok((out_shape, out_strides))
}

/// Return the size of the grid for an elementwise operation.
pub(crate) fn elementwise_grid(shape: &[u32; MAX_DIMS]) -> Grid {
    let [x, y, rest @ ..] = shape.map(|size| size as usize);
    Grid::Elements([x, y, rest.iter().product()])
}

/// Return the parameters and grid for an operation on pairs of elements from `a` and `b`,
/// which are broadcast to the shape of `out`.
pub(crate) fn binary_params(
    out: &Tensor,
    a: &Tensor,
    b: &Tensor,
) -> Result<(ElementwiseParams, Grid), GpuError> {
    let (shape, [out_strides, a_strides, b_strides]) = merge_dims(
        out.shape(),
        [
            out.strides(),
            &a.broadcast_strides(out.shape())?,
            &b.broadcast_strides(out.shape())?,
        ],
    )?;
    let params = ElementwiseParams {
        shape,
        out_strides,
        a_strides,
        b_strides,
        args: [0.; N_ARGS],
    };
    Ok((params, elementwise_grid(&shape)))
}

/// Return the parameters and grid for an operation on rows of length `row_len`.
fn reduce_params(outer_shape: &[usize], row_len: usize) -> Result<(ReduceParams, Grid), GpuError> {
    let params = ReduceParams {
        row_len: to_u32(row_len)?,
    };
    let grid = Grid::Rows {
        count: outer_shape.iter().product(),
        row_len,
    };
    Ok((params, grid))
}

/// Return the parameters and grid for computing `softmax(a + bias)`.
fn softmax_params(a: &Tensor, bias: Option<&Tensor>) -> Result<(SoftmaxParams, Grid), GpuError> {
    let (row_len, outer_shape) = a
        .shape()
        .split_last()
        .ok_or(GpuError::InvalidArgument("softmax input is a scalar"))?;
    let bias_strides = match bias {
        Some(bias) => bias.broadcast_strides(a.shape())?,
        None => DimVec::from_iter(std::iter::repeat_n(0, a.ndim())),
    };
    let (bias_stride, bias_outer_strides) = bias_strides.split_last().unwrap();
    let (merged_shape, [bias_outer_strides]) = merge_dims(outer_shape, [bias_outer_strides])?;
    let params = SoftmaxParams {
        row_len: to_u32(*row_len)?,
        bias_stride: to_u32(*bias_stride)?,
        outer_shape: merged_shape,
        bias_outer_strides,
    };
    let grid = Grid::Rows {
        count: outer_shape.iter().product(),
        row_len: *row_len,
    };
    Ok((params, grid))
}

/// Return the shape that results from broadcasting two shapes together.
fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>, GpuError> {
    let ndim = a.len().max(b.len());
    let size = |shape: &[usize], dim: usize| {
        let n_pad = ndim - shape.len();
        if dim < n_pad { 1 } else { shape[dim - n_pad] }
    };
    (0..ndim)
        .map(|dim| match (size(a, dim), size(b, dim)) {
            (a, b) if a == b => Ok(a),
            (1, b) => Ok(b),
            (a, 1) => Ok(a),
            _ => Err(GpuError::InvalidArgument("shapes can't be broadcast")),
        })
        .collect()
}

/// Return the strides of the last two dimensions of a tensor and the ones before them, after
/// broadcasting it to have the given batch dimensions.
fn matrix_strides(x: &Tensor, batch_shape: &[usize]) -> Result<([u32; 2], DimVec), GpuError> {
    let (_, matrix_shape) = split_last_dims(x.shape(), 2)?;
    let mut strides = x.broadcast_strides(&[batch_shape, matrix_shape].concat())?;
    let [row_stride, col_stride] = [0, 1].map(|dim| strides[batch_shape.len() + dim]);
    strides.truncate(batch_shape.len());
    Ok(([to_u32(row_stride)?, to_u32(col_stride)?], strides))
}

/// Return parameters for computing `softmax(q @ k * alpha + bias) @ v`.
///
/// `matmul` contains the parameters for computing the scores, and `scores_shape` is their
/// shape.
fn attention_params(
    q: &Tensor,
    k: &Tensor,
    matmul: &MatMulParams,
    scores_shape: &[usize],
    bias: Option<&Tensor>,
    v: &Tensor,
) -> Result<AttentionParams, GpuError> {
    let (batch_shape, _) = split_last_dims(scores_shape, 2)?;
    let (q_strides, q_batch_strides) = matrix_strides(q, batch_shape)?;
    let (k_strides, k_batch_strides) = matrix_strides(k, batch_shape)?;
    let (v_strides, v_batch_strides) = matrix_strides(v, batch_shape)?;
    let (bias_strides, bias_batch_strides) = match bias {
        Some(bias) => matrix_strides(&bias.broadcast(scores_shape)?, batch_shape)?,
        None => (
            [0, 0],
            DimVec::from_iter(std::iter::repeat_n(0, batch_shape.len())),
        ),
    };
    let (batch_shape, batch_strides) = merge_dims(
        batch_shape,
        [
            &q_batch_strides,
            &k_batch_strides,
            &v_batch_strides,
            &bias_batch_strides,
        ],
    )?;
    let [
        q_batch_strides,
        k_batch_strides,
        v_batch_strides,
        bias_batch_strides,
    ] = batch_strides;
    Ok(AttentionParams {
        scale: matmul.alpha,
        out_scale: 1.,
        rows: matmul.rows,
        keys: matmul.cols,
        depth: matmul.depth,
        q_strides,
        k_strides,
        v_strides,
        bias_strides,
        batch_shape,
        q_batch_strides,
        k_batch_strides,
        v_batch_strides,
        bias_batch_strides,
    })
}

impl OpEncoder<'_> {
    /// Apply an operation to each element of a tensor.
    pub fn unary(&mut self, op: UnaryOp, a: &Tensor) -> Result<Tensor, GpuError> {
        let out = self.alloc(a.shape())?;
        self.unary_into(op, a, &out)?;
        Ok(out)
    }

    fn unary_into(&mut self, op: UnaryOp, a: &Tensor, out: &Tensor) -> Result<(), GpuError> {
        let (shape, [out_strides, a_strides]) =
            merge_dims(out.shape(), [out.strides(), a.strides()])?;
        let params = ElementwiseParams {
            shape,
            out_strides,
            a_strides,
            b_strides: [0; MAX_DIMS],
            args: op.args(),
        };
        self.dispatch(
            &Unary { op: UnaryFn(op) },
            &[a],
            out,
            &params,
            elementwise_grid(&shape),
        )
    }

    /// Compute [`binary`](Self::binary) where the content of inputs may not be needed
    /// afterwards.
    ///
    /// This can overwrite an input if its entry in `can_overwrite` is true, and any tensors
    /// which share its buffer. An addition can be combined with the operation that computes
    /// this input.
    pub fn binary_overwrite(
        &mut self,
        op: BinaryOp,
        a: &Tensor,
        b: &Tensor,
        can_overwrite: [bool; 2],
    ) -> Result<Tensor, GpuError> {
        if op == BinaryOp::Add {
            // If both inputs have been deferred, combine this with the later one.
            let combined = self
                .pending
                .iter_mut()
                .enumerate()
                .rev()
                .find_map(|(index, op)| {
                    [(a, b), (b, a)]
                        .into_iter()
                        .zip(can_overwrite)
                        .find(|((out, other), can_overwrite)| {
                            *can_overwrite && (op.set_addend(other, out) || op.set_mask(other, out))
                        })
                        .map(|((out, _), _)| (index, out))
                });
            if let Some((index, out)) = combined {
                // The other input can be computed by an operation which was deferred after
                // this one, so record that first.
                let pending = self.pending.remove(index);
                self.defer_op(pending)?;
                return Ok(out.clone());
            }
        }
        self.binary(op, a, b)
    }

    /// Apply an operation to pairs of elements from two tensors, which are
    /// broadcast together.
    pub fn binary(&mut self, op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor, GpuError> {
        let out_shape = broadcast_shapes(a.shape(), b.shape())?;
        let out = self.alloc(&out_shape)?;
        let (params, grid) = binary_params(&out, a, b)?;
        let computation = Computation::Binary {
            op,
            a: a.clone(),
            b: b.clone(),
            params,
            grid,
        };
        self.defer(computation, &out)?;
        Ok(out)
    }

    /// Convert each element of a tensor.
    fn convert(&mut self, op: Convert, a: &Tensor) -> Result<Tensor, GpuError> {
        let out = self.alloc_with_type(op.output_type(), a.shape())?;
        let (params, grid) = binary_params(&out, a, a)?;
        self.dispatch(&op, &[a], &out, &params, grid)?;
        Ok(out)
    }

    /// Convert the elements of a tensor to a different type.
    ///
    /// Floats are rounded towards zero. The result is unspecified for floats which don't fit in an
    /// integer.
    pub fn cast(&mut self, a: &Tensor, dtype: DataType) -> Result<Tensor, GpuError> {
        match (a.dtype(), dtype) {
            (DataType::Float32, DataType::Int32) => self.convert(Convert::FloatToInt, a),
            (DataType::Int32, DataType::Float32) => self.convert(Convert::IntToFloat, a),
            (DataType::Float32, DataType::Float32) | (DataType::Int32, DataType::Int32) => {
                Ok(a.clone())
            }
        }
    }

    /// Return integers which are one where an element is NaN, and zero elsewhere.
    pub fn is_nan(&mut self, a: &Tensor) -> Result<Tensor, GpuError> {
        self.convert(Convert::IsNan, a)
    }

    /// Return integers which are one where an element is infinite, and zero elsewhere.
    pub fn is_inf(&mut self, a: &Tensor) -> Result<Tensor, GpuError> {
        self.convert(Convert::IsInf, a)
    }

    /// Return integers which are one where an element of a tensor of integers is zero, and zero
    /// elsewhere.
    pub fn is_zero(&mut self, a: &Tensor) -> Result<Tensor, GpuError> {
        self.convert(Convert::IsZero, a)
    }

    /// Compare pairs of elements from two tensors, which are broadcast together.
    ///
    /// These must have the same type. The result contains integers, which are one where the
    /// comparison is true and zero elsewhere.
    pub fn compare(&mut self, op: CompareOp, a: &Tensor, b: &Tensor) -> Result<Tensor, GpuError> {
        let ints = a.dtype() == DataType::Int32;
        self.binary_int(&Compare { op, ints }, a, b)
    }

    /// Combine pairs of integers from two tensors, which are broadcast together.
    ///
    /// Integers are true if they are not zero. The result contains zeros and ones.
    pub fn logical(&mut self, op: LogicalOp, a: &Tensor, b: &Tensor) -> Result<Tensor, GpuError> {
        self.binary_int(&Logical { op }, a, b)
    }

    /// Apply an operation which returns integers to pairs of elements.
    fn binary_int<K: TileOp<Params = ElementwiseParams>>(
        &mut self,
        op: &K,
        a: &Tensor,
        b: &Tensor,
    ) -> Result<Tensor, GpuError> {
        let out_shape = broadcast_shapes(a.shape(), b.shape())?;
        let out = self.alloc_with_type(DataType::Int32, &out_shape)?;
        let (params, grid) = binary_params(&out, a, b)?;
        self.dispatch(op, &[a, b], &out, &params, grid)?;
        Ok(out)
    }

    /// Select elements from `a` where `cond` is non-zero, or `b` otherwise.
    ///
    /// `cond` must contain integers. The inputs are broadcast together.
    pub fn select(&mut self, cond: &Tensor, a: &Tensor, b: &Tensor) -> Result<Tensor, GpuError> {
        let out_shape = broadcast_shapes(cond.shape(), &broadcast_shapes(a.shape(), b.shape())?)?;
        let out = self.alloc(&out_shape)?;
        let (shape, [cond_strides, a_strides, b_strides, out_strides]) = merge_dims(
            &out_shape,
            [
                &cond.broadcast_strides(&out_shape)?,
                &a.broadcast_strides(&out_shape)?,
                &b.broadcast_strides(&out_shape)?,
                out.strides(),
            ],
        )?;
        let params = SelectParams {
            shape,
            cond_strides,
            a_strides,
            b_strides,
            out_strides,
        };
        let grid = elementwise_grid(&shape);
        self.dispatch(&Select, &[cond, a, b], &out, &params, grid)?;
        Ok(out)
    }

    /// Add elements equal to `value` to the start and end of each dimension.
    ///
    /// Fails if the length of `padding` is not the number of dimensions.
    pub fn pad(
        &mut self,
        a: &Tensor,
        padding: &[(usize, usize)],
        value: f32,
    ) -> Result<Tensor, GpuError> {
        if padding.len() != a.ndim() {
            return Err(GpuError::InvalidArgument("padding has wrong length"));
        }
        if padding.iter().all(|pad| *pad == (0, 0)) {
            return Ok(a.clone());
        }
        let out_shape: Vec<usize> = a
            .shape()
            .iter()
            .zip(padding)
            .map(|(size, (start, end))| start + size + end)
            .collect();
        let out = self.fill(&out_shape, value)?;
        let mut inner = out.clone();
        for (dim, (start, _)) in padding.iter().enumerate() {
            inner = inner.slice(dim, *start, start + a.shape()[dim])?;
        }
        self.unary_into(UnaryOp::Identity, a, &inner)?;
        Ok(out)
    }

    /// Create a tensor where every element is `value`.
    fn fill(&mut self, shape: &[usize], value: f32) -> Result<Tensor, GpuError> {
        let out = self.alloc(shape)?;
        self.dispatch(
            &Fill,
            &[],
            &out,
            &FillParams { value },
            Grid::Elements([out.len(), 1, 1]),
        )?;
        Ok(out)
    }

    /// Return a tensor with contiguous elements, copying the input if necessary.
    pub fn contiguous(&mut self, a: &Tensor) -> Result<Tensor, GpuError> {
        if a.is_contiguous() {
            return Ok(a.clone());
        }
        match a.dtype() {
            DataType::Float32 => self.unary(UnaryOp::Identity, a),
            DataType::Int32 => self.convert(Convert::CopyInts, a),
        }
    }

    /// Change the shape of a tensor, copying the input if necessary.
    pub fn reshape(&mut self, a: &Tensor, shape: &[usize]) -> Result<Tensor, GpuError> {
        if Some(a.len()) != checked_len(shape) {
            return Err(GpuError::InvalidArgument("shape has different length"));
        }
        Ok(self.contiguous(a)?.with_shape(shape))
    }

    /// Join tensors along a dimension.
    ///
    /// Fails if there are no inputs or `dim` is out of bounds.
    pub fn concat(&mut self, inputs: &[Tensor], dim: usize) -> Result<Tensor, GpuError> {
        let Some(first) = inputs.first().filter(|first| dim < first.ndim()) else {
            return Err(GpuError::InvalidArgument("invalid concat inputs"));
        };
        let mut out_shape = first.shape().to_vec();
        out_shape[dim] = 0;
        for input in inputs {
            let matches = input.ndim() == out_shape.len()
                && (0..out_shape.len()).all(|i| i == dim || input.shape()[i] == out_shape[i]);
            if !matches {
                return Err(GpuError::InvalidArgument("concat shapes don't match"));
            }
            out_shape[dim] += input.shape()[dim];
        }
        let mut non_empty = inputs.iter().filter(|input| !input.is_empty());
        if let (Some(input), None) = (non_empty.next(), non_empty.next()) {
            return Ok(input.clone());
        }

        let out = self.alloc(&out_shape)?;
        let mut start = 0;
        for input in inputs {
            let end = start + input.shape()[dim];
            self.unary_into(UnaryOp::Identity, input, &out.slice(dim, start, end)?)?;
            start = end;
        }
        Ok(out)
    }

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
        self.dispatch(&Gather, &[&a, &indices], &out, &params, grid)?;
        Ok(out)
    }

    /// Compute `softmax(a + bias)` over the last dimension.
    ///
    /// `bias` is broadcast to the shape of `a`. If `flush_nans_to_zero` is true,
    /// NaNs in the output are replaced by zeros.
    pub fn softmax(
        &mut self,
        a: &Tensor,
        bias: Option<&Tensor>,
        flush_nans_to_zero: bool,
    ) -> Result<Tensor, GpuError> {
        let op = Softmax {
            has_bias: bias.is_some(),
            flush_nans: flush_nans_to_zero,
            log: false,
        };
        self.softmax_op(op, a, bias)
    }

    /// Compute [`softmax`](Self::softmax) for an input whose content is not needed
    /// afterwards.
    ///
    /// This can overwrite `a` and any tensors which share its buffer. If `a` is the result
    /// of a matmul, passing the output of this to [`matmul_overwrite`](Self::matmul_overwrite)
    /// allows the three operations to be combined.
    pub fn softmax_overwrite(
        &mut self,
        a: &Tensor,
        bias: Option<&Tensor>,
        flush_nans_to_zero: bool,
    ) -> Result<Tensor, GpuError> {
        let can_combine = |op: &PendingOp| {
            matches!(
                &op.computation,
                Computation::MatMul { bias: None, addend, .. }
                    if op.activation == UnaryOp::Identity && (addend.is_none() || bias.is_none())
            )
        };
        if let Some(bias) = bias {
            // Check this before removing the pending operation.
            bias.broadcast(a.shape())?;
        }
        let pending = self
            .pending
            .iter()
            .position(|op| op.computes(a) && can_combine(op))
            .map(|index| self.pending.remove(index));
        let Some(PendingOp {
            computation:
                Computation::MatMul {
                    a: q,
                    b: k,
                    addend,
                    params: matmul_params,
                    ..
                },
            out,
            label,
            ..
        }) = pending
        else {
            return self.softmax(a, bias, flush_nans_to_zero);
        };
        let bias = bias.cloned().or(addend);
        let (params, grid) = softmax_params(a, bias.as_ref())?;
        let op = Softmax {
            has_bias: bias.is_some(),
            flush_nans: flush_nans_to_zero,
            log: false,
        };
        let computation = Computation::AttentionWeights {
            scores: ScoreInputs {
                q,
                k,
                params: matmul_params,
            },
            bias,
            op,
            params,
            grid,
        };
        self.defer_op(PendingOp::new(computation, out.clone(), label))?;
        Ok(out)
    }

    /// Compute the logarithm of `softmax(a)` over the last dimension.
    pub fn log_softmax(&mut self, a: &Tensor) -> Result<Tensor, GpuError> {
        let op = Softmax {
            has_bias: false,
            flush_nans: false,
            log: true,
        };
        self.softmax_op(op, a, None)
    }

    fn softmax_op(
        &mut self,
        op: Softmax,
        a: &Tensor,
        bias: Option<&Tensor>,
    ) -> Result<Tensor, GpuError> {
        let (params, grid) = softmax_params(a, bias)?;
        let a = self.contiguous(a)?;
        let out = self.alloc(a.shape())?;
        self.dispatch(&op, &[&a, bias.unwrap_or(&a)], &out, &params, grid)?;
        Ok(out)
    }

    /// Normalize the last `n_dims` dimensions of a tensor to have a mean of zero
    /// and standard deviation of one, then multiply by `scale` and add `bias`.
    ///
    /// If `rms` is true, values are divided by their root mean square instead.
    ///
    /// Fails if `scale` or `bias` is not contiguous, or its shape doesn't match the
    /// normalized dimensions, or if `n_dims` exceeds the number of dimensions.
    pub fn layer_norm(
        &mut self,
        a: &Tensor,
        n_dims: usize,
        scale: Option<&Tensor>,
        bias: Option<&Tensor>,
        epsilon: f32,
        rms: bool,
    ) -> Result<Tensor, GpuError> {
        let (_, row_shape) = split_last_dims(a.shape(), n_dims)?;
        let is_param = |param: &Tensor| param.is_contiguous() && param.shape() == row_shape;
        if !scale.is_none_or(is_param) || !bias.is_none_or(is_param) {
            return Err(GpuError::Unsupported("layer norm scale or bias shape"));
        }
        let op = LayerNorm {
            has_scale: scale.is_some(),
            has_bias: bias.is_some(),
            rms,
            is_instance_norm: false,
        };
        self.normalize(op, a, n_dims, 0, [scale, bias], epsilon)
    }

    /// Normalize each channel of a tensor with shape `[N, C, ...]`, then multiply by `scale`
    /// and add `bias`, which have an element for each channel.
    pub fn instance_norm(
        &mut self,
        a: &Tensor,
        scale: &Tensor,
        bias: &Tensor,
        epsilon: f32,
    ) -> Result<Tensor, GpuError> {
        let &[_, channels, ..] = a.shape() else {
            return Err(GpuError::InvalidArgument("input has too few dimensions"));
        };
        if scale.shape() != [channels] || bias.shape() != [channels] {
            return Err(GpuError::InvalidArgument("scale or bias has wrong shape"));
        }
        let (scale, bias) = (self.contiguous(scale)?, self.contiguous(bias)?);
        let op = LayerNorm {
            has_scale: true,
            has_bias: true,
            rms: false,
            is_instance_norm: true,
        };
        let params = [Some(&scale), Some(&bias)];
        self.normalize(op, a, a.ndim() - 2, channels, params, epsilon)
    }

    /// Normalize each channel of a tensor with shape `[N, C, ...]` using a known mean and variance,
    /// then multiply by a scale and add a bias.
    ///
    /// `weights` contains the scale, bias, mean and variance, which have an element for each
    /// channel.
    pub fn batch_norm(
        &mut self,
        a: &Tensor,
        weights: [&Tensor; 4],
        epsilon: f32,
    ) -> Result<Tensor, GpuError> {
        let &[batch, channels, ref channel_shape @ ..] = a.shape() else {
            return Err(GpuError::InvalidArgument("input has too few dimensions"));
        };
        if weights.iter().any(|x| x.shape() != [channels]) {
            return Err(GpuError::InvalidArgument(
                "batch norm weights have wrong shape",
            ));
        }
        let [scale, bias, mean, variance] = weights;
        let a = self.contiguous(a)?;
        let scale = self.contiguous(scale)?;
        let bias = self.contiguous(bias)?;
        let mean = self.contiguous(mean)?;
        let variance = self.contiguous(variance)?;
        let out = self.alloc(a.shape())?;
        let channel_len = channel_shape.iter().product();
        let params = BatchNormParams {
            channels: to_u32(channels)?,
            channel_len: to_u32(channel_len)?,
            epsilon,
        };
        let grid = Grid::Elements([channel_len, channels, batch]);
        let inputs = [&a, &scale, &bias, &mean, &variance];
        self.dispatch(&BatchNorm, &inputs, &out, &params, grid)?;
        Ok(out)
    }

    /// Divide each vector in the last dimension by its L2 norm, or its L1 norm if `l1` is true.
    ///
    /// Vectors whose norm is zero are set to zero.
    pub fn lp_norm(&mut self, a: &Tensor, l1: bool) -> Result<Tensor, GpuError> {
        let (outer_shape, last_dim) = split_last_dims(a.shape(), 1)?;
        let (params, grid) = reduce_params(outer_shape, last_dim[0])?;
        let a = self.contiguous(a)?;
        let out = self.alloc(a.shape())?;
        self.dispatch(&LpNorm { l1 }, &[&a], &out, &params, grid)?;
        Ok(out)
    }

    /// Normalize the last `n_dims` dimensions.
    ///
    /// The scale and bias must be contiguous and have the size that `op` requires. `channels`
    /// is only used for instance normalization.
    fn normalize(
        &mut self,
        op: LayerNorm,
        a: &Tensor,
        n_dims: usize,
        channels: usize,
        [scale, bias]: [Option<&Tensor>; 2],
        epsilon: f32,
    ) -> Result<Tensor, GpuError> {
        let (outer_shape, row_shape) = split_last_dims(a.shape(), n_dims)?;
        let n_rows: usize = outer_shape.iter().product();
        let row_len: usize = row_shape.iter().product();
        let a = self.contiguous(a)?;
        let out = self.alloc(a.shape())?;
        let params = LayerNormParams {
            row_len: to_u32(row_len)?,
            channels: to_u32(channels)?,
            epsilon,
        };
        self.dispatch(
            &op,
            &[&a, scale.unwrap_or(&a), bias.unwrap_or(&a)],
            &out,
            &params,
            Grid::Rows {
                count: n_rows,
                row_len,
            },
        )?;
        Ok(out)
    }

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
        self.dispatch(&Reduce { op }, &[&a], &out, &params, grid)?;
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
        let (outer_shape, last_dim) = split_last_dims(a.shape(), 1)?;
        let row_len = last_dim[0];
        if row_len == 0 {
            return Err(GpuError::InvalidArgument("arg_max dimension is empty"));
        }
        if i32::try_from(row_len).is_err() {
            return Err(GpuError::Unsupported("tensor is too large"));
        }
        let out = self.alloc_with_type(DataType::Int32, outer_shape)?;
        let (params, grid) = reduce_params(outer_shape, row_len)?;
        self.dispatch(&ArgMax { min }, &[&a], &out, &params, grid)?;
        Ok(out)
    }

    /// Multiply the matrices in the last two dimensions of `a` and `b`, and
    /// scale the result by `alpha`.
    ///
    /// Other dimensions are broadcast together. The result is filled with zeros if
    /// the dimension that is summed over is empty.
    pub fn matmul(&mut self, a: &Tensor, b: &Tensor, alpha: f32) -> Result<Tensor, GpuError> {
        self.matmul_add(a, b, alpha, None)
    }

    /// Compute [`matmul`](Self::matmul) and add `bias`, which contains an element for each
    /// column of the matrices in the output.
    pub fn matmul_add(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        alpha: f32,
        bias: Option<&Tensor>,
    ) -> Result<Tensor, GpuError> {
        let ([a_batch @ .., rows, depth], [b_batch @ .., b_rows, cols]) = (a.shape(), b.shape())
        else {
            return Err(GpuError::Unsupported("matmul with vector input"));
        };
        if depth != b_rows {
            return Err(GpuError::InvalidArgument("matmul shapes don't match"));
        }
        if bias.is_some_and(|bias| bias.shape() != [*cols]) {
            return Err(GpuError::InvalidArgument("matmul bias has wrong shape"));
        }
        let bias = bias.map(|bias| self.contiguous(bias)).transpose()?;
        let bias = bias.map(Bias::Columns);
        let batch_shape = broadcast_shapes(a_batch, b_batch)?;
        let out = self.alloc(&[&batch_shape, &[*rows, *cols][..]].concat())?;

        // If there is one `b` matrix, combine batches of `a` into one matrix.
        // This avoids partial tiles at the end of each batch.
        if b.ndim() == 2 && a.ndim() > 2 && a.is_contiguous() {
            let total_rows = a_batch.iter().product::<usize>() * rows;
            self.matmul_into(
                &a.with_shape(&[total_rows, *depth]),
                b,
                &out.with_shape(&[total_rows, *cols]),
                alpha,
                bias,
            )?;
        } else {
            self.matmul_into(a, b, &out, alpha, bias)?;
        }
        Ok(out)
    }

    /// Compute [`matmul`](Self::matmul) for an input `a` whose content is not needed
    /// afterwards.
    ///
    /// This can overwrite `a` and any tensors which share its buffer. It can be combined with
    /// the operations which compute `a`. See [`softmax_overwrite`](Self::softmax_overwrite).
    pub fn matmul_overwrite(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        alpha: f32,
    ) -> Result<Tensor, GpuError> {
        let attention = self.pending.iter().enumerate().find_map(|(index, op)| {
            let Computation::AttentionWeights {
                scores: ScoreInputs { q, k, params },
                bias,
                op: softmax,
                ..
            } = &op.computation
            else {
                return None;
            };
            let (_, v_shape) = split_last_dims(b.shape(), 2).ok()?;
            if !op.computes(a) || v_shape != [params.cols as usize, params.depth as usize] {
                return None;
            }
            // This fails if `v` has batch dimensions that the scores don't.
            let params = attention_params(q, k, params, a.shape(), bias.as_ref(), b).ok()?;
            let params = AttentionParams {
                out_scale: alpha,
                ..params
            };
            if !self.matmul_options.method.use_attention(&params) {
                return None;
            }
            let computation = Computation::Attention {
                q: q.clone(),
                k: k.clone(),
                v: b.clone(),
                bias: bias.clone(),
                flush_nans: softmax.flush_nans,
                params,
            };
            Some((index, computation, op.label))
        });
        let Some((index, computation, label)) = attention else {
            return self.matmul(a, b, alpha);
        };
        let (batch_shape, _) = split_last_dims(a.shape(), 1)?;
        let depth = b.shape()[b.ndim() - 1];
        let out = self.alloc(&[batch_shape, &[depth]].concat())?;
        self.pending.remove(index);
        self.defer_op(PendingOp::new(computation, out.clone(), label))?;
        Ok(out)
    }

    /// Set `out` to `a @ b * alpha + bias`.
    ///
    /// `out` and `bias` must be contiguous. `bias` must have the expected length.
    fn matmul_into(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        out: &Tensor,
        alpha: f32,
        bias: Option<Bias>,
    ) -> Result<(), GpuError> {
        let a = self.supported_matrix(a)?;
        let b = self.supported_matrix(b)?;

        let ([.., depth], [batch_shape @ .., rows, cols]) = (a.shape(), out.shape()) else {
            unreachable!("inputs have at least two dims");
        };
        let (a_strides, a_batch_strides) = matrix_strides(&a, batch_shape)?;
        let (b_strides, b_batch_strides) = matrix_strides(&b, batch_shape)?;
        let (merged_batch, [a_batch_strides, b_batch_strides]) =
            merge_dims(batch_shape, [&a_batch_strides, &b_batch_strides])?;

        let computation = Computation::MatMul {
            a: a.clone(),
            b: b.clone(),
            bias,
            addend: None,
            params: MatMulParams {
                alpha,
                rows: to_u32(*rows)?,
                cols: to_u32(*cols)?,
                depth: to_u32(*depth)?,
                a_strides,
                b_strides,
                batch_shape: merged_batch,
                a_batch_strides,
                b_batch_strides,
            },
        };
        self.defer(computation, out)
    }

    /// Copy a matmul input if the backend doesn't support its strides.
    fn supported_matrix(&mut self, x: &Tensor) -> Result<Tensor, GpuError> {
        let (&[.., rows, cols], &[.., row_stride, col_stride]) = (x.shape(), x.strides()) else {
            unreachable!("inputs have at least two dims");
        };
        if self
            .matmul_options
            .method
            .supports_matrix(rows, cols, [row_stride, col_stride])
        {
            Ok(x.clone())
        } else {
            self.contiguous(x)
        }
    }

    /// Convolve an `[N, C, H, W]` input with `[O, C / groups, H, W]` kernels.
    ///
    /// `bias` contains a value to add to each output channel.
    ///
    /// Fails if `groups` is zero or doesn't divide the number of channels.
    pub fn conv(
        &mut self,
        a: &Tensor,
        weights: &Tensor,
        bias: Option<&Tensor>,
        groups: usize,
        window: &Window,
    ) -> Result<Tensor, GpuError> {
        if let Some(bias) = bias {
            if bias.shape() != &weights.shape()[..1] {
                return Err(GpuError::InvalidArgument("conv bias has wrong shape"));
            }
            // Add the bias separately if there are several groups, except in depthwise
            // convolutions. The kernels for matrix multiplications add the same bias to each group.
            let is_depthwise = weights.shape().get(1) == Some(&1);
            if groups > 1 && !is_depthwise {
                let result = self.conv(a, weights, None, groups, window)?;
                let bias = bias.unsqueeze(1)?.unsqueeze(2)?;
                return self.binary(BinaryOp::Add, &result, &bias);
            }
        }

        let (
            &[batch, in_channels, in_h, in_w],
            &[out_channels, group_in_channels, kernel_h, kernel_w],
        ) = (a.shape(), weights.shape())
        else {
            return Err(GpuError::InvalidArgument("conv inputs are not 4D"));
        };
        if groups == 0
            || group_in_channels * groups != in_channels
            || !out_channels.is_multiple_of(groups)
        {
            return Err(GpuError::InvalidArgument("conv channels don't match"));
        }
        let a = self.contiguous(a)?;
        let weights = self.contiguous(weights)?;
        let bias = bias.map(|bias| self.contiguous(bias)).transpose()?;
        let [out_h, out_w] = window.out_size;
        let out = self.alloc(&[batch, out_channels, out_h, out_w])?;
        let params = WindowParams::new(
            [in_channels, in_h, in_w],
            out_channels,
            [kernel_h, kernel_w],
            window,
        )?;

        if group_in_channels == 1 && groups > 1 {
            // Use tiles if this allows input elements to be used for several outputs.
            let is_tiled = kernel_h == kernel_w
                && kernel_w <= DEPTHWISE_MAX_TILED_KERNEL
                && window.strides == [1, 1]
                && window.dilations == [1, 1];
            let [tile_h, tile_w] = if is_tiled { DEPTHWISE_TILE } else { [1, 1] };
            let grid = [
                out_w.div_ceil(tile_w),
                out_h.div_ceil(tile_h),
                batch * out_channels,
            ];
            let computation = Computation::ConvDepthwise {
                input: a,
                weights,
                bias,
                tiled_kernel: is_tiled.then_some(kernel_w),
                params,
                grid: Grid::Elements(grid),
            };
            self.defer(computation, &out)?;
            return Ok(out);
        }

        let is_pointwise = [kernel_h, kernel_w] == [1, 1]
            && window.strides == [1, 1]
            && window.pad_start == [0, 0]
            && window.out_size == [in_h, in_w];
        if is_pointwise {
            let group_out_channels = out_channels / groups;
            let in_len = in_h * in_w;
            self.matmul_into(
                &weights.with_shape(&[groups, group_out_channels, group_in_channels]),
                &a.with_shape(&[batch, groups, group_in_channels, in_len]),
                &out.with_shape(&[batch, groups, group_out_channels, in_len]),
                1.,
                bias.map(Bias::Rows),
            )?;
            return Ok(out);
        }

        // Backends can calculate offsets in the weights as 32-bit integers.
        to_u32(weights.len())?;
        let computation = Computation::Conv {
            input: a,
            weights,
            bias,
            addend: None,
            batch: to_u32(batch)?,
            groups: to_u32(groups)?,
            params,
        };
        self.defer(computation, &out)?;
        Ok(out)
    }

    /// Compute the transposed convolution of an `[N, C, H, W]` input with
    /// `[C, O, H, W]` kernels.
    pub fn conv_transpose(
        &mut self,
        a: &Tensor,
        weights: &Tensor,
        bias: Option<&Tensor>,
        window: &Window,
    ) -> Result<Tensor, GpuError> {
        let (
            &[batch, in_channels, in_h, in_w],
            &[kernel_channels, out_channels, kernel_h, kernel_w],
        ) = (a.shape(), weights.shape())
        else {
            return Err(GpuError::InvalidArgument("conv inputs are not 4D"));
        };
        if kernel_channels != in_channels {
            return Err(GpuError::InvalidArgument("conv channels don't match"));
        }
        if bias.is_some_and(|bias| bias.shape() != [out_channels]) {
            return Err(GpuError::InvalidArgument("conv bias has wrong shape"));
        }
        if window.dilations != [1, 1] {
            return Err(GpuError::Unsupported("dilated transposed conv"));
        }
        let [out_h, out_w] = window.out_size;
        let params = WindowParams::new(
            [in_channels, in_h, in_w],
            out_channels,
            [kernel_h, kernel_w],
            window,
        )?;

        // Multiply each input position by the kernels, then add the products which contribute
        // to each output position.
        let kernel_len = kernel_h * kernel_w;
        let a = self.reshape(a, &[batch, in_channels, in_h * in_w])?;
        let weights = self
            .reshape(weights, &[in_channels, out_channels * kernel_len])?
            .permute(&[1, 0])?;
        let columns = self.matmul(&weights, &a, 1.)?;
        let bias = bias.map(|bias| self.contiguous(bias)).transpose()?;
        let out = self.alloc(&[batch, out_channels, out_h, out_w])?;
        self.dispatch(
            &Col2Im {
                has_bias: bias.is_some(),
            },
            // Pass any tensor in place of the bias if there isn't one.
            &[&columns, bias.as_ref().unwrap_or(&columns)],
            &out,
            &params,
            Grid::Elements([out_w, out_h, batch * out_channels]),
        )?;
        Ok(out)
    }

    /// Apply a Gated Recurrent Unit (GRU) to an `[S, N, I]` sequence.
    ///
    /// Returns the hidden state for each item in the sequence, as an `[S, D, N, H]` tensor,
    /// and the final state for each direction, as a `[D, N, H]` tensor. Fails if the sequence
    /// is empty.
    ///
    /// `D` is the number of directions. `weights` is a `[D, 3H, I]` tensor and
    /// `recurrent_weights` is a `[D, 3H, H]` tensor, which contain weights for the update,
    /// reset and hidden gates. `bias` is a `[D, 6H]` tensor containing the input biases for
    /// these gates, followed by the recurrent ones. `initial_hidden` is a `[D, N, H]` tensor.
    ///
    /// The reset gate is applied after multiplying by the recurrent weights. This is the
    /// same as ONNX's `GRU` operator when `linear_before_reset` is true.
    pub fn gru(
        &mut self,
        direction: Direction,
        a: &Tensor,
        weights: &Tensor,
        recurrent_weights: &Tensor,
        bias: Option<&Tensor>,
        initial_hidden: Option<&Tensor>,
    ) -> Result<[Tensor; 2], GpuError> {
        let (&[seq_len, batch, input_size], &[n_dirs, gates_size, hidden_size]) =
            (a.shape(), recurrent_weights.shape())
        else {
            return Err(GpuError::InvalidArgument("GRU inputs are not 3D"));
        };
        let reverse_dirs = match direction {
            Direction::Forward => 0b0,
            Direction::Reverse => 0b1,
            Direction::Bidirectional => 0b10,
        };
        let expected_dirs = if direction == Direction::Bidirectional {
            2
        } else {
            1
        };
        if n_dirs != expected_dirs
            || gates_size != hidden_size * 3
            || weights.shape() != [n_dirs, gates_size, input_size]
            || bias.is_some_and(|bias| bias.shape() != [n_dirs, hidden_size * 6])
            || initial_hidden.is_some_and(|hidden| hidden.shape() != [n_dirs, batch, hidden_size])
        {
            return Err(GpuError::InvalidArgument("GRU shapes don't match"));
        }
        if seq_len == 0 {
            return Err(GpuError::Unsupported("sequence is empty"));
        }

        // Multiply the inputs for all steps by the weights.
        let a = self.reshape(a, &[1, seq_len * batch, input_size])?;
        let mut from_input = self.matmul(&a, &weights.permute(&[0, 2, 1])?, 1.)?;
        if let Some(bias) = bias {
            let bias = bias.split_dim(1, &[2, gates_size])?;
            from_input = self.concat(&[from_input, bias], 1)?;
        }

        let gru_step = GruStep {
            has_bias: bias.is_some(),
        };

        let recurrent_weights = self.contiguous(&recurrent_weights.permute(&[0, 2, 1])?)?;
        let mut state = match initial_hidden {
            Some(hidden) => self.contiguous(hidden)?,
            None => self.fill(&[n_dirs, batch, hidden_size], 0.)?,
        };
        let from_state = self.alloc(&[n_dirs, batch, gates_size])?;

        // States in the order that they are computed. This is the reverse of the output's
        // order for one of the directions.
        let states = self.alloc(&[seq_len, n_dirs, batch, hidden_size])?;
        for step in 0..seq_len {
            self.matmul_into(&state, &recurrent_weights, &from_state, 1., None)?;
            let next_state = states.slice(0, step, step + 1)?.squeeze(0)?;
            let params = GruParams {
                seq_len: to_u32(seq_len)?,
                batch: to_u32(batch)?,
                hidden_size: to_u32(hidden_size)?,
                step: to_u32(step)?,
                reverse_dirs,
            };
            self.dispatch(
                &gru_step,
                &[&from_input, &from_state, &state],
                &next_state,
                &params,
                Grid::Elements([hidden_size, batch, n_dirs]),
            )?;
            state = next_state;
        }

        if direction == Direction::Forward {
            return Ok([states, state]);
        }
        let last = i32::try_from(seq_len - 1)
            .map_err(|_| GpuError::Unsupported("sequence is too long"))?;
        let reversed: Vec<i32> = (0..=last).rev().collect();
        let backward = states.slice(1, n_dirs - 1, n_dirs)?;
        let backward = self.gather(&backward, 0, &reversed, &[seq_len])?;
        let hidden_seq = if direction == Direction::Bidirectional {
            let forward = states.slice(1, 0, 1)?;
            self.concat(&[forward, backward], 1)?
        } else {
            backward
        };
        Ok([hidden_seq, state])
    }

    /// Apply pooling to the last two dimensions of an `[N, C, H, W]` input.
    pub fn pool(
        &mut self,
        op: PoolOp,
        a: &Tensor,
        kernel_size: [usize; 2],
        window: &Window,
    ) -> Result<Tensor, GpuError> {
        let &[batch, channels, in_h, in_w] = a.shape() else {
            return Err(GpuError::InvalidArgument("pool input is not 4D"));
        };
        if window.dilations != [1, 1] {
            return Err(GpuError::Unsupported("dilated pooling"));
        }
        let a = self.contiguous(a)?;
        let [out_h, out_w] = window.out_size;
        let out = self.alloc(&[batch, channels, out_h, out_w])?;
        let params = WindowParams::new([channels, in_h, in_w], channels, kernel_size, window)?;
        let grid = Grid::Elements([out_w, out_h, batch * channels]);
        self.dispatch(&Pool { op }, &[&a], &out, &params, grid)?;
        Ok(out)
    }

    /// Sample an `[N, C, H, W]` input at positions given by a grid, using bilinear
    /// interpolation. Pixels outside the input are zero.
    ///
    /// `coords` has shape `[N, out_h, out_w, 2]` and contains X and Y coordinates in the range
    /// `[-1, 1]`. These refer to the centers of pixels at the edges if `align_corners` is
    /// true, or their outer edges otherwise.
    pub fn grid_sample(
        &mut self,
        a: &Tensor,
        coords: &Tensor,
        align_corners: bool,
    ) -> Result<Tensor, GpuError> {
        let (&[batch, channels, in_h, in_w], &[coords_batch, out_h, out_w, 2]) =
            (a.shape(), coords.shape())
        else {
            return Err(GpuError::InvalidArgument(
                "grid_sample inputs have wrong shape",
            ));
        };
        if batch != coords_batch {
            return Err(GpuError::InvalidArgument("batch sizes don't match"));
        }
        let a = self.contiguous(a)?;
        let coords = self.contiguous(coords)?;
        let out = self.alloc(&[batch, channels, out_h, out_w])?;
        let scale = |size: usize| size as f32 - if align_corners { 1. } else { 0. };
        let params = GridSampleParams {
            channels: to_u32(channels)?,
            in_h: to_u32(in_h)?,
            in_w: to_u32(in_w)?,
            out_h: to_u32(out_h)?,
            out_w: to_u32(out_w)?,
            scale_y: scale(in_h),
            scale_x: scale(in_w),
            offset: if align_corners { 0. } else { -0.5 },
        };
        let grid = Grid::Elements([out_w, out_h, batch * channels]);
        self.dispatch(&GridSample, &[&a, &coords], &out, &params, grid)?;
        Ok(out)
    }

    /// Resize the last two dimensions of an `[N, C, H, W]` input using bilinear
    /// interpolation.
    ///
    /// `axes` describes how to resize the height and width.
    pub fn resize_linear(&mut self, a: &Tensor, axes: [ResizeAxis; 2]) -> Result<Tensor, GpuError> {
        let &[batch, channels, in_h, in_w] = a.shape() else {
            return Err(GpuError::InvalidArgument("resize input is not 4D"));
        };
        let [y, x] = axes;
        if in_h * in_w == 0 && y.out_size * x.out_size != 0 {
            return Err(GpuError::InvalidArgument("resize input is empty"));
        }
        // The kernel can only clamp coordinates which are not NaN.
        let is_finite = |axis: &ResizeAxis| axis.scale.is_finite() && axis.offset.is_finite();
        if !axes.iter().all(is_finite) {
            return Err(GpuError::InvalidArgument("resize scale is not finite"));
        }
        let a = self.contiguous(a)?;
        let out = self.alloc(&[batch, channels, y.out_size, x.out_size])?;
        let params = ResizeParams {
            in_h: to_u32(in_h)?,
            in_w: to_u32(in_w)?,
            out_h: to_u32(y.out_size)?,
            out_w: to_u32(x.out_size)?,
            scale_y: y.scale,
            scale_x: x.scale,
            offset_y: y.offset,
            offset_x: x.offset,
        };
        let grid = Grid::Elements([x.out_size, y.out_size, batch * channels]);
        self.dispatch(&ResizeLinear, &[&a], &out, &params, grid)?;
        Ok(out)
    }
}
