use rten_base::bit_set::BitSet;
use rten_base::byte_cast::{FromByteArray, ToByteArray, cast_mut_slice, cast_slice};
use rten_base::num::IsNaN;
use rten_shape_inference::UnaryOp;
use rten_tensor::prelude::*;
use rten_tensor::{CowTensor, Tensor, TensorView};
use smallvec::SmallVec;

use crate::buffer_pool::{AutoReturn, BufferPool};
use crate::infer_shapes::InferShapes;
use crate::operator::{
    InPlaceInputs, IntoOpResult, OpError, OpRunContext, Operator, OutputList, OutputType,
    OutputTypeList, OutputTypesContext,
};
use crate::ops::reduce::{cmp_nan_greater, cmp_nan_less};
use crate::ops::{map_value_as_bits, map_view_as_bits, resolve_axis, try_resolve_index};
use crate::value::{BitCastTo, BitsView, DataType, Value, ValueOrView, ValueView};

// Specifies how to combine an existing element value with an update in a
// scatter operation.
#[derive(Copy, Clone, Debug)]
pub enum ScatterReduction {
    /// Add the existing value and update.
    Add,

    /// Multiply the existing value with the update.
    Mul,

    /// Take the minimum of the existing value and the update, propagating NaNs.
    Min,

    /// Take the maximum of the existing value and the update, propagating NaNs.
    Max,
}

/// Element types which support all [`ScatterReduction`]s.
trait ScatterElement:
    Copy + PartialOrd + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self> + IsNaN
{
}

impl<T> ScatterElement for T where
    T: Copy + PartialOrd + std::ops::Add<Output = T> + std::ops::Mul<Output = T> + IsNaN
{
}

/// Locations in a contiguous output tensor that a scatter operation writes
/// slices of the contiguous `updates` tensor to.
struct ScatterOffsets {
    /// Output offset of each slice of `updates`, in order.
    offsets: Vec<usize>,

    /// Length of each slice of `updates`.
    slice_len: usize,
}

/// Return the strides of a contiguous tensor with a given shape.
fn contiguous_strides(shape: &[usize]) -> SmallVec<[usize; 5]> {
    let mut strides: SmallVec<[usize; 5]> = SmallVec::from_elem(0, shape.len());
    let mut stride = 1;
    for (dim_stride, size) in strides.iter_mut().zip(shape).rev() {
        *dim_stride = stride;
        stride *= size;
    }
    strides
}

/// Compute the output offset of each element of `updates` for ScatterElements.
fn scatter_elements_offsets(
    pool: &BufferPool,
    data_shape: &[usize],
    indices: TensorView<i32>,
    updates_shape: &[usize],
    axis: isize,
) -> Result<ScatterOffsets, OpError> {
    let ndim = data_shape.len();
    if indices.ndim() != ndim {
        return Err(OpError::invalid_value(
            "`data` and `indices` must have same rank",
        ));
    }
    if indices.shape() != updates_shape {
        return Err(OpError::invalid_value(
            "`indices` and `updates` must have same shape",
        ));
    }
    let axis = resolve_axis(ndim, axis)?;
    if indices
        .shape()
        .iter()
        .zip(data_shape)
        .enumerate()
        .any(|(dim, (index_size, data_size))| dim != axis && index_size > data_size)
    {
        return Err(OpError::incompatible_input_shapes(
            "`indices` size must be <= `data` size in non-axis dimensions",
        ));
    }

    let strides = contiguous_strides(data_shape);
    let axis_size = data_shape[axis];
    let axis_stride = strides[axis];
    let inner_dim = ndim - 1;
    let row_len = indices.size(inner_dim);

    let mut offsets = Vec::with_capacity(indices.len());
    if row_len == 0 {
        return Ok(ScatterOffsets {
            offsets,
            slice_len: 1,
        });
    }

    // Visit rows of `indices` in order, tracking the position of the row and
    // the output offset of that position excluding the `axis` dimension.
    let indices = indices.to_contiguous_in(pool).auto_return(pool);
    let mut pos: SmallVec<[usize; 5]> = SmallVec::from_elem(0, inner_dim);
    let mut base_offset = 0;
    for row in indices.data().chunks_exact(row_len) {
        if axis == inner_dim {
            for &index in row {
                offsets.push(base_offset + try_resolve_index(axis_size, index)? * axis_stride);
            }
        } else {
            for (col, &index) in row.iter().enumerate() {
                offsets
                    .push(base_offset + col + try_resolve_index(axis_size, index)? * axis_stride);
            }
        }

        for dim in (0..inner_dim).rev() {
            pos[dim] += 1;
            if dim != axis {
                base_offset += strides[dim];
            }
            if pos[dim] < indices.size(dim) {
                break;
            }
            if dim != axis {
                base_offset -= pos[dim] * strides[dim];
            }
            pos[dim] = 0;
        }
    }

    Ok(ScatterOffsets {
        offsets,
        slice_len: 1,
    })
}

/// Compute the output offset of each slice of `updates` for ScatterND.
fn scatter_nd_offsets(
    pool: &BufferPool,
    data_shape: &[usize],
    indices: TensorView<i32>,
    updates_shape: &[usize],
) -> Result<ScatterOffsets, OpError> {
    if data_shape.is_empty() || indices.ndim() == 0 {
        return Err(OpError::invalid_value(
            "`data` and `indices` must have rank >= 1",
        ));
    }

    // Per spec, the `indices` tensor is treated as a set of K-tuples where
    // `k <= data.ndim()`, specifying the indices of slices to update.
    let k = indices.size(indices.ndim() - 1);
    if k > data_shape.len() {
        return Err(OpError::incompatible_input_shapes(
            "last dimension of `indices` must be <= rank of `data`",
        ));
    }

    let expected_update_dim = data_shape.len() + indices.ndim() - k - 1;
    if updates_shape.len() != expected_update_dim {
        return Err(OpError::invalid_value(
            "`updates` does not have expected rank",
        ));
    }

    let mut expected_update_shape: SmallVec<[usize; 5]> = SmallVec::new();
    expected_update_shape.extend_from_slice(&indices.shape()[..indices.ndim() - 1]);
    expected_update_shape.extend_from_slice(&data_shape[k..]);
    if updates_shape != expected_update_shape.as_slice() {
        return Err(OpError::invalid_value(
            "`updates` does not have expected shape",
        ));
    }

    let strides = contiguous_strides(data_shape);
    let indices = indices.to_contiguous_in(pool).auto_return(pool);
    let n_slices: usize = indices.shape()[..indices.ndim() - 1].iter().product();
    let mut offsets = Vec::with_capacity(n_slices);
    for slice in 0..n_slices {
        let index = &indices.data()[slice * k..][..k];
        let mut offset = 0;
        for ((&i, &size), &stride) in index.iter().zip(data_shape).zip(&strides) {
            offset += try_resolve_index(size, i)? * stride;
        }
        offsets.push(offset);
    }

    Ok(ScatterOffsets {
        offsets,
        slice_len: data_shape[k..].iter().product(),
    })
}

/// Scatter function which combines slices of `updates` with the existing
/// elements of `out` at the given offsets.
type ReduceFn<T> = fn(out: &mut [T], offsets: &ScatterOffsets, updates: &[T], ScatterReduction);

/// Scatter slices of `updates` into `out`, combining them with existing
/// elements using `reduction`.
fn scatter_reduce_slices<T: ScatterElement>(
    out: &mut [T],
    offsets: &ScatterOffsets,
    updates: &[T],
    reduction: ScatterReduction,
) {
    // Select the reduction outside the loop so that it is inlined.
    match reduction {
        ScatterReduction::Add => reduce_slices(out, offsets, updates, |x, y| x + y),
        ScatterReduction::Mul => reduce_slices(out, offsets, updates, |x, y| x * y),

        // nb. In the operations below, we prefer to keep the current value
        // unless the update is definitely less or NaN.
        ScatterReduction::Min => {
            reduce_slices(out, offsets, updates, |current, update| match cmp_nan_less(
                update, current,
            ) {
                std::cmp::Ordering::Less => update,
                _ => current,
            })
        }
        ScatterReduction::Max => {
            reduce_slices(
                out,
                offsets,
                updates,
                |current, update| match cmp_nan_greater(update, current) {
                    std::cmp::Ordering::Greater => update,
                    _ => current,
                },
            )
        }
    }
}

/// Scatter slices of `updates` into `out`, combining them with existing
/// elements using `reduce(current, update)`.
#[inline(always)]
fn reduce_slices<T: Copy>(
    out: &mut [T],
    offsets: &ScatterOffsets,
    updates: &[T],
    reduce: impl Fn(T, T) -> T,
) {
    match offsets.slice_len {
        0 => {}
        1 => {
            for (&offset, &update) in offsets.offsets.iter().zip(updates) {
                out[offset] = reduce(out[offset], update);
            }
        }
        slice_len => {
            for (&offset, update_slice) in
                offsets.offsets.iter().zip(updates.chunks_exact(slice_len))
            {
                for (out_el, update) in out[offset..][..slice_len].iter_mut().zip(update_slice) {
                    *out_el = reduce(*out_el, *update);
                }
            }
        }
    }
}

/// Variant of [`scatter_reduce_slices`] for elements of type `T` stored as
/// type `X` with the same size.
fn scatter_reduce_slices_as<X: ToByteArray, T: FromByteArray + ScatterElement>(
    out: &mut [X],
    offsets: &ScatterOffsets,
    updates: &[X],
    reduction: ScatterReduction,
) {
    let out = cast_mut_slice(out).expect("element sizes should match");
    let updates = cast_slice(updates).expect("element sizes should match");
    scatter_reduce_slices::<T>(out, offsets, updates, reduction)
}

/// Scatter slices of `updates` into `out`, replacing existing elements.
fn scatter_copy_slices<T: Copy>(out: &mut [T], offsets: &ScatterOffsets, updates: &[T]) {
    match offsets.slice_len {
        0 => {}
        1 => {
            for (&offset, &update) in offsets.offsets.iter().zip(updates) {
                out[offset] = update;
            }
        }
        slice_len => {
            for (&offset, update_slice) in
                offsets.offsets.iter().zip(updates.chunks_exact(slice_len))
            {
                out[offset..][..slice_len].copy_from_slice(update_slice);
            }
        }
    }
}

/// Copy `data` and write `updates` to it at `offsets`.
fn scatter<T: Copy>(
    pool: &BufferPool,
    data: CowTensor<T>,
    updates: TensorView<T>,
    offsets: &ScatterOffsets,
    reduction: Option<ScatterReduction>,
    reduce: ReduceFn<T>,
) -> Tensor<T> {
    let updates = updates.to_contiguous_in(pool).auto_return(pool);
    let mut output = data.into_owned_in(pool).into_contiguous_in(pool);
    match reduction {
        Some(reduction) => reduce(output.data_mut(), offsets, updates.data(), reduction),
        None => scatter_copy_slices(output.data_mut(), offsets, updates.data()),
    }
    output.into()
}

/// Element type used to share scatter code between types of the same size.
trait ScatterBits: Copy {
    /// Return the reduction function for elements of type `dtype` stored as
    /// `Self`.
    fn reduce_fn(dtype: DataType) -> ReduceFn<Self>;
}

impl ScatterBits for i32 {
    fn reduce_fn(dtype: DataType) -> ReduceFn<i32> {
        match dtype {
            DataType::Int32 => scatter_reduce_slices::<i32>,
            DataType::Float => scatter_reduce_slices_as::<i32, f32>,
            DataType::Int8 | DataType::UInt8 => panic!("dtype should have 32-bit elements"),
        }
    }
}

impl ScatterBits for i8 {
    fn reduce_fn(dtype: DataType) -> ReduceFn<i8> {
        match dtype {
            DataType::Int8 => scatter_reduce_slices::<i8>,
            DataType::UInt8 => scatter_reduce_slices_as::<i8, u8>,
            DataType::Int32 | DataType::Float => panic!("dtype should have 8-bit elements"),
        }
    }
}

/// Run a scatter operator whose data input has been converted to bits.
fn scatter_bits<X: ScatterBits>(
    pool: &BufferPool,
    data: CowTensor<X>,
    dtype: DataType,
    updates: ValueView,
    offsets: &ScatterOffsets,
    reduction: Option<ScatterReduction>,
) -> Result<Value, OpError>
where
    for<'a> TensorView<'a, X>: TryFrom<BitsView<'a>>,
    Tensor<X>: BitCastTo,
{
    let updates = updates
        .bit_cast_as(dtype)
        .map_err(|_| OpError::invalid_value("`data` and `updates` must have same type"))?;
    let output = scatter(pool, data, updates, offsets, reduction, X::reduce_fn(dtype));
    Ok(output.bit_cast_to(dtype))
}

/// Run a scatter operator, given the operator's `data` and `updates` inputs
/// and the output offsets of slices of `updates`.
fn run_scatter(
    pool: &BufferPool,
    data: ValueOrView,
    updates: ValueView,
    offsets: &ScatterOffsets,
    reduction: Option<ScatterReduction>,
) -> Result<OutputList, OpError> {
    match data {
        ValueOrView::View(data) => map_view_as_bits!(data, data, dtype, {
            scatter_bits(pool, data.as_cow(), dtype, updates, offsets, reduction)
        }),
        ValueOrView::Value(data) => map_value_as_bits!(data, data, dtype, {
            scatter_bits(pool, data.into_cow(), dtype, updates, offsets, reduction)
        }),
    }
    .into_op_result()
}

pub fn scatter_elements<
    T: Copy + PartialOrd + std::ops::Add<Output = T> + std::ops::Mul<Output = T> + IsNaN,
>(
    pool: &BufferPool,
    data: CowTensor<T>,
    indices: TensorView<i32>,
    updates: TensorView<T>,
    axis: isize,
    reduction: Option<ScatterReduction>,
) -> Result<Tensor<T>, OpError> {
    let offsets = scatter_elements_offsets(pool, data.shape(), indices, updates.shape(), axis)?;
    Ok(scatter(
        pool,
        data,
        updates,
        &offsets,
        reduction,
        scatter_reduce_slices,
    ))
}

/// Deprecated alias for [`ScatterElements`].
///
/// See https://github.com/onnx/onnx/pull/2143.
#[derive(Debug)]
pub struct Scatter {
    pub axis: isize,
}

impl Scatter {
    fn as_scatter_elements(&self) -> ScatterElements {
        ScatterElements {
            axis: self.axis,
            reduction: None,
        }
    }
}

impl Operator for Scatter {
    fn name(&self) -> &str {
        "Scatter"
    }

    fn max_inputs(&self) -> Option<usize> {
        self.as_scatter_elements().max_inputs()
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        self.as_scatter_elements().in_place_inputs()
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        self.as_scatter_elements().run(ctx)
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        self.as_scatter_elements().run_in_place(in_place, ctx)
    }

    fn output_types(&self, ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        self.as_scatter_elements().output_types(ctx)
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(&UnaryOp)
    }
}

#[derive(Debug)]
pub struct ScatterElements {
    pub axis: isize,
    pub reduction: Option<ScatterReduction>,
}

impl Operator for ScatterElements {
    fn name(&self) -> &str {
        "ScatterElements"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(3)
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        BitSet::from_indices([0])
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let inputs = ctx.inputs();
        let data = inputs.require(0)?;
        let indices = inputs.require_as(1)?;
        let updates = inputs.require(2)?;
        let offsets = scatter_elements_offsets(
            ctx.pool(),
            &data.shape(),
            indices,
            &updates.shape(),
            self.axis,
        )?;

        run_scatter(ctx.pool(), data.into(), updates, &offsets, self.reduction)
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        let inputs = ctx.inputs();
        let data = in_place.into_single();
        let indices = inputs.require_as(1)?;
        let updates = inputs.require(2)?;
        let offsets = scatter_elements_offsets(
            ctx.pool(),
            &data.shape(),
            indices,
            &updates.shape(),
            self.axis,
        )?;

        run_scatter(ctx.pool(), data.into(), updates, &offsets, self.reduction)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::CopyFromInput(0)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(&UnaryOp)
    }
}

pub fn scatter_nd<
    T: Copy + PartialOrd + std::ops::Add<Output = T> + std::ops::Mul<Output = T> + IsNaN,
>(
    pool: &BufferPool,
    data: CowTensor<T>,
    indices: TensorView<i32>,
    updates: TensorView<T>,
    reduction: Option<ScatterReduction>,
) -> Result<Tensor<T>, OpError> {
    let offsets = scatter_nd_offsets(pool, data.shape(), indices, updates.shape())?;
    Ok(scatter(
        pool,
        data,
        updates,
        &offsets,
        reduction,
        scatter_reduce_slices,
    ))
}

#[derive(Debug)]
pub struct ScatterND {
    pub reduction: Option<ScatterReduction>,
}

impl Operator for ScatterND {
    fn name(&self) -> &str {
        "ScatterND"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(3)
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        BitSet::from_indices([0])
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let inputs = ctx.inputs();
        let data = inputs.require(0)?;
        let indices = inputs.require_as(1)?;
        let updates = inputs.require(2)?;
        let offsets = scatter_nd_offsets(ctx.pool(), &data.shape(), indices, &updates.shape())?;

        run_scatter(ctx.pool(), data.into(), updates, &offsets, self.reduction)
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        let inputs = ctx.inputs();
        let data = in_place.into_single();
        let indices = inputs.require_as(1)?;
        let updates = inputs.require(2)?;
        let offsets = scatter_nd_offsets(ctx.pool(), &data.shape(), indices, &updates.shape())?;

        run_scatter(ctx.pool(), data.into(), updates, &offsets, self.reduction)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::CopyFromInput(0)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(&UnaryOp)
    }
}

#[cfg(test)]
mod tests {
    use rten_tensor::Tensor;
    use rten_tensor::prelude::*;
    use rten_testing::TestCases;

    use crate::buffer_pool::BufferPool;
    use crate::operator::{OpError, OperatorExt};
    use crate::ops::{ScatterElements, ScatterND, ScatterReduction, scatter_elements, scatter_nd};
    use crate::value::Value;

    #[test]
    fn test_scatter_elements() {
        #[derive(Debug)]
        struct Case {
            data: Tensor,
            indices: Tensor<i32>,
            updates: Tensor,
            axis: isize,
            expected: Result<Tensor, OpError>,
        }

        let cases = [
            // Example #1 from ONNX spec
            Case {
                data: Tensor::zeros(&[3, 3]),
                indices: Tensor::from([[1, 0, 2], [0, 2, 1]]),
                updates: Tensor::from([[1., 1.1, 1.2], [2., 2.1, 2.2]]),
                axis: 0,
                expected: Ok(Tensor::from([[2., 1.1, 0.], [1., 0., 2.2], [0., 2.1, 1.2]])),
            },
            // Example #2 from ONNX spec
            Case {
                data: Tensor::from([[1., 2., 3., 4., 5.]]),
                indices: Tensor::from([[1, 3]]),
                updates: Tensor::from([[1.1, 2.1]]),
                axis: 1,
                expected: Ok(Tensor::from([[1., 1.1, 3., 2.1, 5.]])),
            },
            // Invalid index
            Case {
                data: Tensor::from([1., 2., 3.]),
                indices: Tensor::from([4]),
                updates: Tensor::from([1.]),
                axis: 0,
                expected: Err(OpError::invalid_value(
                    "Index 4 is out of range. Must be in [-3, 3)",
                )),
            },
            // Rank mismatch
            Case {
                data: Tensor::from([1., 2., 3.]),
                indices: Tensor::from([[4]]),
                updates: Tensor::from([[1.]]),
                axis: 0,
                expected: Err(OpError::invalid_value(
                    "`data` and `indices` must have same rank",
                )),
            },
            // `indices` smaller than `data` in non-axis dims
            Case {
                data: Tensor::zeros(&[2, 2, 2]),
                indices: Tensor::from([[[0, 1]], [[0, 1]]]),
                updates: Tensor::from([[[1., 2.]], [[3., 4.]]]),
                axis: 2,
                expected: Ok(Tensor::from([[[1., 2.], [0., 0.]], [[3., 4.], [0., 0.]]])),
            },
            // `indices` larger than `data` in non-axis dims
            Case {
                data: Tensor::zeros(&[2, 2]),
                indices: Tensor::from([[0], [0], [0]]),
                updates: Tensor::from([[1.], [1.], [1.]]),
                axis: 1,
                expected: Err(OpError::incompatible_input_shapes(
                    "`indices` size must be <= `data` size in non-axis dimensions",
                )),
            },
            // `indices` and `updates` shape mismatch
            Case {
                data: Tensor::from([1., 2., 3.]),
                indices: Tensor::from([4]),
                updates: Tensor::from([1., 2.]),
                axis: 0,
                expected: Err(OpError::invalid_value(
                    "`indices` and `updates` must have same shape",
                )),
            },
        ];

        cases.test_each(|case| {
            let pool = BufferPool::new();
            let result = scatter_elements(
                &pool,
                case.data.as_cow(),
                case.indices.view(),
                case.updates.view(),
                case.axis,
                None,
            );
            assert_eq!(result, case.expected);
        });
    }

    #[test]
    fn test_scatter_elements_reduction() {
        let pool = BufferPool::new();

        let data = Tensor::from([1, 2, 3, 4]);
        let indices = Tensor::from([1, 3]);
        let updates = Tensor::from([2, 2]);

        let scatter = |reduction: Option<ScatterReduction>| {
            scatter_elements(
                &pool,
                data.as_cow(),
                indices.view(),
                updates.view(),
                0, /* axis */
                reduction,
            )
            .unwrap()
        };

        let result = scatter(Some(ScatterReduction::Add));
        assert_eq!(result, Tensor::from([1, 4, 3, 6]));

        let result = scatter(Some(ScatterReduction::Mul));
        assert_eq!(result, Tensor::from([1, 4, 3, 8]));

        let result = scatter(Some(ScatterReduction::Min));
        assert_eq!(result, Tensor::from([1, 2, 3, 2]));

        let result = scatter(Some(ScatterReduction::Max));
        assert_eq!(result, Tensor::from([1, 2, 3, 4]));
    }

    #[test]
    fn test_scatter_elements_lower_rank_updates() {
        // `indices` is smaller than `data` in a dimension other than `axis`.
        let data = Tensor::<i32>::zeros(&[2, 3, 2]);
        let indices = Tensor::from([[[1, 0], [0, 1]], [[1, 1], [0, 0]]]);
        let updates = Tensor::from([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]);

        let pool = BufferPool::new();
        let result = scatter_elements(
            &pool,
            data.as_cow(),
            indices.view(),
            updates.view(),
            2, /* axis */
            None,
        )
        .unwrap();

        assert_eq!(
            result,
            Tensor::from([[[2, 1], [3, 4], [0, 0]], [[0, 6], [8, 0], [0, 0]]])
        );

        let indices = Tensor::from([[[2], [0]], [[1], [1]]]);
        let updates = Tensor::from([[[1], [2]], [[3], [4]]]);
        let result = scatter_elements(
            &pool,
            data.as_cow(),
            indices.view(),
            updates.view(),
            1, /* axis */
            Some(ScatterReduction::Add),
        )
        .unwrap();
        assert_eq!(
            result,
            Tensor::from([[[2, 0], [0, 0], [1, 0]], [[0, 0], [7, 0], [0, 0]]])
        );
    }

    // Test scatter operators with each data type, in and out of place.
    #[test]
    fn test_scatter_ops_dtypes() {
        #[derive(Debug)]
        struct Case {
            data: Value,
            updates: Value,
            reduction: Option<ScatterReduction>,
            expected: Value,
        }

        let cases = [
            Case {
                data: Tensor::from([1., 2., 3.]).into(),
                updates: Tensor::from([4., 5.]).into(),
                reduction: None,
                expected: Tensor::from([1., 5., 4.]).into(),
            },
            Case {
                data: Tensor::from([1., 2., 3.]).into(),
                updates: Tensor::from([4., 5.]).into(),
                reduction: Some(ScatterReduction::Add),
                expected: Tensor::from([1., 7., 7.]).into(),
            },
            Case {
                data: Tensor::from([1, 2, 3]).into(),
                updates: Tensor::from([4, 5]).into(),
                reduction: Some(ScatterReduction::Mul),
                expected: Tensor::from([1, 10, 12]).into(),
            },
            Case {
                data: Tensor::from([1i8, 2, 3]).into(),
                updates: Tensor::from([-4i8, -5]).into(),
                reduction: Some(ScatterReduction::Min),
                expected: Tensor::from([1i8, -5, -4]).into(),
            },
            Case {
                data: Tensor::from([1u8, 2, 3]).into(),
                updates: Tensor::from([200u8, 0]).into(),
                reduction: Some(ScatterReduction::Max),
                expected: Tensor::from([1u8, 2, 200]).into(),
            },
        ];

        cases.test_each(|case| {
            let indices = Tensor::from([2, 1]);
            let nd_indices = Tensor::from([[2], [1]]);

            let elements_op = ScatterElements {
                axis: 0,
                reduction: case.reduction,
            };
            let result: Value = elements_op
                .run_simple((case.data.as_view(), indices.view(), case.updates.as_view()))
                .unwrap();
            assert_eq!(result, case.expected);
            let result: Value = elements_op
                .run_simple_in_place(
                    case.data.clone(),
                    (case.data.as_view(), indices.view(), case.updates.as_view()),
                )
                .unwrap();
            assert_eq!(result, case.expected);

            let nd_op = ScatterND {
                reduction: case.reduction,
            };
            let result: Value = nd_op
                .run_simple((
                    case.data.as_view(),
                    nd_indices.view(),
                    case.updates.as_view(),
                ))
                .unwrap();
            assert_eq!(result, case.expected);
            let result: Value = nd_op
                .run_simple_in_place(
                    case.data.clone(),
                    (
                        case.data.as_view(),
                        nd_indices.view(),
                        case.updates.as_view(),
                    ),
                )
                .unwrap();
            assert_eq!(result, case.expected);
        });
    }

    #[test]
    fn test_scatter_ops_type_mismatch() {
        // Use types with the same element width.
        let data = Tensor::from([1., 2., 3.]);
        let updates = Tensor::from([4, 5]);
        let expected = || OpError::invalid_value("`data` and `updates` must have same type");

        let op = ScatterElements {
            axis: 0,
            reduction: None,
        };
        let result: Result<Value, _> =
            op.run_simple((data.view(), Tensor::from([2, 1]).view(), updates.view()));
        assert_eq!(result.err(), Some(expected()));

        let op = ScatterND { reduction: None };
        let result: Result<Value, _> =
            op.run_simple((data.view(), Tensor::from([[2], [1]]).view(), updates.view()));
        assert_eq!(result.err(), Some(expected()));
    }

    #[test]
    fn test_scatter_nd() {
        #[derive(Debug)]
        struct Case {
            data: Tensor<i32>,
            indices: Tensor<i32>,
            updates: Tensor<i32>,
            expected: Tensor<i32>,
        }

        let cases = [
            // Example 1 from ONNX spec.
            Case {
                data: [1, 2, 3, 4, 5, 6, 7, 8].into(),
                indices: Tensor::from_data(&[4, 1], vec![4, 3, 1, 7]),
                updates: [9, 10, 11, 12].into(),
                expected: [1, 11, 3, 10, 9, 6, 7, 12].into(),
            },
            // Example 2 from ONNX spec.
            Case {
                data: [
                    [[1, 2, 3, 4], [5, 6, 7, 8], [8, 7, 6, 5], [4, 3, 2, 1]],
                    [[1, 2, 3, 4], [5, 6, 7, 8], [8, 7, 6, 5], [4, 3, 2, 1]],
                    [[8, 7, 6, 5], [4, 3, 2, 1], [1, 2, 3, 4], [5, 6, 7, 8]],
                    [[8, 7, 6, 5], [4, 3, 2, 1], [1, 2, 3, 4], [5, 6, 7, 8]],
                ]
                .into(),
                indices: [[0], [2]].into(),
                updates: [
                    [[5, 5, 5, 5], [6, 6, 6, 6], [7, 7, 7, 7], [8, 8, 8, 8]],
                    [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]],
                ]
                .into(),
                expected: [
                    [[5, 5, 5, 5], [6, 6, 6, 6], [7, 7, 7, 7], [8, 8, 8, 8]],
                    [[1, 2, 3, 4], [5, 6, 7, 8], [8, 7, 6, 5], [4, 3, 2, 1]],
                    [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]],
                    [[8, 7, 6, 5], [4, 3, 2, 1], [1, 2, 3, 4], [5, 6, 7, 8]],
                ]
                .into(),
            },
            // Test for issue when `updates` has a lower rank than `indices`.
            Case {
                data: [[1, 2], [3, 4]].into(),
                indices: [[0, 0], [0, 1]].into(),
                updates: [5, 6].into(),
                expected: [[5, 6], [3, 4]].into(),
            },
            // Empty update slices
            Case {
                data: Tensor::zeros(&[3, 0]),
                indices: [[0]].into(),
                updates: Tensor::zeros(&[1, 0]),
                expected: Tensor::zeros(&[3, 0]),
            },
            // Empty index tuples. Each update slice replaces all of `data`.
            Case {
                data: [1, 2, 3].into(),
                indices: Tensor::zeros(&[1, 0]),
                updates: [[4, 5, 6]].into(),
                expected: [4, 5, 6].into(),
            },
        ];

        cases.test_each(|case| {
            let pool = BufferPool::new();
            let result = scatter_nd(
                &pool,
                case.data.as_cow(),
                case.indices.view(),
                case.updates.view(),
                None,
            )
            .unwrap();
            assert_eq!(result, case.expected);
        })
    }

    #[test]
    fn test_scatter_nd_reduce() {
        #[derive(Debug)]
        struct Case {
            data: Tensor<f32>,
            indices: Tensor<i32>,
            updates: Tensor<f32>,
            expected: Tensor<f32>,
            reduction: ScatterReduction,
        }

        let cases = [
            Case {
                data: Tensor::arange(1., 5., None),
                indices: Tensor::from_data(&[4, 1], vec![0, 1, 2, 3]),
                updates: [1., 2., 3., 4.].into(),
                expected: [2., 4., 6., 8.].into(),
                reduction: ScatterReduction::Add,
            },
            Case {
                data: Tensor::arange(1., 5., None),
                indices: Tensor::from_data(&[4, 1], vec![0, 1, 2, 3]),
                updates: [1., 2., 3., 4.].into(),
                expected: [1., 4., 9., 16.].into(),
                reduction: ScatterReduction::Mul,
            },
            Case {
                data: Tensor::arange(1., 5., None),
                indices: Tensor::from_data(&[4, 1], vec![0, 1, 2, 3]),
                updates: [1., -2., 3., -4.].into(),
                expected: [1., -2., 3., -4.].into(),
                reduction: ScatterReduction::Min,
            },
            Case {
                data: Tensor::arange(1., 5., None),
                indices: Tensor::from_data(&[4, 1], vec![0, 1, 2, 3]),
                updates: [1., -2., 3., -4.].into(),
                expected: [1., 2., 3., 4.].into(),
                reduction: ScatterReduction::Max,
            },
        ];

        cases.test_each(|case| {
            let pool = BufferPool::new();
            let result = scatter_nd(
                &pool,
                case.data.as_cow(),
                case.indices.view(),
                case.updates.view(),
                Some(case.reduction),
            )
            .unwrap();
            assert_eq!(result, case.expected);
        })
    }

    #[test]
    fn test_scatter_nd_invalid() {
        #[derive(Debug)]
        struct Case {
            data: Tensor<f32>,
            indices: Tensor<i32>,
            updates: Tensor<f32>,
            expected: OpError,
        }

        let cases = [
            Case {
                data: (5.).into(),
                indices: [0].into(),
                updates: [0.].into(),
                expected: OpError::invalid_value("`data` and `indices` must have rank >= 1"),
            },
            Case {
                data: Tensor::from([0.]),
                indices: Tensor::from(0),
                updates: [0.].into(),
                expected: OpError::invalid_value("`data` and `indices` must have rank >= 1"),
            },
            Case {
                data: Tensor::arange(1., 5., None),
                indices: [[0], [1], [2], [3]].into(),
                updates: [[1., 2., 3., 4.]].into(),
                expected: OpError::invalid_value("`updates` does not have expected rank"),
            },
            Case {
                data: Tensor::arange(1., 5., None),
                indices: [[0], [1], [2], [3]].into(),
                updates: [1., 2., 3., 4., 5.].into(),
                expected: OpError::invalid_value("`updates` does not have expected shape"),
            },
            Case {
                data: Tensor::arange(1., 5., None),
                indices: [[0], [1], [2], [4]].into(),
                updates: [1., 2., 3., 4.].into(),
                expected: OpError::invalid_value("Index 4 is out of range. Must be in [-4, 4)"),
            },
            Case {
                data: Tensor::arange(1., 5., None),
                indices: [[0, 0]].into(),
                updates: Tensor::from(0.),
                expected: OpError::incompatible_input_shapes(
                    "last dimension of `indices` must be <= rank of `data`",
                ),
            },
        ];

        cases.test_each(|case| {
            let pool = BufferPool::new();
            let result = scatter_nd(
                &pool,
                case.data.as_cow(),
                case.indices.view(),
                case.updates.view(),
                None,
            );
            assert_eq!(result.as_ref(), Err(&case.expected));
        })
    }
}
