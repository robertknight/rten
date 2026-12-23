use rten_shape_inference::ops as shape_ops;
use rten_tensor::errors::DimensionError;
use rten_tensor::prelude::*;
use rten_tensor::{NdTensor, NdTensorView, Tensor, TensorView};

use crate::buffer_pool::BufferPool;
use crate::infer_shapes::{InferShapes, UnaryOp, impl_infer_shapes};
use crate::operator::{
    IntoOpResult, OpError, OpRunContext, Operator, OutputList, OutputType, OutputTypeList,
    OutputTypesContext, static_dims,
};
use crate::ops::{map_value_view, map_view_as_bits, resolve_axis, resolve_index};
use crate::value::{BitCastTo, DataType, Scalar, ScalarBits, ValueType, ValueView};

#[derive(Debug, PartialEq)]
pub struct ConstantOfShape {
    pub value: Scalar,
}

impl Operator for ConstantOfShape {
    fn name(&self) -> &str {
        "ConstantOfShape"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(1)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let pool = ctx.pool();
        let shape: NdTensorView<i32, 1> = ctx.inputs().require_as(0)?;

        let shape: Vec<usize> = shape
            .iter()
            .map(|el| (*el).try_into())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| OpError::invalid_value("Invalid shape"))?;

        let dtype = self.value.dtype();
        match self.value.to_bits() {
            ScalarBits::X32(value) => Tensor::full_in(pool, &shape, value).bit_cast_to(dtype),
            ScalarBits::X8(value) => Tensor::full_in(pool, &shape, value).bit_cast_to(dtype),
        }
        .into_op_result()
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(self)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::Fixed(ValueType::Tensor(self.value.dtype()))].into())
    }
}

impl_infer_shapes!(
    ConstantOfShape,
    op,
    shape_ops::ConstantOfShape {
        value: match op.value {
            Scalar::Int32(val) => Some(val),
            Scalar::Int8(val) => Some(val.into()),
            Scalar::UInt8(val) => Some(val.into()),
            Scalar::Float(_) => None,
        },
    }
);

pub fn onehot<T: Copy + Default + PartialEq>(
    pool: &BufferPool,
    indices: TensorView<i32>,
    onehot_axis: isize,
    depth: usize,
    on_value: T,
    off_value: T,
) -> Result<Tensor<T>, OpError> {
    let onehot_axis = resolve_axis(indices.ndim() + 1, onehot_axis)?;

    let mut out_shape = Vec::with_capacity(indices.ndim() + 1);
    out_shape.extend_from_slice(indices.shape());
    out_shape.insert(onehot_axis, depth);

    let mut output = if off_value == T::default() {
        // For the common case of the "off" value being zero, use `zeros_in`
        // which can use optimized methods for zeroing buffers.
        Tensor::zeros_in(pool, &out_shape)
    } else {
        Tensor::full_in(pool, &out_shape, off_value)
    };

    output
        .lanes_mut(onehot_axis)
        .zip(indices.iter())
        .for_each(|(mut lane, index)| {
            if let Some(index) = resolve_index(depth, *index as isize) {
                *lane.nth(index).unwrap() = on_value;
            };
        });

    Ok(output)
}

/// Extract OneHot off/on values from a vector of `[off_value, on_value]`.
fn extract_off_on_values<T: Copy>(values: NdTensorView<T, 1>) -> Result<(T, T), OpError> {
    if values.len() == 2 {
        Ok((values[0], values[1]))
    } else {
        Err(OpError::invalid_value("Expected size-2 vector"))
    }
}

#[derive(Debug)]
pub struct OneHot {
    pub axis: isize,
}

impl Operator for OneHot {
    fn name(&self) -> &str {
        "OneHot"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(3)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let inputs = ctx.inputs();
        let indices = inputs.require_as(0)?;
        let depth: TensorView<i32> = inputs.require_as(1)?;
        let depth = depth
            .item()
            .and_then(|&val| if val > 0 { Some(val as usize) } else { None })
            .ok_or(OpError::invalid_value("`depth` must be a positive scalar"))?;
        let values = inputs.require(2)?;

        map_view_as_bits!(values, values, dtype, {
            let values = static_dims!(values, 1)?;
            let (off_value, on_value) = extract_off_on_values(values)?;
            onehot(ctx.pool(), indices, self.axis, depth, on_value, off_value)
                .map(|out| out.bit_cast_to(dtype))
        })
        .into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::CopyFromInput(2)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(self)
    }
}

impl_infer_shapes!(
    OneHot,
    op,
    shape_ops::OneHot {
        axis: op.axis as i32,
    }
);

/// Errors when computing the length of an arithmetic sequence.
#[derive(Debug, PartialEq)]
pub enum ArithmeticSeqError {
    /// The spacing between elements is zero.
    ZeroDelta,
    /// The sequence length is infinite or NaN.
    NonFiniteLength,
}

/// Generate arithmetic sequences of a type.
pub trait ArithmeticSeq: Copy {
    /// Return the number of elements in an arithmetic sequence from `start`
    /// to `limit` with a spacing of `delta`.
    fn seq_len(start: Self, limit: Self, delta: Self) -> Result<usize, ArithmeticSeqError>;

    /// Return the nth item in the sequence, computed as `start + delta * idx`.
    /// For integer types this is computed using wrapping arithmetic.
    fn nth(start: Self, delta: Self, idx: usize) -> Self;
}

impl ArithmeticSeq for i32 {
    fn seq_len(start: i32, limit: i32, delta: i32) -> Result<usize, ArithmeticSeqError> {
        if delta == 0 {
            return Err(ArithmeticSeqError::ZeroDelta);
        }
        // Use i64 to avoid overflow when computing `limit - start`.
        let diff = limit as i64 - start as i64;
        let delta = delta as i64;
        let round_up = diff % delta != 0 && (diff > 0) == (delta > 0);
        let len = diff / delta + round_up as i64;
        Ok(len.max(0) as usize)
    }

    fn nth(start: i32, delta: i32, idx: usize) -> i32 {
        start.wrapping_add(delta.wrapping_mul(idx as i32))
    }
}

impl ArithmeticSeq for f32 {
    fn seq_len(start: f32, limit: f32, delta: f32) -> Result<usize, ArithmeticSeqError> {
        if delta == 0. {
            return Err(ArithmeticSeqError::ZeroDelta);
        }
        // Compute the length in f64 to match the ONNX reference implementation.
        let len = ((limit as f64 - start as f64) / delta as f64).ceil();
        if !len.is_finite() {
            return Err(ArithmeticSeqError::NonFiniteLength);
        }
        Ok(len.max(0.) as usize)
    }

    fn nth(start: f32, delta: f32, idx: usize) -> f32 {
        // Compute in f64 so the result is correctly rounded.
        (start as f64 + delta as f64 * idx as f64) as f32
    }
}

pub fn range<T: ArithmeticSeq>(
    pool: &BufferPool,
    start: T,
    limit: T,
    delta: T,
) -> Result<Tensor<T>, OpError> {
    let len = T::seq_len(start, limit, delta).map_err(|err| match err {
        ArithmeticSeqError::ZeroDelta => OpError::invalid_value("delta must be non-zero"),
        ArithmeticSeqError::NonFiniteLength => OpError::invalid_value("Range length is not finite"),
    })?;

    // Cap output tensor dimension to avoid a panic if `len` is a very large
    // value. Tensors of indices in this project use `i32` values, so there is
    // no point in allowing larger dimensions.
    if len > i32::MAX as usize {
        return Err(OpError::invalid_value("Range length exceeds i32::MAX"));
    }

    let mut output = pool.alloc(len);
    output.extend((0..len).map(|i| T::nth(start, delta, i)));
    Ok(output.into())
}

#[derive(Debug)]
pub struct Range {}

impl Operator for Range {
    fn name(&self) -> &str {
        "Range"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(3)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let inputs = ctx.inputs();
        let start = inputs.require(0)?;
        let limit = inputs.require(1)?;
        let delta = inputs.require(2)?;

        map_value_view!(start, start, [FloatTensor, Int32Tensor], {
            let start = start
                .item()
                .copied()
                .ok_or(OpError::invalid_value("`start` must be a scalar"))?;
            let limit = limit.try_into()?;
            let delta = delta.try_into()?;
            range(ctx.pool(), start, limit, delta).into_op_result()
        })
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::CopyFromInput(0)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(&shape_ops::Range)
    }
}

pub fn eye_like<T: Copy + Default>(
    pool: &BufferPool,
    shape: [usize; 2],
    k: i32,
    one: T,
) -> NdTensor<T, 2> {
    let mut output = NdTensor::zeros_in(pool, shape);
    if output.is_empty() {
        return output;
    }

    for y in 0..shape[0] {
        let x = y as i32 + k;
        if x < 0 || x >= shape[1] as i32 {
            continue;
        }
        output[[y, x as usize]] = one;
    }

    output
}

#[derive(Debug)]
pub struct EyeLike {
    pub dtype: Option<DataType>,
    pub k: i32,
}

impl Operator for EyeLike {
    fn name(&self) -> &str {
        "EyeLike"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(1)
    }

    fn uses_only_shape(&self) -> bool {
        true
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let input = ctx.inputs().require(0)?;
        let ValueType::Tensor(input_dtype) = input.dtype() else {
            return Err(OpError::invalid_value("expected input to be a tensor"));
        };
        let dtype = self.dtype.unwrap_or(input_dtype);

        let shape: [usize; 2] = input.shape().as_ref().try_into().map_err(|_| {
            OpError::from(DimensionError {
                actual: input.ndim(),
                expected: 2,
            })
            .with_input_index(0)
        })?;

        let one = match dtype {
            DataType::Float => Scalar::Float(1.),
            DataType::Int32 => Scalar::Int32(1),
            DataType::Int8 => Scalar::Int8(1),
            DataType::UInt8 => Scalar::UInt8(1),
        };

        match one.to_bits() {
            ScalarBits::X32(one) => eye_like(ctx.pool(), shape, self.k, one)
                .into_dyn()
                .bit_cast_to(dtype),
            ScalarBits::X8(one) => eye_like(ctx.pool(), shape, self.k, one)
                .into_dyn()
                .bit_cast_to(dtype),
        }
        .into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some(
            [if let Some(dtype) = self.dtype {
                OutputType::Fixed(ValueType::Tensor(dtype))
            } else {
                OutputType::CopyFromInput(0)
            }]
            .into(),
        )
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(&UnaryOp)
    }
}

#[cfg(test)]
mod tests {
    use rten_tensor::prelude::*;
    use rten_tensor::{NdTensor, Tensor};
    use rten_testing::TestCases;

    use crate::buffer_pool::BufferPool;
    use crate::operator::{OpError, OperatorExt};
    use crate::ops::{ConstantOfShape, EyeLike, OneHot, range};
    use crate::value::{DataType, Scalar, Value};

    #[test]
    fn test_constant_of_shape() {
        let op = ConstantOfShape {
            value: Scalar::Int32(42),
        };
        let shape = Tensor::from([1, 5, 10]);
        let result: Tensor<i32> = op.run_simple(&shape).unwrap();

        assert_eq!(result.shape(), &[1, 5, 10]);
        assert_eq!(result.to_vec(), vec![42; result.shape().iter().product()]);

        let shape = Tensor::from([1, -1]);
        let result: Result<Tensor<i32>, OpError> = op.run_simple(&shape);
        assert_eq!(
            result.err().unwrap(),
            OpError::invalid_value("Invalid shape")
        );
    }

    #[test]
    fn test_constant_of_shape_dtypes() {
        #[derive(Debug)]
        struct Case {
            value: Scalar,
            expected: Value,
        }

        let cases = [
            Case {
                value: Scalar::Float(-1.5),
                expected: Tensor::from([-1.5, -1.5]).into(),
            },
            Case {
                value: Scalar::Int32(-3),
                expected: Tensor::from([-3, -3]).into(),
            },
            Case {
                value: Scalar::Int8(-4),
                expected: Tensor::from([-4i8, -4]).into(),
            },
            Case {
                value: Scalar::UInt8(200),
                expected: Tensor::from([200u8, 200]).into(),
            },
        ];

        cases.test_each(|case| {
            let op = ConstantOfShape { value: case.value };
            let shape = Tensor::from([2]);
            let result: Value = op.run_simple(&shape).unwrap();
            assert_eq!(result, case.expected);
        })
    }

    #[test]
    fn test_eye_like() {
        #[derive(Debug)]
        struct Case {
            input: Value,
            k: i32,
            dtype: Option<DataType>,
            expected: Value,
        }

        let cases = [
            // Empty
            Case {
                input: NdTensor::<i32, 2>::zeros([0, 0]).into(),
                k: 0,
                dtype: None,
                expected: NdTensor::<i32, 2>::zeros([0, 0]).into(),
            },
            // k = 0
            Case {
                input: NdTensor::from([[1., 2.], [3., 4.]]).into(),
                k: 0,
                dtype: None,
                expected: NdTensor::from([[1., 0.], [0., 1.]]).into(),
            },
            // dtype specified
            Case {
                input: NdTensor::from([[1., 2.], [3., 4.]]).into(),
                k: 0,
                dtype: Some(DataType::Int32),
                expected: NdTensor::from([[1i32, 0], [0, 1]]).into(),
            },
            Case {
                input: NdTensor::from([[1., 2.], [3., 4.]]).into(),
                k: 0,
                dtype: Some(DataType::Int8),
                expected: NdTensor::from([[1i8, 0], [0, 1]]).into(),
            },
            // 8-bit input
            Case {
                input: NdTensor::<u8, 2>::zeros([2, 2]).into(),
                k: 0,
                dtype: None,
                expected: NdTensor::from([[1u8, 0], [0, 1]]).into(),
            },
            // k < 0
            Case {
                input: NdTensor::<f32, 2>::zeros([5, 4]).into(),
                k: -1,
                dtype: None,
                expected: NdTensor::from([
                    [0., 0., 0., 0.],
                    [1., 0., 0., 0.],
                    [0., 1., 0., 0.],
                    [0., 0., 1., 0.],
                    [0., 0., 0., 1.],
                ])
                .into(),
            },
            // k > 0
            Case {
                input: NdTensor::<f32, 2>::zeros([5, 4]).into(),
                k: 1,
                dtype: None,
                expected: NdTensor::from([
                    [0., 1., 0., 0.],
                    [0., 0., 1., 0.],
                    [0., 0., 0., 1.],
                    [0., 0., 0., 0.],
                    [0., 0., 0., 0.],
                ])
                .into(),
            },
        ];

        cases.test_each(|case| {
            let result: Value = EyeLike {
                k: case.k,
                dtype: case.dtype,
            }
            .run_simple(case.input.as_view())
            .unwrap();
            assert_eq!(result, case.expected);
        });
    }

    #[test]
    fn test_onehot() {
        #[derive(Debug)]
        struct Case {
            classes: Tensor<i32>,
            axis: isize,
            depth: i32,
            on_value: f32,
            off_value: f32,
            expected: Result<Tensor<f32>, OpError>,
        }

        let cases = [
            // Common case of converting class labels to a float one-hot tensor
            // with values of 0/1.
            Case {
                classes: [0, 1, 2, 3, 4].into(),
                axis: -1,
                depth: 5,
                on_value: 1.,
                off_value: 0.,
                expected: Ok([
                    [1., 0., 0., 0., 0.],
                    [0., 1., 0., 0., 0.],
                    [0., 0., 1., 0., 0.],
                    [0., 0., 0., 1., 0.],
                    [0., 0., 0., 0., 1.],
                ]
                .into()),
            },
            // Non-standard on/off values.
            Case {
                classes: [0, 1].into(),
                axis: -1,
                depth: 2,
                on_value: 2.,
                off_value: -3.,
                expected: Ok([[2., -3.], [-3., 2.]].into()),
            },
            // Add classes as first axis.
            Case {
                classes: [0, 1].into(),
                axis: 0,
                depth: 2,
                on_value: 1.,
                off_value: 0.,
                expected: Ok(Tensor::from([[1., 0.], [0., 1.]]).transposed().to_tensor()),
            },
            // Invalid class index for depth.
            Case {
                classes: [0, 2].into(),
                axis: -1,
                depth: 2,
                on_value: 1.,
                off_value: 0.,
                expected: Ok([
                    [1., 0.],
                    [0., 0.], // All "off" because class is out of range.
                ]
                .into()),
            },
            // Invalid axis
            Case {
                classes: [0, 1].into(),
                axis: 2,
                depth: 2,
                on_value: 1.,
                off_value: 0.,
                expected: Err(OpError::invalid_value(
                    "Axis 2 is out of range. Must be in [-2, 2)",
                )),
            },
        ];

        cases.test_each(|case| {
            let op = OneHot { axis: case.axis };
            let depth = Tensor::from(case.depth);
            let values = Tensor::from([case.off_value, case.on_value]);
            let result: Result<Tensor<f32>, _> =
                op.run_simple((case.classes.view(), depth.view(), values.view()));
            assert_eq!(result, case.expected);
        })
    }

    #[test]
    fn test_onehot_dtypes() {
        #[derive(Debug)]
        struct Case {
            values: Value,
            expected: Value,
        }

        let cases = [
            Case {
                values: Tensor::from([0., 1.]).into(),
                expected: Tensor::from([[1., 0.], [0., 1.]]).into(),
            },
            Case {
                values: Tensor::from([0, 1]).into(),
                expected: Tensor::from([[1, 0], [0, 1]]).into(),
            },
            Case {
                values: Tensor::from([0i8, -1]).into(),
                expected: Tensor::from([[-1i8, 0], [0, -1]]).into(),
            },
            Case {
                values: Tensor::from([0u8, 255]).into(),
                expected: Tensor::from([[255u8, 0], [0, 255]]).into(),
            },
        ];

        cases.test_each(|case| {
            let op = OneHot { axis: -1 };
            let classes = Tensor::from([0, 1]);
            let depth = Tensor::from(2);
            let result: Value = op
                .run_simple((classes.view(), depth.view(), case.values.as_view()))
                .unwrap();
            assert_eq!(result, case.expected);
        })
    }

    #[test]
    fn test_range() {
        let pool = BufferPool::new();

        // Int range from zero
        let r = range(&pool, 0, 5, 1).unwrap();
        assert_eq!(r.to_vec(), vec![0, 1, 2, 3, 4]);

        // Float range from zero
        let r = range(&pool, 0., 5., 1.).unwrap();
        assert_eq!(r.to_vec(), vec![0., 1., 2., 3., 4.]);

        // Int range from negative value with step > 1
        let r = range(&pool, -5, 5, 2).unwrap();
        assert_eq!(r.to_vec(), vec![-5, -3, -1, 1, 3]);

        // Float range from negative value with step > 1
        let r = range(&pool, -5., 5., 2.).unwrap();
        assert_eq!(r.to_vec(), vec![-5., -3., -1., 1., 3.]);

        // Negative step
        let r = range(&pool, 10, 4, -2).unwrap();
        assert_eq!(r.to_vec(), vec![10, 8, 6]);

        // Range where `limit - start` is not a multiple of `delta`
        let r = range(&pool, 3, 10, 3).unwrap();
        assert_eq!(r.to_vec(), vec![3, 6, 9]);
        let r = range(&pool, 10, 5, -2).unwrap();
        assert_eq!(r.to_vec(), vec![10, 8, 6]);
        let r = range(&pool, 0., 1., 0.3).unwrap();
        assert_eq!(r.to_vec(), vec![0., 0.3, 0.6, 0.90000004]);

        // Float range where `(limit - start) / delta` is an integer in f32
        // but slightly above it in f64.
        let r = range(&pool, 0., 0.3, 0.1).unwrap();
        assert_eq!(r.len(), 4);
        let r = range(&pool, 0.3, 0., -0.1).unwrap();
        assert_eq!(r.len(), 4);

        // Empty ranges
        let r = range(&pool, 5, 0, 1).unwrap();
        assert!(r.is_empty());
        let r = range(&pool, 0, 5, -1).unwrap();
        assert!(r.is_empty());
        let r = range(&pool, 5., 0., 1.).unwrap();
        assert!(r.is_empty());

        // Ranges where `limit - start` or intermediate values overflow i32
        let r = range(&pool, i32::MIN, i32::MAX, 1 << 30).unwrap();
        assert_eq!(r.to_vec(), vec![i32::MIN, -(1 << 30), 0, 1 << 30]);
        let r = range(&pool, i32::MAX, i32::MIN, i32::MIN).unwrap();
        assert_eq!(r.to_vec(), vec![i32::MAX, -1]);
    }

    #[test]
    fn test_range_invalid_inputs() {
        let pool = BufferPool::new();
        let r = range(&pool, 0, 5, 0);
        assert_eq!(
            r.err(),
            Some(OpError::invalid_value("delta must be non-zero"))
        );
        let r = range(&pool, 0., 5., 0.);
        assert_eq!(
            r.err(),
            Some(OpError::invalid_value("delta must be non-zero"))
        );
        for limit in [f32::INFINITY, f32::NAN] {
            let r = range(&pool, 0., limit, 1.);
            assert_eq!(
                r.err(),
                Some(OpError::invalid_value("Range length is not finite"))
            );
        }

        // Finite lengths that are too large to allocate.
        let r = range(&pool, 0., 1e30, 1.);
        assert_eq!(
            r.err(),
            Some(OpError::invalid_value("Range length exceeds i32::MAX"))
        );
        let r = range(&pool, i32::MIN, i32::MAX, 1);
        assert_eq!(
            r.err(),
            Some(OpError::invalid_value("Range length exceeds i32::MAX"))
        );
    }
}
