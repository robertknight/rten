use std::borrow::Cow;

use rten_base::bit_set::BitSet;
use rten_base::byte_cast::{FromByteArray, cast_slice};
use rten_base::num;

use rten_tensor::Tensor;
use rten_tensor::prelude::*;

use crate::buffer_pool::{AutoReturn, BufferPool};
use crate::infer_shapes::{
    InferShapes, InferShapesContext, InferShapesError, SymTensor, SymbolGen, UnaryOp,
};
use crate::operator::{
    InPlaceInputs, IntoOpResult, OpError, OpRunContext, Operator, OutputList, OutputType,
    OutputTypeList, OutputTypesContext,
};
use crate::ops::map_view_as_bits;
use crate::value::{BitCastTo, DataType, Value, ValueType, ValueView};

pub(crate) fn cast(pool: &BufferPool, input: ValueView, dtype: DataType) -> Result<Value, OpError> {
    // Make the input contiguous, sharing code between types of the same size.
    map_view_as_bits!(input, input, src_dtype, {
        if src_dtype == dtype {
            return Ok(input.to_tensor_in(pool).bit_cast_to(dtype));
        }
        let input = input.to_contiguous_in(pool).auto_return(pool);
        let bytes = cast_slice(input.data()).expect("should cast to bytes");
        Ok(cast_bytes(pool, bytes, input.shape(), src_dtype, dtype))
    })
}

/// Convert elements in `src`, which contains elements of type `src_dtype`,
/// to `dtype` and return a tensor with a given shape.
///
/// `src_dtype` and `dtype` must be different.
fn cast_bytes(
    pool: &BufferPool,
    src: &[u8],
    shape: &[usize],
    src_dtype: DataType,
    dtype: DataType,
) -> Value {
    fn convert<S: FromByteArray + num::Cast<D>, D>(
        pool: &BufferPool,
        src: &[u8],
        shape: &[usize],
    ) -> Tensor<D> {
        let src: &[S] = cast_slice(src).expect("should be aligned for source type");
        let mut data = pool.alloc(src.len());
        data.extend(src.iter().map(|&x| x.cast()));
        Tensor::from_data(shape, data)
    }

    use DataType::*;
    match (src_dtype, dtype) {
        (Int32, Float) => convert::<i32, f32>(pool, src, shape).into(),
        (Int32, Int8) => convert::<i32, i8>(pool, src, shape).into(),
        (Int32, UInt8) => convert::<i32, u8>(pool, src, shape).into(),
        (Float, Int32) => convert::<f32, i32>(pool, src, shape).into(),
        (Float, Int8) => convert::<f32, i8>(pool, src, shape).into(),
        (Float, UInt8) => convert::<f32, u8>(pool, src, shape).into(),
        (Int8, Int32) => convert::<i8, i32>(pool, src, shape).into(),
        (Int8, Float) => convert::<i8, f32>(pool, src, shape).into(),
        (Int8, UInt8) => convert::<i8, u8>(pool, src, shape).into(),
        (UInt8, Int32) => convert::<u8, i32>(pool, src, shape).into(),
        (UInt8, Float) => convert::<u8, f32>(pool, src, shape).into(),
        (UInt8, Int8) => convert::<u8, i8>(pool, src, shape).into(),
        (Int32, Int32) | (Float, Float) | (Int8, Int8) | (UInt8, UInt8) => {
            panic!("source and destination types should differ")
        }
    }
}

/// Cast elements of `data` from type T to U in-place.
///
/// T and U must have the same size and alignment.
fn cast_slice_in_place<T, U>(data: &mut [T])
where
    T: FromByteArray + num::Cast<U>,
    U: FromByteArray<Bytes = T::Bytes, Align = T::Align>,
{
    for x in data {
        *x = num::Cast::<U>::cast(*x).cast_bytes();
    }
}

/// Cast elements of `input` to a given dtype in place, or return the input
/// value if the cast is not possible.
pub(crate) fn cast_in_place(mut input: Value, dtype: DataType) -> Result<Value, Value> {
    let ValueType::Tensor(src_dtype) = input.dtype() else {
        return Err(input);
    };
    if src_dtype == dtype {
        return Ok(input);
    }

    let cast_ok = match &mut input {
        Value::FloatTensor(t) if dtype == DataType::Int32 => {
            t.data_mut().map(cast_slice_in_place::<f32, i32>).is_some()
        }
        Value::Int32Tensor(t) if dtype == DataType::Float => {
            t.data_mut().map(cast_slice_in_place::<i32, f32>).is_some()
        }
        Value::UInt8Tensor(t) if dtype == DataType::Int8 => {
            t.data_mut().map(cast_slice_in_place::<u8, i8>).is_some()
        }
        Value::Int8Tensor(t) if dtype == DataType::UInt8 => {
            t.data_mut().map(cast_slice_in_place::<i8, u8>).is_some()
        }
        _ => false,
    };
    if !cast_ok {
        return Err(input);
    }

    let output = input
        .into_bits()
        .expect("should be a tensor")
        .into_value(dtype)
        .expect("dtype should have same size");
    Ok(output)
}

#[derive(Debug)]
pub struct Cast {
    pub to: DataType,
}

impl Operator for Cast {
    fn name(&self) -> &str {
        "Cast"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(1)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let input = ctx.inputs().require(0)?;
        cast(ctx.pool(), input, self.to).into_op_result()
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        // Cast can run in place if the input's dtype already matches `self.to`
        // or both dtypes have the same element size.
        BitSet::from_indices([0])
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        let input = in_place.into_single();
        match cast_in_place(input, self.to) {
            Ok(output) => output.into_op_result(),
            Err(input) => {
                let converted = cast(ctx.pool(), input.as_view(), self.to)?;
                input.add_to_pool(ctx.pool());
                converted.into_op_result()
            }
        }
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(self)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::Fixed(ValueType::Tensor(self.to))].into())
    }
}

impl InferShapes for Cast {
    fn infer_shapes(
        &self,
        inputs: InferShapesContext,
        _sym_gen: &mut SymbolGen,
    ) -> Result<Vec<SymTensor>, InferShapesError> {
        let data = inputs.require(0)?;

        // If this is a no-op cast from int to int, preserve symbolic values.
        // Otherwise preserve just the shape like a generic unary operator.
        let value = if data.values().is_some() && self.to == DataType::Int32 {
            data.clone()
        } else if let Some(shape) = data.shape() {
            SymTensor::from_shape(shape.collect())
        } else {
            SymTensor::unknown("unknown input shape")
        };

        Ok([value].into())
    }
}

#[derive(Debug)]
pub struct CastLike {}

impl Operator for CastLike {
    fn name(&self) -> &str {
        "CastLike"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(2)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let target_type = ctx.inputs().require(1)?;
        let ValueType::Tensor(to) = target_type.dtype() else {
            return Err(OpError::invalid_value(
                "expected target_type to be a tensor",
            ));
        };
        Cast { to }.run(ctx)
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        BitSet::from_indices([0])
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        let target_type = ctx.inputs().require(1)?;
        let ValueType::Tensor(to) = target_type.dtype() else {
            return Err(OpError::invalid_value(
                "expected target_type to be a tensor",
            ));
        };
        Cast { to }.run_in_place(in_place, ctx)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::CopyFromInput(1)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(&UnaryOp)
    }
}

const SIZE_MISMATCH: OpError = OpError::UnsupportedValue(Cow::Borrowed(
    "source and target types have different sizes",
));

/// Reinterpret the bits of a tensor as a different data type.
///
/// See <https://onnx.ai/onnx/operators/onnx__BitCast.html>.
#[derive(Debug)]
pub struct BitCast {
    pub to: DataType,
}

impl Operator for BitCast {
    fn name(&self) -> &str {
        "BitCast"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(1)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let input = ctx.inputs().require(0)?;
        let bits = input
            .to_owned_in(ctx.pool())
            .into_bits()
            .ok_or(OpError::UnsupportedType)?;
        bits.into_value(self.to)
            .ok_or(SIZE_MISMATCH)
            .into_op_result()
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        BitSet::from_indices([0])
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        _ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        let input = in_place.into_single();
        let bits = input.into_bits().ok_or(OpError::UnsupportedType)?;
        bits.into_value(self.to)
            .ok_or(SIZE_MISMATCH)
            .into_op_result()
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(&UnaryOp)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::Fixed(ValueType::Tensor(self.to))].into())
    }
}

#[cfg(test)]
mod tests {
    use rten_tensor::Tensor;
    use rten_tensor::prelude::*;
    use rten_testing::TestCases;

    use super::{BitCast, Cast, CastLike};
    use crate::operator::{InputList, OpError, OperatorExt};
    use crate::value::{DataType, Value, ValueType};

    #[test]
    fn test_bit_cast() {
        #[derive(Debug)]
        struct Case {
            input: Value,
            dtype: DataType,
            expected: Result<Value, OpError>,
        }

        let cases = [
            // f32 -> i32
            Case {
                input: Tensor::from([1.0f32, -1.0]).into(),
                dtype: DataType::Int32,
                expected: Ok(Tensor::from([0x3f80_0000i32, -0x4080_0000]).into()),
            },
            // i32 -> f32
            Case {
                input: Tensor::from([0x3f80_0000i32, -0x4080_0000]).into(),
                dtype: DataType::Float,
                expected: Ok(Tensor::from([1.0f32, -1.0]).into()),
            },
            // f32 -> f32
            Case {
                input: Tensor::from([1.0f32, -1.0]).into(),
                dtype: DataType::Float,
                expected: Ok(Tensor::from([1.0f32, -1.0]).into()),
            },
            // i8 -> u8
            Case {
                input: Tensor::from([-1i8, 0, 127]).into(),
                dtype: DataType::UInt8,
                expected: Ok(Tensor::from([255u8, 0, 127]).into()),
            },
            // u8 -> i8
            Case {
                input: Tensor::from([255u8, 0, 127]).into(),
                dtype: DataType::Int8,
                expected: Ok(Tensor::from([-1i8, 0, 127]).into()),
            },
            // Source and target types with different sizes.
            Case {
                input: Tensor::from([1.0f32]).into(),
                dtype: DataType::UInt8,
                expected: Err(OpError::unsupported_value(
                    "source and target types have different sizes",
                )),
            },
        ];

        cases.test_each(|case| {
            let op = BitCast { to: case.dtype };

            // Copying bit-cast.
            let result: Result<Value, OpError> = op.run_simple(&case.input);
            assert_eq!(result, case.expected);

            // In-place bit-cast.
            let result: Result<Value, OpError> =
                op.run_simple_in_place(case.input.clone(), InputList::new());
            assert_eq!(result, case.expected);
        })
    }

    #[test]
    fn test_cast() {
        #[derive(Debug)]
        struct Case {
            input: Value,
            dtype: DataType,
            expected: Value,
        }

        let cases = [
            // i32 -> f32
            Case {
                input: Tensor::from([1, 2, 3]).into(),
                dtype: DataType::Float,
                expected: Tensor::from([1., 2., 3.]).into(),
            },
            // i32 -> i32
            Case {
                input: Tensor::from([1, 2, 3]).into(),
                dtype: DataType::Int32,
                expected: Tensor::from([1, 2, 3]).into(),
            },
            // i32 -> i8
            Case {
                input: Tensor::from([i8::MIN as i32, 0, i8::MAX as i32]).into(),
                dtype: DataType::Int8,
                expected: Tensor::from([i8::MIN, 0, i8::MAX]).into(),
            },
            // i32 -> u8
            Case {
                input: Tensor::from([u8::MIN as i32, 0, u8::MAX as i32]).into(),
                dtype: DataType::UInt8,
                expected: Tensor::from([u8::MIN, 0, u8::MAX]).into(),
            },
            // f32 -> i32
            Case {
                input: Tensor::from([1., 2., 3.]).into(),
                dtype: DataType::Int32,
                expected: Tensor::from([1, 2, 3]).into(),
            },
            // f32 -> f32
            Case {
                input: Tensor::from([1., 2., 3.]).into(),
                dtype: DataType::Float,
                expected: Tensor::from([1., 2., 3.]).into(),
            },
            // Int -> float out of range. This will lose precision.
            Case {
                input: Tensor::from([i32::MIN, i32::MAX]).into(),
                dtype: DataType::Float,
                expected: Tensor::from([-2147483600.0, 2147483600.0]).into(),
            },
            // Float -> int out of range.
            //
            // In RTen this saturates following the behavior of Rust's `as`
            // operator. This is different than C++ / PyTorch / NumPy where
            // the behavior of such conversions is undefined.
            // See https://github.com/robertknight/rten/pull/387#issuecomment-2420343989.
            Case {
                input: Tensor::from([f32::MIN, f32::MAX]).into(),
                dtype: DataType::Int32,
                expected: Tensor::from([i32::MIN, i32::MAX]).into(),
            },
            // f32 -> u8
            Case {
                input: Tensor::from([-1., 1.5, 300.]).into(),
                dtype: DataType::UInt8,
                expected: Tensor::from([0u8, 1, 255]).into(),
            },
            // i8 -> f32
            Case {
                input: Tensor::from([-128i8, 0, 127]).into(),
                dtype: DataType::Float,
                expected: Tensor::from([-128., 0., 127.]).into(),
            },
            // u8 -> i32
            Case {
                input: Tensor::from([0u8, 255]).into(),
                dtype: DataType::Int32,
                expected: Tensor::from([0, 255]).into(),
            },
            // u8 -> i8
            Case {
                input: Tensor::from([0u8, 255]).into(),
                dtype: DataType::Int8,
                expected: Tensor::from([0i8, -1]).into(),
            },
            // i8 -> u8
            Case {
                input: Tensor::from([0i8, -1]).into(),
                dtype: DataType::UInt8,
                expected: Tensor::from([0u8, 255]).into(),
            },
            // Non-contiguous i32 -> f32
            Case {
                input: {
                    let mut x = Tensor::from([[1, 2], [3, 4]]);
                    x.transpose();
                    x.into()
                },
                dtype: DataType::Float,
                expected: Tensor::from([[1., 3.], [2., 4.]]).into(),
            },
            // Non-contiguous f32 -> i8
            Case {
                input: {
                    let mut x = Tensor::from([[1., 2.], [3., 4.]]);
                    x.transpose();
                    x.into()
                },
                dtype: DataType::Int8,
                expected: Tensor::from([[1i8, 3], [2, 4]]).into(),
            },
        ];

        cases.test_each(|case| {
            // Copying cast.
            let cast_op = Cast { to: case.dtype };
            let result: Value = cast_op.run_simple(&case.input).unwrap();
            assert_eq!(result, case.expected);

            let input_dtype = match case.input.dtype() {
                ValueType::Tensor(dtype) => Some(dtype),
                _ => None,
            };

            // In-place cast.
            if input_dtype.unwrap().size() == case.dtype.size() {
                let result: Value = cast_op
                    .run_simple_in_place(case.input.clone(), InputList::new())
                    .unwrap();
                assert_eq!(result, case.expected);
            }
        })
    }

    #[test]
    fn test_cast_like() {
        #[derive(Debug)]
        struct Case {
            input: Value,
            other: Value,
            expected: Value,
        }

        // `CastLike` uses the same conversions as the `Cast` operator,
        // so these tests don't check all data type combinations, only that the
        // target type is taken from the second argument.
        let cases = [
            // i32 -> f32
            Case {
                input: Tensor::from([0i32, 1, 2]).into(),
                other: Tensor::from([0f32]).into(),
                expected: Tensor::from([0., 1., 2.]).into(),
            },
        ];

        cases.test_each(|case| {
            let cast_op = CastLike {};
            let result: Value = cast_op.run_simple((&case.input, &case.other)).unwrap();
            assert_eq!(result, case.expected);
        })
    }
}
