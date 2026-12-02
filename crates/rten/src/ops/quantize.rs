use rten_base::byte_cast::{cast_mut_slice, cast_uninit_mut_slice};
use rten_parallel::iter::{IntoParallelIterator, ParallelIterator, ParallelSlice};
use rten_parallel::par_init_chunks;
use rten_shape_inference::ops as shape_ops;
use rten_simd::SimdOp;
use rten_tensor::prelude::*;
use rten_tensor::{AssumeInit, NdTensor, Scalar, Tensor, TensorView};
use rten_vecmath as vecmath;

use crate::buffer_pool::{AutoReturn, BufferPool};
use crate::infer_shapes::{InferShapes, UnaryOp};
use crate::operator::{
    IntoOpResult, OpError, OpRunContext, Operator, OutputList, OutputType, OutputTypeList,
    OutputTypesContext, check_eq,
};
use crate::ops::{map_value_view, resolve_axis};
use crate::value::{BitCastTo, DataType, DataTypeOf, Value, ValueType, ValueView};

/// Convert a quantized tensor element to a higher precision value.
pub trait Dequantize<To> {
    /// Dequantize self according to `(self - zero_point) * scale`.
    fn dequantize(self, scale: To, zero_point: Self) -> To;
}

macro_rules! impl_dequantize_f32 {
    ($src:ty) => {
        impl Dequantize<f32> for $src {
            fn dequantize(self, scale: f32, zero_point: Self) -> f32 {
                // Promote to i32 to avoid underflow.
                let x = (self as i32) - zero_point as i32;
                (x as f32) * scale
            }
        }
    };
}

impl_dequantize_f32!(i32);
impl_dequantize_f32!(i8);
impl_dequantize_f32!(u8);

pub fn dequantize_linear<T: Copy + Default + Dequantize<f32> + Scalar + 'static>(
    pool: &BufferPool,
    input: TensorView<T>,
    scale: TensorView<f32>,
    zero_point: Option<TensorView<T>>,
    axis: isize,
) -> Result<Tensor<f32>, OpError> {
    // Treat both a scalar and single-element vector as selecting per-tensor
    // quantization. This deviates from the ONNX spec but is necessary for
    // compatibility with ONNX Runtime and its quantization tools.
    if let Some(scale) = scale.item() {
        let zero_point = if let Some(zp) = zero_point {
            zp.item().copied().ok_or(OpError::invalid_value(
                "scale and zero_point must have same shape",
            ))?
        } else {
            T::default()
        };
        Ok(input.map_in(pool, |x| x.dequantize(*scale, zero_point)))
    } else if let Ok(scale) = scale.into_rank::<1>() {
        let axis = resolve_axis(input.ndim(), axis)?;
        check_eq!(
            scale.size(0),
            input.size(axis),
            "scale length does not match size of quantization axis"
        )?;
        let zero_point = if let Some(zp) = zero_point {
            zp.into_rank::<1>()
                .map_err(|_| OpError::invalid_value("scale and zero point must have same rank"))?
                .as_cow()
        } else {
            NdTensor::zeros(scale.shape()).into_cow()
        };
        check_eq!(
            zero_point.len(),
            input.size(axis),
            "zero_point length does not match size of quantization axis"
        )?;

        let mut output = Tensor::uninit_in(pool, input.shape());
        output
            .axis_iter_mut(axis)
            .zip(input.axis_iter(axis))
            .zip(scale.iter())
            .zip(zero_point.iter())
            .for_each(|(((mut out_slice, in_slice), &scale), &zero_point)| {
                for (y, &x) in out_slice.iter_mut().zip(in_slice.iter()) {
                    y.write(x.dequantize(scale, zero_point));
                }
            });

        // Safety: All elements are initialized
        Ok(unsafe { output.assume_init() })
    } else {
        Err(OpError::unsupported_value(
            "Blocked dequantization is not supported",
        ))
    }
}

#[derive(Debug)]
pub struct DequantizeLinear {
    pub axis: isize,
}

impl Operator for DequantizeLinear {
    fn name(&self) -> &str {
        "DequantizeLinear"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(3)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let inputs = ctx.inputs();
        let input = inputs.require(0)?;
        let scale = inputs.require_as(1)?;

        map_value_view!(input, x, [Int8Tensor, UInt8Tensor, Int32Tensor], {
            let zero_point = inputs.get_as(2)?;
            dequantize_linear(ctx.pool(), x, scale, zero_point, self.axis).into_op_result()
        })
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::Fixed(ValueType::Tensor(DataType::Float))].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(&UnaryOp)
    }
}

/// Element types that [`quantize_linear`] can produce.
pub trait QuantizedType: Copy + DataTypeOf {}

impl QuantizedType for u8 {}
impl QuantizedType for i8 {}

pub fn quantize_linear<T: QuantizedType>(
    pool: &BufferPool,
    input: TensorView<f32>,
    scale: TensorView<f32>,
    zero_point: Option<TensorView<T>>,
    axis: isize,
) -> Result<Tensor<T>, OpError>
where
    for<'a> TensorView<'a, T>: Into<ValueView<'a>>,
    Tensor<T>: TryFrom<Value>,
{
    let zero_point = zero_point.map(|zp| zp.into());
    let output = quantize_linear_value(pool, input, scale, zero_point, axis, T::dtype_of())?;
    let Ok(output) = output.try_into() else {
        panic!("output should have type {}", T::dtype_of());
    };
    Ok(output)
}

/// Quantize `input` to an 8-bit integer `dtype`.
///
/// `zero_point` must have type `dtype` if present.
fn quantize_linear_value(
    pool: &BufferPool,
    input: TensorView<f32>,
    scale: TensorView<f32>,
    zero_point: Option<ValueView>,
    axis: isize,
    dtype: DataType,
) -> Result<Value, OpError> {
    let signed = match dtype {
        DataType::Int8 => true,
        DataType::UInt8 => false,
        _ => return Err(OpError::UnsupportedType),
    };
    let zero_point = zero_point
        .map(|zp| zp.bit_cast_as(dtype))
        .transpose()
        .map_err(|_| OpError::UnsupportedType)?;
    let output = quantize_linear_x8(pool, input, scale, zero_point, axis, signed)?;
    Ok(output.bit_cast_to(dtype))
}

/// Quantize `x` to `i8` if `SIGNED` is true, or `u8` otherwise, returning
/// the bits of the result as `i8`.
///
/// The conversion is done according to:
///
/// ```text
/// y = saturate((x / scale) + zero_point)
/// ```
///
/// For efficiency this takes the reciprocal of the scale. `zero_point` is the
/// zero point converted to `f32`. See
/// <https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html>.
#[inline(always)]
fn quantize_x8<const SIGNED: bool>(x: f32, inv_scale: f32, zero_point: f32) -> i8 {
    let y = (x * inv_scale).round_ties_even() + zero_point;
    // Saturating casts
    if SIGNED { y as i8 } else { y as u8 as i8 }
}

/// Quantize `input` to `i8` if `signed` is true or `u8` otherwise, returning
/// the bits of the output elements as `i8`.
///
/// The zero point is interpreted in the same way as the output.
fn quantize_linear_x8(
    pool: &BufferPool,
    input: TensorView<f32>,
    scale: TensorView<f32>,
    zero_point: Option<TensorView<i8>>,
    axis: isize,
    signed: bool,
) -> Result<Tensor<i8>, OpError> {
    let zero_to_f32 = |zp: i8| if signed { zp as f32 } else { zp as u8 as f32 };

    // Treat both a scalar and single-element vector as selecting per-tensor
    // quantization. This deviates from the ONNX spec but is necessary for
    // compatibility with ONNX Runtime and its quantization tools.
    if let Some(scale) = scale.item() {
        let inv_scale = 1. / *scale;
        let zero_point = if let Some(zp) = zero_point {
            zp.item().copied().ok_or(OpError::invalid_value(
                "scale and zero_point must have same shape",
            ))?
        } else {
            0
        };
        let zero_point_f32 = zero_to_f32(zero_point);

        // Copy non-contiguous inputs, since quantizing contiguous data is
        // much faster.
        let contiguous_copy;
        let data = if let Some(data) = input.data() {
            data
        } else {
            contiguous_copy = input.to_tensor_in(pool).auto_return(pool);
            contiguous_copy.data().unwrap()
        };

        // The SIMD kernel for `u8` handles NaN and out-of-range values
        // differently than the scalar path. Use it only for inputs which were
        // already contiguous, so results don't depend on the copy above.
        let use_simd = !signed && input.data().is_some();
        let chunk_size = 4096;
        let buf = par_init_chunks(
            pool.alloc(data.len()),
            data.len(),
            chunk_size,
            |chunk_idx, dst_chunk| {
                let src_chunk = &data[chunk_idx * chunk_size..][..dst_chunk.len()];
                if use_simd {
                    // Casting between `i8` and `u8` slices cannot fail.
                    let dst_u8 = cast_uninit_mut_slice(dst_chunk).unwrap();
                    let out =
                        vecmath::Quantize::new(src_chunk, dst_u8, inv_scale, zero_point as u8)
                            .dispatch();
                    return cast_mut_slice(out).unwrap();
                }

                let src_dst = src_chunk.iter().zip(dst_chunk.iter_mut());
                if signed {
                    for (x, y) in src_dst {
                        y.write(quantize_x8::<true>(*x, inv_scale, zero_point_f32));
                    }
                } else {
                    for (x, y) in src_dst {
                        y.write(quantize_x8::<false>(*x, inv_scale, zero_point_f32));
                    }
                }
                // Safety: All elements were initialized.
                unsafe { dst_chunk.assume_init() }
            },
        );

        Ok(Tensor::from_data(input.shape(), buf))
    } else if let Ok(scale) = scale.into_rank::<1>() {
        let axis = resolve_axis(input.ndim(), axis)?;
        check_eq!(
            scale.size(0),
            input.size(axis),
            "scale length does not match size of quantization axis"
        )?;
        let zero_point: Vec<f32> = if let Some(zp) = zero_point {
            zp.into_rank::<1>()
                .map_err(|_| OpError::invalid_value("scale and zero point must have same shape"))?
                .iter()
                .map(|&zp| zero_to_f32(zp))
                .collect()
        } else {
            vec![0.; scale.size(0)]
        };
        check_eq!(
            zero_point.len(),
            input.size(axis),
            "zero_point length does not match size of quantization axis"
        )?;

        let (min, max) = if signed { (-128., 127.) } else { (0., 255.) };
        let mut output = Tensor::uninit_in(pool, input.shape());
        output
            .axis_iter_mut(axis)
            .into_par_iter()
            .zip(input.axis_iter(axis))
            .zip(scale.iter())
            .zip(zero_point.par_iter())
            .for_each(|(((mut out_slice, in_slice), &scale), &zero_point)| {
                let inv_scale = 1. / scale;
                if let (Some(out), Some(src)) = (out_slice.data_mut(), in_slice.data()) {
                    let out_src = out.iter_mut().zip(src);
                    if signed {
                        for (y, &x) in out_src {
                            y.write(quantize_x8::<true>(x, inv_scale, zero_point));
                        }
                    } else {
                        for (y, &x) in out_src {
                            y.write(quantize_x8::<false>(x, inv_scale, zero_point));
                        }
                    }
                } else {
                    // Compute the same result as `quantize_x8` using one loop
                    // for both signed and unsigned outputs. A loop for each
                    // is much slower here, as the tensor iterators are no
                    // longer inlined.
                    for (y, &x) in out_slice.iter_mut().zip(in_slice.iter()) {
                        let q = (x * inv_scale).round_ties_even() + zero_point;
                        // Saturating cast. NaN values map to zero.
                        y.write(q.clamp(min, max) as i32 as i8);
                    }
                }
            });

        // Safety: All elements are initialized
        Ok(unsafe { output.assume_init() })
    } else {
        Err(OpError::unsupported_value(
            "Blocked quantization is not supported",
        ))
    }
}

#[derive(Debug)]
pub struct QuantizeLinear {
    pub axis: isize,
    pub output_dtype: Option<DataType>,
}

impl Operator for QuantizeLinear {
    fn name(&self) -> &str {
        "QuantizeLinear"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(3)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let inputs = ctx.inputs();
        let pool = ctx.pool();
        let input = inputs.require_as(0)?;
        let y_scale = inputs.require_as(1)?;
        let y_zero_point = inputs.get(2);

        let dtype = match (
            y_zero_point.as_ref().map(|zp| zp.dtype()),
            self.output_dtype,
        ) {
            (Some(ValueType::Tensor(zp_dtype)), None) => zp_dtype,
            (Some(ValueType::Tensor(zp_dtype)), Some(dtype)) if zp_dtype == dtype => dtype,
            (None, Some(dtype)) => dtype,
            _ => return Err(OpError::UnsupportedType),
        };
        quantize_linear_value(pool, input, y_scale, y_zero_point, self.axis, dtype).into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        let dtype = self.output_dtype.unwrap_or(DataType::Int8);
        Some([OutputType::Fixed(ValueType::Tensor(dtype))].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(&UnaryOp)
    }
}

pub trait SaturatingCast<To> {
    fn saturating_cast(self) -> To;
}

impl SaturatingCast<u8> for f32 {
    fn saturating_cast(self) -> u8 {
        self.clamp(0., 255.) as u8
    }
}

pub struct DynamicQuantizeOutput<T> {
    pub quantized: Tensor<T>,
    pub scale: Tensor<f32>,
    pub zero_point: Tensor<T>,
}

pub fn dynamic_quantize_linear<T>(
    pool: &BufferPool,
    input: TensorView<f32>,
) -> Result<DynamicQuantizeOutput<T>, OpError>
where
    T: Copy + Default + Scalar + QuantizedType,
    f32: SaturatingCast<T>,
    for<'a> TensorView<'a, T>: Into<ValueView<'a>>,
    Tensor<T>: TryFrom<Value>,
{
    // From the ONNX spec, this operator is defined in terms of other ONNX
    // operators as:
    //
    // ```
    // DynamicQuantizeLinear (x) => (y, y_scale, y_zero_point)
    // {
    //    Q_Min = Constant <value: tensor = float {0}> ()
    //    Q_Max = Constant <value: tensor = float {255}> ()
    //    X_Min = ReduceMin <keepdims: int = 0> (x)
    //    X_Min_Adjusted = Min (X_Min, Q_Min)
    //    X_Max = ReduceMax <keepdims: int = 0> (x)
    //    X_Max_Adjusted = Max (X_Max, Q_Min)
    //    X_Range = Sub (X_Max_Adjusted, X_Min_Adjusted)
    //    Scale = Div (X_Range, Q_Max)
    //    Min_Scaled = Div (X_Min_Adjusted, Scale)
    //    Initial_ZeroPoint_FP = Sub (Q_Min, Min_Scaled)
    //    Clipped_ZeroPoint_FP = Clip (Initial_ZeroPoint_FP, Q_Min, Q_Max)
    //    Rounded_ZeroPoint_FP = Round (Clipped_ZeroPoint_FP)
    //    Zeropoint = Cast <to: int = 2> (Rounded_ZeroPoint_FP)
    //    y_scale = Identity (Scale)
    //    y_zero_point = Identity (Zeropoint)
    //    y = QuantizeLinear (x, Scale, Zeropoint)
    // }
    // ```

    if input.is_empty() {
        // If the input is empty, the zero point and scale can be chosen
        // arbitrarily. We pick zero/one as natural choices.
        return Ok(DynamicQuantizeOutput {
            quantized: Tensor::zeros(input.shape()),
            zero_point: Tensor::from(T::default()),
            scale: Tensor::from(1.),
        });
    }

    let q_min = 0.;
    let q_max = 255.;

    let input = input.to_contiguous_in(pool);

    let (x_min, x_max) = par_min_max(input.data());

    let x_min_adjusted = x_min.min(q_min);
    let x_max_adjusted = x_max.max(q_min);
    let x_range = x_max_adjusted - x_min_adjusted;
    let scale = x_range / q_max;
    let min_scaled = x_min_adjusted / scale;
    let initial_zero_point = q_min - min_scaled;
    let clipped_zero_point = initial_zero_point.clamp(q_min, q_max);
    let rounded_zero_point = clipped_zero_point.round_ties_even();
    let zero_point: T = rounded_zero_point.saturating_cast();

    let scale_tensor = Tensor::from(scale);
    let zero_point_tensor = Tensor::from(zero_point);
    let quantized = quantize_linear(
        pool,
        input.view().into(),
        scale_tensor.view(),
        Some(zero_point_tensor.view()),
        1, /* axis */
    )?;

    Ok(DynamicQuantizeOutput {
        quantized,
        scale: scale_tensor,
        zero_point: zero_point_tensor,
    })
}

/// Return the minimum and maximum values in `data`, computed in parallel.
fn par_min_max(data: &[f32]) -> (f32, f32) {
    let merge = |(min_a, max_a): (f32, f32), (min_b, max_b): (f32, f32)| {
        (min_a.min(min_b), max_a.max(max_b))
    };
    data.par_chunks(4096).fold_reduce(
        |chunks| {
            chunks
                .map(|chunk| vecmath::MinMax::new(chunk).dispatch())
                .fold((f32::MAX, f32::MIN), merge)
        },
        merge,
    )
}

#[derive(Debug)]
pub struct DynamicQuantizeLinear {}

impl Operator for DynamicQuantizeLinear {
    fn name(&self) -> &str {
        "DynamicQuantizeLinear"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(1)
    }

    fn max_outputs(&self) -> Option<usize> {
        Some(3)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let input = ctx.inputs().require_as(0)?;

        let DynamicQuantizeOutput {
            quantized,
            scale,
            zero_point,
        } = dynamic_quantize_linear::<u8>(ctx.pool(), input)?;

        let quantized: Value = quantized.into();
        let scale: Value = scale.into();
        let zero_point: Value = zero_point.into();

        Ok([quantized, scale, zero_point].into_iter().collect())
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some(OutputTypeList::from_slice(&[
            OutputType::Fixed(ValueType::Tensor(DataType::UInt8)),
            OutputType::Fixed(ValueType::Tensor(DataType::Float)),
            OutputType::Fixed(ValueType::Tensor(DataType::UInt8)),
        ]))
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(&shape_ops::DynamicQuantizeLinear)
    }
}

#[cfg(test)]
mod tests {
    use rten_tensor::prelude::*;
    use rten_tensor::test_util::expect_equal_with_tolerance;
    use rten_tensor::{Tensor, TensorView};
    use rten_testing::TestCases;

    use super::{dequantize_linear, dynamic_quantize_linear, quantize_linear};
    use crate::buffer_pool::BufferPool;
    use crate::operator::OpError;
    use crate::value::Value;

    // Test dequantization followed by re-quantization. In this order the
    // result should be the input. In the opposite order this would not be the
    // case, since quantization is lossy.
    #[test]
    fn test_dequantize_quantize_linear() {
        #[derive(Debug)]
        struct Case {
            axis: isize,
            input: Value,
            scale: Tensor<f32>,
            zero_point: Option<Value>,
            expected: Result<Tensor<f32>, OpError>,
        }

        let cases = [
            // Per-tensor dequantization (u8)
            Case {
                axis: 1,
                input: Tensor::from([20u8, 30, 40]).into(),
                scale: Tensor::from(0.5),
                zero_point: Some(Tensor::from(10u8).into()),
                expected: Ok(Tensor::from([5., 10., 15.])),
            },
            // Per-tensor dequantization (i8)
            Case {
                axis: 1,
                input: Tensor::from([20i8, 30, 40]).into(),
                scale: Tensor::from(0.5),
                zero_point: Some(Tensor::from(10i8).into()),
                expected: Ok(Tensor::from([5., 10., 15.])),
            },
            // Per-row dequantization for a matrix
            Case {
                axis: 0,
                input: Tensor::from([[10u8, 20], [30, 40]]).into(),
                scale: Tensor::from([0.5, 2.]),
                zero_point: Some(Tensor::from([10u8, 20]).into()),
                expected: Ok(Tensor::from([[0., 5.], [20., 40.]])),
            },
            // Per-tensor dequantization with no zero point
            Case {
                axis: 1,
                input: Tensor::from([20u8, 30, 40]).into(),
                scale: Tensor::from(0.5),
                zero_point: None,
                expected: Ok(Tensor::from([10., 15., 20.])),
            },
            // Per-axis dequantization with no zero point
            Case {
                axis: 0,
                input: Tensor::from([[10u8, 20], [30, 40]]).into(),
                scale: Tensor::from([0.5, 2.]),
                zero_point: None,
                expected: Ok(Tensor::from([[5., 10.], [60., 80.]])),
            },
            // One-element vector scale, treated as per-tensor even though the
            // quantization axis is longer.
            Case {
                axis: 0,
                input: Tensor::from([[10u8, 20], [30, 40]]).into(),
                scale: Tensor::from([0.5]),
                zero_point: None,
                expected: Ok(Tensor::from([[5., 10.], [15., 20.]])),
            },
            // One-element vector scale and zero point.
            Case {
                axis: 0,
                input: Tensor::from([[20u8, 30], [40, 50]]).into(),
                scale: Tensor::from([0.5]),
                zero_point: Some(Tensor::from([10u8]).into()),
                expected: Ok(Tensor::from([[5., 10.], [15., 20.]])),
            },
            // One-element vector scale paired with a scalar zero point.
            Case {
                axis: 0,
                input: Tensor::from([[20u8, 30], [40, 50]]).into(),
                scale: Tensor::from([0.5]),
                zero_point: Some(Tensor::from(10u8).into()),
                expected: Ok(Tensor::from([[5., 10.], [15., 20.]])),
            },
            // Mismatched scale and zero-point shape
            Case {
                axis: 0,
                input: Tensor::from([10u8, 5u8]).into(),
                scale: Tensor::from([0.5, 2.]),
                zero_point: Some(Tensor::from([1u8, 2, 3]).into()),
                expected: Err(OpError::incompatible_input_shapes(
                    "zero_point length does not match size of quantization axis",
                )),
            },
            // Scalar scale with a multi-element zero point
            Case {
                axis: 0,
                input: Tensor::from([[10u8, 20], [30, 40]]).into(),
                scale: Tensor::from(0.5),
                zero_point: Some(Tensor::from([1u8, 2]).into()),
                expected: Err(OpError::invalid_value(
                    "scale and zero_point must have same shape",
                )),
            },
            // Scale shorter than the quantization axis
            Case {
                axis: 0,
                input: Tensor::from([[10u8, 20], [30, 40], [50, 60]]).into(),
                scale: Tensor::from([0.5, 0.6]),
                zero_point: None,
                expected: Err(OpError::incompatible_input_shapes(
                    "scale length does not match size of quantization axis",
                )),
            },
            // Scale longer than the quantization axis
            Case {
                axis: 0,
                input: Tensor::from([[10u8, 20], [30, 40]]).into(),
                scale: Tensor::from([0.5, 2., 4.]),
                zero_point: None,
                expected: Err(OpError::incompatible_input_shapes(
                    "scale length does not match size of quantization axis",
                )),
            },
            // Blocked dequantization
            Case {
                axis: 0,
                input: Tensor::from([[10u8, 20], [30, 40]]).into(),
                scale: Tensor::from([[1., 2.], [3., 4.]]),
                zero_point: Some(Tensor::from([[1u8, 2], [3, 4]]).into()),
                expected: Err(OpError::unsupported_value(
                    "Blocked dequantization is not supported",
                )),
            },
            // Empty
            Case {
                axis: 0,
                input: Tensor::<u8>::zeros(&[0]).into(),
                scale: Tensor::zeros(&[0]),
                zero_point: Some(Tensor::<u8>::zeros(&[0]).into()),
                expected: Ok(Tensor::zeros(&[0])),
            },
        ];

        cases.test_each(|case| {
            let pool = BufferPool::new();
            let Case {
                input,
                scale,
                zero_point,
                axis,
                expected,
            } = case;

            match input {
                Value::UInt8Tensor(input) => {
                    let zero_point: Option<Tensor<u8>> =
                        zero_point.clone().map(|zp| zp.try_into().unwrap());
                    let result = dequantize_linear(
                        &pool,
                        input.view(),
                        scale.view(),
                        zero_point.as_ref().map(|zp| zp.view()),
                        *axis,
                    );
                    assert_eq!(result, *expected);

                    // Re-quantize the result, and we should get back to the
                    // input.
                    if let Ok(dequant) = result {
                        let requantized = quantize_linear(
                            &pool,
                            dequant.view(),
                            scale.view(),
                            zero_point.as_ref().map(|zp| zp.view()),
                            *axis,
                        )
                        .unwrap();
                        assert_eq!(requantized, *input);
                    }
                }
                Value::Int8Tensor(input) => {
                    let zero_point: Option<Tensor<i8>> =
                        zero_point.clone().map(|zp| zp.try_into().unwrap());
                    let result = dequantize_linear(
                        &pool,
                        input.view(),
                        scale.view(),
                        zero_point.as_ref().map(|zp| zp.view()),
                        *axis,
                    );
                    assert_eq!(result, *expected);

                    // Re-quantize the result, and we should get back to the
                    // input.
                    if let Ok(dequant) = result {
                        let requantized = quantize_linear(
                            &pool,
                            dequant.view(),
                            scale.view(),
                            zero_point.as_ref().map(|zp| zp.view()),
                            *axis,
                        )
                        .unwrap();
                        assert_eq!(requantized, *input);
                    }
                }
                _ => panic!("unsupported quantized type"),
            };
        })
    }

    #[test]
    fn test_quantize_linear_invalid_zero_point() {
        #[derive(Debug)]
        struct Case {
            zero_point: Tensor<u8>,
        }

        let cases = [
            // Zero point shorter than the quantization axis
            Case {
                zero_point: Tensor::from([1u8, 2]),
            },
            // Zero point longer than the quantization axis
            Case {
                zero_point: Tensor::from([1u8, 2, 3, 4]),
            },
        ];

        cases.test_each(|case| {
            let pool = BufferPool::new();
            let input = Tensor::from([[1., 2., 3.], [4., 5., 6.]]);
            let scale = Tensor::from([0.5, 1., 2.]);
            let result = quantize_linear(
                &pool,
                input.view(),
                scale.view(),
                Some(case.zero_point.view()),
                1,
            );
            assert_eq!(
                result,
                Err(OpError::incompatible_input_shapes(
                    "zero_point length does not match size of quantization axis"
                ))
            );
        })
    }

    #[test]
    fn test_quantize_linear_saturation_and_nan() {
        let pool = BufferPool::new();
        let values = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1e10,
            -1e10,
            0.25,
            0.75,
            -0.25,
            63.75,
            -64.3,
            120.,
            -120.,
        ];
        let scale = 0.5;

        // Quantize with per-tensor and per-axis scales, from non-contiguous
        // inputs and, if `check_contiguous` is true, contiguous inputs.
        fn check<T: super::QuantizedType + rten_tensor::Scalar + PartialEq + std::fmt::Debug>(
            pool: &BufferPool,
            values: &[f32],
            scale: f32,
            zero_point: T,
            check_contiguous: bool,
            reference: impl Fn(f32) -> T,
        ) where
            for<'a> TensorView<'a, T>: Into<crate::value::ValueView<'a>>,
            Tensor<T>: TryFrom<Value>,
        {
            let input = Tensor::from(values.to_vec());
            let expected = input.map(|&x| reference(x));
            let scale_scalar = Tensor::from(scale);
            let zp_scalar = Tensor::from(zero_point);

            if check_contiguous {
                let result = quantize_linear(
                    pool,
                    input.view(),
                    scale_scalar.view(),
                    Some(zp_scalar.view()),
                    0,
                )
                .unwrap();
                assert_eq!(result, expected);
            }

            let input_2d = Tensor::from_data(&[2, values.len() / 2], values.to_vec());
            let input_t = input_2d.transposed();
            let expected_t = input_t.map(|&x| reference(x));
            let result = quantize_linear(
                pool,
                input_t.view(),
                scale_scalar.view(),
                Some(zp_scalar.view()),
                0,
            )
            .unwrap();
            assert_eq!(result, expected_t);

            let scale_vec = Tensor::from(vec![scale; values.len() / 2]);
            let zp_vec = Tensor::from(vec![zero_point; values.len() / 2]);
            let result =
                quantize_linear(pool, input_t, scale_vec.view(), Some(zp_vec.view()), 0).unwrap();
            assert_eq!(result, expected_t);
        }

        let zp_i8 = 3i8;
        check(&pool, &values, scale, zp_i8, true, |x| {
            ((x / scale).round_ties_even() + zp_i8 as f32) as i8
        });
        // Contiguous `u8` inputs use a SIMD kernel which handles NaN and
        // out-of-range values differently.
        let zp_u8 = 130u8;
        check(&pool, &values, scale, zp_u8, false, |x| {
            ((x / scale).round_ties_even() + zp_u8 as f32) as u8
        });
    }

    #[test]
    fn test_dynamic_quantize_linear() {
        #[derive(Debug)]
        struct Case {
            input: Tensor<f32>,
            max_error: f32,
        }

        let cases = [
            // Inputs centered around zero. Zero point should be ~0.
            Case {
                input: [-2., -1., 0., 1., 2.].into(),
                max_error: 0.01,
            },
            // Positive inputs.
            Case {
                input: [1., 2., 3., 4., 5.].into(),
                max_error: 0.01,
            },
            // Negative inputs.
            Case {
                input: [-1., -2., -3., -4., -5.].into(),
                max_error: 0.01,
            },
            // Small input values
            Case {
                input: Tensor::arange(-0.1, 0.1, Some(0.01)),
                max_error: 0.001,
            },
            // All values equal (positive)
            Case {
                input: Tensor::from([234.56]),
                max_error: 0.,
            },
            // All values equal (negative)
            Case {
                input: Tensor::from([-234.56]),
                max_error: 0.,
            },
            // Empty tensor
            Case {
                input: Tensor::zeros(&[0]),
                max_error: 0.,
            },
        ];

        cases.test_each(|case| {
            let Case { input, max_error } = case;

            let pool = BufferPool::new();

            // Quantize input.
            let output = dynamic_quantize_linear::<u8>(&pool, input.view()).unwrap();
            assert_eq!(output.quantized.shape(), input.shape());
            let zero_point = *output.zero_point.item().unwrap();
            let scale = *output.scale.item().unwrap();

            // Dequantize the results and check the value is close enough to
            // the inputs.
            let dequantized = output
                .quantized
                .map(|&q| (q as i32 - zero_point as i32) as f32 * scale);
            expect_equal_with_tolerance(&dequantized, input, *max_error, *max_error).unwrap();
        })
    }
}
