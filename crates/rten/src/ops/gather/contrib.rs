//! ONNX Runtime contrib gather operators.

use std::mem::MaybeUninit;

use rten_parallel::par_init_chunks;
use rten_shape_inference::ops as shape_ops;
use rten_tensor::prelude::*;
use rten_tensor::{AssumeInit, Tensor, TensorView};

use crate::buffer_pool::{AutoReturn, BufferPool};
use crate::infer_shapes::{InferShapes, impl_infer_shapes};
use crate::operator::{
    IntoOpResult, OpError, OpRunContext, Operator, OutputList, OutputType, OutputTypeList,
    OutputTypesContext,
};
use crate::ops::quantize::Dequantize;
use crate::ops::{resolve_axis, try_resolve_index};
use crate::value::{DataType, ValueType};

/// Extract the `index`th `bits`-sized element from a byte.
///
/// Elements are packed with the first element in the lowest-order bits.
fn unpack(byte: u8, index: usize, bits: usize) -> i32 {
    let mask = (1 << bits) - 1;
    ((byte as usize >> (index * bits)) & mask) as i32
}

/// Dequantize one block of `BITS`-wide elements packed into `block_bytes`.
///
/// This initializes all elements of `out`.
fn dequantize_block<const BITS: usize>(
    out: &mut [MaybeUninit<f32>],
    block_bytes: &[u8],
    scale: f32,
    zero_point: i32,
) {
    let components = 8 / BITS;
    assert_eq!(out.len(), block_bytes.len() * components);

    for (out_chunk, &byte) in out.chunks_exact_mut(components).zip(block_bytes) {
        for (i, out) in out_chunk.iter_mut().enumerate() {
            let quantized = unpack(byte, i, BITS);
            out.write(quantized.dequantize(scale, zero_point));
        }
    }
}

/// Dequantize a lane of `BITS`-wide elements packed into `data`.
///
/// Each block of `block_size` elements has its own scale and zero point.
/// `zero_points` is packed in the same way as `data`. If `zero_points` is
/// `None`, the zero point is `1 << (BITS - 1)`.
fn dequantize_lane<'a, const BITS: usize>(
    out: &'a mut [MaybeUninit<f32>],
    data: &[u8],
    block_size: usize,
    scales: &[f32],
    zero_points: Option<&[u8]>,
) -> &'a mut [f32] {
    let components = 8 / BITS;
    let n_blocks = out.len().div_ceil(block_size);
    assert_eq!(out.len(), data.len() * components);
    assert_eq!(scales.len(), n_blocks);
    if let Some(zero_points) = zero_points {
        assert_eq!(zero_points.len(), n_blocks.div_ceil(components));
    }

    let mut n_init = 0;
    for (block, (out_block, &scale)) in out.chunks_mut(block_size).zip(scales).enumerate() {
        let zero_point = zero_points
            .map(|zp| unpack(zp[block / components], block % components, BITS))
            .unwrap_or(1 << (BITS - 1));
        let start = block * block_size / components;
        let block_bytes = &data[start..][..out_block.len() / components];
        dequantize_block::<BITS>(out_block, block_bytes, scale, zero_point);
        n_init += out_block.len();
    }

    // Safety: Every element of `out` was initialized by calls to
    // `dequantize_block` above.
    assert_eq!(n_init, out.len());
    unsafe { out.assume_init() }
}

fn gather_block_quantized(
    pool: &BufferPool,
    data: TensorView<u8>,
    indices: TensorView<i32>,
    scales: TensorView<f32>,
    zero_points: Option<TensorView<u8>>,
    bits: usize,
    block_size: usize,
    gather_axis: isize,
    quantize_axis: isize,
) -> Result<Tensor<f32>, OpError> {
    let dequantize_lane = match bits {
        2 => dequantize_lane::<2>,
        4 => dequantize_lane::<4>,
        8 => dequantize_lane::<8>,
        _ => return Err(OpError::unsupported_value("`bits` must be 2, 4 or 8")),
    };

    // Number of quantized elements packed into each byte of `data` and
    // `zero_points`.
    let components = 8 / bits;

    if block_size < 16 || !block_size.is_power_of_two() {
        return Err(OpError::unsupported_value(
            "`block_size` must be a power of 2 and at least 16",
        ));
    }

    let ndim = data.ndim();
    if ndim < 2 {
        return Err(OpError::invalid_value("`data` must have at least 2 dims"));
    }
    let gather_axis = resolve_axis(ndim, gather_axis)?;
    let quantize_axis = resolve_axis(ndim, quantize_axis)?;

    // We currently only support gathering along the first axis and quantizing
    // along the last axis. ONNX Runtime has the same limitation.
    if gather_axis != 0 {
        return Err(OpError::unsupported_value(
            "Only `gather_axis` of 0 is supported",
        ));
    }
    if quantize_axis != ndim - 1 {
        return Err(OpError::unsupported_value(
            "Only `quantize_axis` of -1 is supported",
        ));
    }

    // Packed bytes and dequantized elements in each lane along the
    // quantize axis.
    let packed_lane_len = data.size(ndim - 1);
    let lane_len = packed_lane_len * components;
    let n_blocks = lane_len.div_ceil(block_size);

    // Return true if `shape` matches `data` in all but the last dim, which
    // has size `last`.
    let matches_data_lanes = |shape: &[usize], last: usize| {
        shape.split_last() == Some((&last, &data.shape()[..ndim - 1]))
    };

    if !matches_data_lanes(scales.shape(), n_blocks) {
        return Err(OpError::incompatible_input_shapes(
            "`scales` shape does not match quantization blocks in `data`",
        ));
    }

    // Zero points are packed along the last axis in the same way as `data`.
    let zp_lane_len = n_blocks.div_ceil(components);
    if let Some(zero_points) = &zero_points
        && !matches_data_lanes(zero_points.shape(), zp_lane_len)
    {
        return Err(OpError::incompatible_input_shapes(
            "`zero_points` shape does not match `scales` shape",
        ));
    }

    let out_shape: Vec<usize> = indices
        .shape()
        .iter()
        .chain(&data.shape()[1..ndim - 1])
        .copied()
        .chain([lane_len])
        .collect();

    let data = data.to_contiguous_in(pool).auto_return(pool);
    let scales = scales.to_contiguous_in(pool).auto_return(pool);
    let zero_points = zero_points.map(|zp| zp.to_contiguous_in(pool).auto_return(pool));

    let data_slice = data.data();
    let scales_slice = scales.data();
    let zp_slice = zero_points.as_ref().map(|zp| zp.data());

    let lanes_per_entry: usize = data.shape()[1..ndim - 1].iter().product();

    let axis_size = data.size(0);
    let indices: Vec<usize> = indices
        .iter()
        .map(|&index| try_resolve_index(axis_size, index))
        .collect::<Result<_, _>>()?;

    // Dequantize each output lane in parallel.
    let out_len = out_shape.iter().product();
    let output = par_init_chunks(
        pool.alloc(out_len),
        out_len,
        lane_len,
        |chunk_idx, out_lane| {
            let index = indices[chunk_idx / lanes_per_entry];
            let lane = index * lanes_per_entry + chunk_idx % lanes_per_entry;

            dequantize_lane(
                out_lane,
                &data_slice[lane * packed_lane_len..][..packed_lane_len],
                block_size,
                &scales_slice[lane * n_blocks..][..n_blocks],
                zp_slice.map(|zp| &zp[lane * zp_lane_len..][..zp_lane_len]),
            )
        },
    );

    Ok(Tensor::from_data(&out_shape, output))
}

/// Gather from a tensor quantized block-wise along one axis, dequantizing
/// the gathered data.
///
/// See https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.GatherBlockQuantized.
#[derive(Debug)]
pub struct GatherBlockQuantized {
    /// Number of bits used to quantize each element of `data`. Must be 2,
    /// 4 or 8.
    pub bits: usize,

    /// Number of consecutive elements along the quantize axis which share
    /// a scale and zero point.
    pub block_size: usize,

    /// Axis of `data` along which to gather.
    pub gather_axis: isize,

    /// Axis of `data` along which elements are quantized block-wise.
    pub quantize_axis: isize,
}

impl Operator for GatherBlockQuantized {
    fn name(&self) -> &str {
        "GatherBlockQuantized"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(4)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let inputs = ctx.inputs();
        let data: TensorView<u8> = inputs.require_as(0)?;
        let indices: TensorView<i32> = inputs.require_as(1)?;
        let scales: TensorView<f32> = inputs.require_as(2)?;
        let zero_points: Option<TensorView<u8>> = inputs.get_as(3)?;

        gather_block_quantized(
            ctx.pool(),
            data,
            indices,
            scales,
            zero_points,
            self.bits,
            self.block_size,
            self.gather_axis,
            self.quantize_axis,
        )
        .into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::Fixed(ValueType::Tensor(DataType::Float))].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(self)
    }
}

impl_infer_shapes!(
    GatherBlockQuantized,
    op,
    shape_ops::GatherBlockQuantized {
        gather_axis: op.gather_axis as i32,
        bits: op.bits as i32,
    }
);

#[cfg(test)]
mod tests {
    use rten_tensor::Tensor;
    use rten_tensor::prelude::*;
    use rten_testing::TestCases;

    use crate::operator::{InputList, OpError, OperatorExt};
    use crate::ops::invalid_index_err;

    use super::GatherBlockQuantized;

    /// Pack rows of 4-bit elements into bytes, two elements per byte with the
    /// first element in the low-order bits.
    fn pack_4bit<const N: usize>(rows: &[[u8; N]]) -> Tensor<u8> {
        let data: Vec<u8> = rows
            .iter()
            .flat_map(|row| {
                let (pairs, rest) = row.as_chunks::<2>();
                assert!(rest.is_empty());
                pairs
            })
            .map(|&[lo, hi]| {
                assert!(lo < 16 && hi < 16);
                lo | (hi << 4)
            })
            .collect();
        Tensor::from_data(&[rows.len(), N / 2], data)
    }

    #[test]
    fn test_gather_block_quantized() {
        #[derive(Debug)]
        struct Case {
            bits: usize,
            block_size: usize,
            gather_axis: isize,
            quantize_axis: isize,
            data: Tensor<u8>,
            indices: Tensor<i32>,
            scales: Tensor<f32>,
            zero_points: Option<Tensor<u8>>,
            expected: Result<Tensor<f32>, OpError>,
        }

        // Default inputs and attributes, which most cases override only a few
        // fields of.
        let base = || Case {
            bits: 4,
            block_size: 16,
            gather_axis: 0,
            quantize_axis: 1,
            data: pack_4bit(&[[1, 2, 3, 4], [7, 8, 9, 10], [15, 15, 0, 0]]),
            indices: [0].into(),
            scales: [[0.5], [1.0], [2.0]].into(),
            zero_points: None,
            expected: Ok(Tensor::zeros(&[0])),
        };

        let cases = [
            // 4-bit data with zero points. Also uses a negative quantize_axis.
            Case {
                quantize_axis: -1,
                indices: [[0, 2]].into(),
                zero_points: Some(pack_4bit(&[[2, 0], [8, 0], [0, 0]])),
                expected: Ok([[[-0.5, 0., 0.5, 1.], [30., 30., 0., 0.]]].into()),
                ..base()
            },
            // 4-bit data without zero points (default is 8), negative index.
            Case {
                indices: [-1].into(),
                expected: Ok([[14., 14., -16., -16.]].into()),
                ..base()
            },
            // Multiple blocks per lane, with the zero points for adjacent
            // blocks packed into one byte. Scalar indices.
            Case {
                data: pack_4bit(&[[0; 32]]),
                indices: Tensor::from(0),
                scales: [[1.0, 2.0]].into(),
                zero_points: Some(pack_4bit(&[[1, 2]])),
                expected: Ok(Tensor::from_data(
                    &[32],
                    [vec![-1.0f32; 16], vec![-4.0; 16]].concat(),
                )),
                ..base()
            },
            // Lane length is not a multiple of the block size, so the last
            // block is shorter than the others.
            Case {
                data: pack_4bit(&[std::array::from_fn::<u8, 20, _>(|i| (i % 16) as u8)]),
                scales: [[1.0, 2.0]].into(),
                expected: Ok(Tensor::from_data(
                    &[1, 20],
                    (0..20)
                        .map(|i| {
                            let scale = if i < 16 { 1. } else { 2. };
                            ((i % 16) as f32 - 8.) * scale
                        })
                        .collect::<Vec<_>>(),
                )),
                ..base()
            },
            // 3D data, where each gathered entry contains multiple lanes along
            // the quantize axis.
            Case {
                quantize_axis: 2,
                data: pack_4bit(&[[1, 2, 3, 4], [5, 6, 7, 8], [0, 0, 0, 0], [15, 15, 15, 15]])
                    .into_shape([2, 2, 2].as_slice()),
                indices: [1].into(),
                scales: Tensor::from([[[1.0], [2.0]], [[0.5], [1.0]]]),
                expected: Ok(Tensor::from([[[-4., -4., -4., -4.], [7., 7., 7., 7.]]])),
                ..base()
            },
            // 8-bit data. Elements are not packed and the default zero point
            // is 128.
            Case {
                bits: 8,
                data: Tensor::from_data(&[1, 16], (0..16u8).collect::<Vec<_>>()),
                scales: [[2.0]].into(),
                expected: Ok(Tensor::from_data(
                    &[1, 16],
                    (0..16).map(|i| (i as f32 - 128.) * 2.).collect::<Vec<_>>(),
                )),
                ..base()
            },
            // 2-bit data. Each byte packs four elements and the default zero
            // point is 2.
            Case {
                bits: 2,
                data: Tensor::from([[0xE4u8, 0xE4, 0x00, 0xFF]]),
                scales: [[1.0]].into(),
                expected: Ok(Tensor::from([[
                    -2., -1., 0., 1., -2., -1., 0., 1., -2., -2., -2., -2., 1., 1., 1., 1.,
                ]])),
                ..base()
            },
            // Empty entries, so the output has no elements.
            Case {
                data: Tensor::zeros(&[3, 0]),
                scales: Tensor::zeros(&[3, 0]),
                expected: Ok(Tensor::zeros(&[1, 0])),
                ..base()
            },
            // Out-of-range index.
            Case {
                indices: [3].into(),
                expected: Err(invalid_index_err(3, 3)),
                ..base()
            },
            // Out-of-range index with an empty output. Indices are validated
            // even though there is nothing to dequantize.
            Case {
                data: Tensor::zeros(&[3, 0]),
                indices: [3].into(),
                scales: Tensor::zeros(&[3, 0]),
                expected: Err(invalid_index_err(3, 3)),
                ..base()
            },
            // Scales shape does not match quantization blocks.
            Case {
                scales: [[0.5, 1.0], [1.0, 1.0], [2.0, 1.0]].into(),
                expected: Err(OpError::incompatible_input_shapes(
                    "`scales` shape does not match quantization blocks in `data`",
                )),
                ..base()
            },
            // Zero points shape does not match scales shape.
            Case {
                zero_points: Some(pack_4bit(&[[2, 0, 0, 0], [8, 0, 0, 0], [0, 0, 0, 0]])),
                expected: Err(OpError::incompatible_input_shapes(
                    "`zero_points` shape does not match `scales` shape",
                )),
                ..base()
            },
            // Unsupported gather axis.
            Case {
                gather_axis: 1,
                quantize_axis: 0,
                expected: Err(OpError::unsupported_value(
                    "Only `gather_axis` of 0 is supported",
                )),
                ..base()
            },
            // Unsupported quantize axis.
            Case {
                quantize_axis: 0,
                expected: Err(OpError::unsupported_value(
                    "Only `quantize_axis` of -1 is supported",
                )),
                ..base()
            },
            // Unsupported block size.
            Case {
                block_size: 8,
                expected: Err(OpError::unsupported_value(
                    "`block_size` must be a power of 2 and at least 16",
                )),
                ..base()
            },
            // Unsupported bits.
            Case {
                bits: 3,
                expected: Err(OpError::unsupported_value("`bits` must be 2, 4 or 8")),
                ..base()
            },
        ];

        cases.test_each(|case| {
            let op = GatherBlockQuantized {
                bits: case.bits,
                block_size: case.block_size,
                gather_axis: case.gather_axis,
                quantize_axis: case.quantize_axis,
            };
            let mut inputs: InputList =
                (case.data.view(), case.indices.view(), case.scales.view()).into();
            inputs.push_optional(case.zero_points.as_ref().map(|zp| zp.view()));
            let result: Result<Tensor<f32>, OpError> = op.run_simple(inputs);
            assert_eq!(result, case.expected);
        });
    }
}
