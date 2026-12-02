use rten_base::bit_set::BitSet;
use rten_tensor::prelude::*;
use rten_tensor::{Tensor, TensorView};

use crate::buffer_pool::BufferPool;
use crate::infer_shapes::InferShapes;
use crate::operator::{
    InPlaceInputs, InputList, IntoOpResult, OpError, OpRunContext, Operator, OutputList,
    OutputType, OutputTypeList, OutputTypesContext,
};
use crate::ops::split::SplitSizes;
use crate::ops::split::split;
use crate::ops::{Concat, map_value_view, map_view_as_bits, resolve_axis, resolve_index};
use crate::value::{DataType, Sequence, SequenceBits, Value, ValueType, ValueView};

/// Resolve a sequence position in `[-len, len)` to an index in `[0, len)`.
fn try_resolve_position(len: usize, pos: i32) -> Result<usize, OpError> {
    resolve_index(len, pos as isize).ok_or_else(|| {
        OpError::invalid_value(format!(
            "Sequence position {} is out of range. Must be in [{}, {})",
            pos,
            -(len as isize),
            len
        ))
    })
}

#[derive(Debug)]
pub struct SequenceEmpty {
    pub dtype: Option<DataType>,
}

impl Operator for SequenceEmpty {
    fn name(&self) -> &str {
        "SequenceEmpty"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(0)
    }

    fn run(&self, _ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let dtype = self.dtype.unwrap_or(DataType::Float);
        Value::from(Sequence::new(dtype)).into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        let dtype = self.dtype.unwrap_or(DataType::Float);
        Some([OutputType::Fixed(ValueType::Sequence(dtype))].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        // Shape inference does not support sequence types yet.
        None
    }
}

#[derive(Debug)]
pub struct SequenceAt {}

impl Operator for SequenceAt {
    fn name(&self) -> &str {
        "SequenceAt"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(2)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let seq: &Sequence = ctx.inputs().require_as(0)?;
        let pos: i32 = ctx.inputs().require_as(1)?;
        let pos = try_resolve_position(seq.len(), pos)?;
        seq.at(pos)
            .unwrap()
            .to_owned_in(ctx.pool())
            .into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::ElementTypeOfInputSequence(0)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        // Shape inference does not support sequence types yet.
        None
    }
}

#[derive(Debug)]
pub struct SequenceConstruct {}

impl Operator for SequenceConstruct {
    fn name(&self) -> &str {
        "SequenceConstruct"
    }

    fn max_inputs(&self) -> Option<usize> {
        None
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let first = ctx.inputs().require(0)?;
        let rest = ctx.inputs().iter().flatten().skip(1);

        // Share code between types with the same element size.
        let sequence = map_view_as_bits!(first, first, dtype, {
            let mut items = Vec::with_capacity(ctx.inputs().len());
            items.push(first.to_tensor_in(ctx.pool()));

            for value in rest {
                let tensor = value.bits_as(dtype).map_err(OpError::CastFailed)?;
                items.push(tensor.to_tensor_in(ctx.pool()));
            }

            Ok::<_, OpError>(SequenceBits::into_sequence(items, dtype))
        })?;

        Value::from(sequence).into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::SequenceWithElementTypeOfInput(0)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        // Shape inference does not support sequence types yet.
        None
    }
}

fn sequence_erase(mut seq: Sequence, pos: Option<i32>) -> Result<Sequence, OpError> {
    let Some(max_index) = seq.len().checked_sub(1) else {
        return Err(OpError::invalid_value(
            "Cannot remove element from empty sequence",
        ));
    };

    let pos = pos
        .map(|pos| try_resolve_position(seq.len(), pos))
        .transpose()?
        .unwrap_or(max_index);

    seq.remove(pos).unwrap();

    Ok(seq)
}

#[derive(Debug)]
pub struct SequenceErase {}

impl Operator for SequenceErase {
    fn name(&self) -> &str {
        "SequenceErase"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(2)
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        BitSet::from_indices([0])
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let seq: &Sequence = ctx.inputs().require_as(0)?;
        let pos: Option<i32> = ctx.inputs().get_as(1)?;
        sequence_erase(seq.clone(), pos)
            .map(Value::from)
            .into_op_result()
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        let seq: Sequence = in_place.into_single().try_into()?;
        let pos: Option<i32> = ctx.inputs().get_as(1)?;
        sequence_erase(seq, pos).map(Value::from).into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::CopyFromInput(0)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        // Shape inference does not support sequence types yet.
        None
    }
}

fn sequence_insert(
    pool: &BufferPool,
    mut seq: Sequence,
    pos: Option<i32>,
    val: ValueView,
) -> Result<Sequence, OpError> {
    let ValueType::Tensor(val_dtype) = val.dtype() else {
        return Err(OpError::invalid_value("expected input to be a tensor"));
    };

    if seq.dtype() != val_dtype {
        return Err(OpError::invalid_value(
            "Tensor type does not match sequence type",
        ));
    }
    let pos = pos
        .map(|pos| try_resolve_position(seq.len() + 1, pos))
        .transpose()?
        .unwrap_or(seq.len());

    seq.insert(pos, val.to_owned_in(pool)).unwrap();

    Ok(seq)
}

#[derive(Debug)]
pub struct SequenceInsert {}

impl Operator for SequenceInsert {
    fn name(&self) -> &str {
        "SequenceInsert"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(3)
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        BitSet::from_indices([0])
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let seq: &Sequence = ctx.inputs().require_as(0)?;
        let value = ctx.inputs().require(1)?;
        let pos: Option<i32> = ctx.inputs().get_as(2)?;
        sequence_insert(ctx.pool(), seq.clone(), pos, value)
            .map(Value::from)
            .into_op_result()
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        let seq: Sequence = in_place.into_single().try_into()?;
        let value = ctx.inputs().require(1)?;
        let pos: Option<i32> = ctx.inputs().get_as(2)?;
        sequence_insert(ctx.pool(), seq, pos, value)
            .map(Value::from)
            .into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::CopyFromInput(0)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        // Shape inference does not support sequence types yet.
        None
    }
}

#[derive(Debug)]
pub struct SequenceLength {}

impl Operator for SequenceLength {
    fn name(&self) -> &str {
        "SequenceLength"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(1)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let seq: &Sequence = ctx.inputs().require_as(0)?;
        let len = seq.len() as i32;
        Tensor::from(len).into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::Fixed(ValueType::Tensor(DataType::Int32))].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        // Shape inference does not support sequence types yet.
        None
    }
}

#[derive(Debug)]
pub struct ConcatFromSequence {
    pub axis: i32,
    pub new_axis: bool,
}

impl Operator for ConcatFromSequence {
    fn name(&self) -> &str {
        "ConcatFromSequence"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(1)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let seq: &Sequence = ctx.inputs().require_as(0)?;

        // Prepare inputs for Concat op.
        //
        // The spec requires that all inputs must have the same shape, except
        // for the axis along which concatenation is happening. Here we rely
        // on the Concat op to check this.
        let values: Result<Vec<ValueView>, OpError> = seq
            .iter()
            .map(|value| {
                // The Concat op only supports concatenating on an existing axis, so
                // if `new_axis` is set, add a 1-sized axis to each of the values.
                if self.new_axis {
                    let resolved_axis = resolve_axis(value.ndim() + 1, self.axis as isize)?;
                    map_value_view!(value, tensor, {
                        let mut tensor = tensor;
                        tensor.insert_axis(resolved_axis);
                        Ok(tensor.into())
                    })
                } else {
                    Ok(value)
                }
            })
            .collect();
        let values = values?;

        // Execute Concat op
        let concat_op = Concat {
            axis: self.axis as isize,
        };
        let concat_inputs = InputList::from(&values);
        let concat_ctx = ctx.with_new_inputs(&concat_inputs);
        concat_op.run(&concat_ctx)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::ElementTypeOfInputSequence(0)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        // Shape inference does not support sequence types yet.
        None
    }
}

#[derive(Debug)]
pub struct SplitToSequence {
    pub axis: i32,
    pub keep_dims: bool,
}

impl Operator for SplitToSequence {
    fn name(&self) -> &str {
        "SplitToSequence"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(2)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let input = ctx.inputs().require(0)?;
        let splits: Option<TensorView<i32>> = ctx.inputs().get_as(1)?;
        let axis = resolve_axis(input.ndim(), self.axis as isize)?;

        let split_sizes = if let Some(splits) = &splits {
            // Check both `ndim` and `item` because `item` only checks if tensor
            // has exactly one element.
            match (splits.ndim(), splits.item()) {
                (0, Some(&size)) => {
                    if size >= 1 {
                        SplitSizes::Size(size)
                    } else {
                        return Err(OpError::invalid_value("Split size must be >= 1"));
                    }
                }
                (1, _) => SplitSizes::Sizes(splits.nd_view()),
                _ => {
                    return Err(OpError::invalid_value(
                        "Split size must be scalar or vector",
                    ));
                }
            }
        } else {
            SplitSizes::Size(1)
        };

        // `keep_dim` is ignored if the split input is set. The dimension can
        // only be removed if it has size 1, which is true when split is unset.
        let keep_dim = if splits.is_none() {
            self.keep_dims
        } else {
            true
        };

        // Share code between types with the same element size.
        let sequence = map_view_as_bits!(input, input, dtype, {
            split(ctx.pool(), input, self.axis as isize, split_sizes).map(|mut pieces| {
                if !keep_dim {
                    for item in &mut pieces {
                        item.remove_axis(axis);
                    }
                }
                SequenceBits::into_sequence(pieces, dtype)
            })
        })?;

        Value::from(sequence).into_op_result()
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::SequenceWithElementTypeOfInput(0)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        // Shape inference does not support sequence types yet.
        None
    }
}

#[cfg(test)]
mod tests {
    use rten_tensor::Tensor;
    use rten_tensor::prelude::*;
    use rten_testing::TestCases;

    use super::{
        ConcatFromSequence, SequenceAt, SequenceConstruct, SequenceEmpty, SequenceErase,
        SequenceInsert, SequenceLength, SplitToSequence,
    };
    use crate::operator::{InputList, OpError, OperatorExt};
    use crate::value::{DataType, Sequence, TryFromValueError, Value, ValueType, ValueView};

    #[test]
    fn test_sequence_empty() {
        #[derive(Debug)]
        struct Case {
            dtype: Option<DataType>,
            expected: DataType,
        }

        let cases = [
            Case {
                dtype: None,
                expected: DataType::Float,
            },
            Case {
                dtype: Some(DataType::Int32),
                expected: DataType::Int32,
            },
        ];

        cases.test_each(|case| {
            let op = SequenceEmpty { dtype: case.dtype };
            let value: Sequence = op.run_simple(InputList::default()).unwrap();
            assert_eq!(value.dtype(), case.expected);
            assert_eq!(value.len(), 0);
        });
    }

    #[test]
    fn test_sequence_at() {
        #[derive(Debug)]
        struct Case {
            seq: Sequence,
            pos: i32,
            expected: Result<Value, OpError>,
        }

        let cases = [
            // Positive index
            Case {
                seq: [1., 2.].map(Tensor::from).into(),
                pos: 0,
                expected: Ok(Tensor::from(1.).into()),
            },
            // Negative index
            Case {
                seq: [1., 2.].map(Tensor::from).into(),
                pos: -1,
                expected: Ok(Tensor::from(2.).into()),
            },
            // Out-of-bounds index
            Case {
                seq: [1., 2.].map(Tensor::from).into(),
                pos: 2,
                expected: Err(OpError::invalid_value(
                    "Sequence position 2 is out of range. Must be in [-2, 2)",
                )),
            },
        ];

        cases.test_each(|case| {
            let op = SequenceAt {};
            let seq = ValueView::Sequence(&case.seq);
            let pos = Tensor::from(case.pos);
            let value = op.run_simple((seq, pos.view()));
            assert_eq!(value, case.expected);
        });
    }

    #[test]
    fn test_sequence_construct() {
        #[derive(Debug)]
        struct Case {
            values: Vec<Value>,
            expected: Result<Sequence, OpError>,
        }

        let cases = [
            Case {
                values: [Tensor::from(1i32)].map(Value::from).into(),
                expected: Ok(Sequence::from([Tensor::from(1i32)])),
            },
            Case {
                values: [Tensor::from(1.0), Tensor::from([2.0, 3.0])]
                    .map(Value::from)
                    .into(),
                expected: Ok(Sequence::from([
                    Tensor::from(1.0),
                    Tensor::from([2.0, 3.0]),
                ])),
            },
            Case {
                values: [Tensor::from(1u8), Tensor::from([2u8, 3])]
                    .map(Value::from)
                    .into(),
                expected: Ok(Sequence::from([Tensor::from(1u8), Tensor::from([2u8, 3])])),
            },
            // Types with the same element size.
            Case {
                values: [
                    Value::from(Tensor::from(1i8)),
                    Value::from(Tensor::from(1u8)),
                ]
                .into(),
                expected: Err(OpError::CastFailed(TryFromValueError::WrongType {
                    actual: ValueType::Tensor(DataType::UInt8),
                    expected: ValueType::Tensor(DataType::Int8),
                })),
            },
            // We need at least one input to know what kind of sequence to
            // construct.
            Case {
                values: [].into(),
                expected: Err(OpError::MissingInputs),
            },
            Case {
                values: [
                    Value::from(Tensor::from(1i32)),
                    Value::from(Tensor::from(1.0)),
                ]
                .into(),
                expected: Err(OpError::CastFailed(TryFromValueError::WrongType {
                    actual: ValueType::Tensor(DataType::Float),
                    expected: ValueType::Tensor(DataType::Int32),
                })),
            },
        ];

        cases.test_each(|case| {
            let op = SequenceConstruct {};
            let mut inputs = InputList::new();
            for value in &case.values {
                inputs.push(value.as_view());
            }
            let result: Result<Sequence, _> = op.run_simple(inputs);
            assert_eq!(result, case.expected);
        });
    }

    #[test]
    fn test_sequence_erase() {
        #[derive(Debug)]
        struct Case {
            seq: Sequence,
            pos: Option<i32>,
            expected: Result<Sequence, OpError>,
        }

        let test_seq: Sequence = [1., 2., 3.].map(Tensor::from).into();

        let cases = [
            // Removal via explicit position
            Case {
                seq: test_seq.clone(),
                pos: Some(0),
                expected: Ok([2., 3.].map(Tensor::from).into()),
            },
            // Removal via implicit position
            Case {
                seq: test_seq.clone(),
                pos: None,
                expected: Ok([1., 2.].map(Tensor::from).into()),
            },
            // Removal from non-empty sequence with invalid position
            Case {
                seq: test_seq.clone(),
                pos: Some(5),
                expected: Err(OpError::invalid_value(
                    "Sequence position 5 is out of range. Must be in [-3, 3)",
                )),
            },
            // Removal from empty sequence
            Case {
                seq: Sequence::new(DataType::Int32),
                pos: None,
                expected: Err(OpError::invalid_value(
                    "Cannot remove element from empty sequence",
                )),
            },
        ];

        cases.test_each(|case| {
            let op = SequenceErase {};
            let seq = ValueView::Sequence(&case.seq);
            let pos = case.pos.map(Tensor::from);
            let inputs = InputList::from_iter([Some(seq), pos.as_ref().map(|p| p.view().into())]);
            let new_seq: Result<Sequence, OpError> = op.run_simple(inputs);
            assert_eq!(new_seq, case.expected);
        });
    }

    #[test]
    fn test_sequence_insert() {
        #[derive(Debug)]
        struct Case {
            seq: Sequence,
            pos: Option<i32>,
            value: Value,
            expected: Result<Sequence, OpError>,
        }

        let test_seq: Sequence = [1., 2.].map(Tensor::from).into();
        let test_seq_extended: Sequence = [1., 2., 3.].map(Tensor::from).into();

        let cases = [
            // Insert at start
            Case {
                seq: test_seq.clone(),
                pos: Some(0),
                value: Tensor::from(0.).into(),
                expected: Ok([0., 1., 2.].map(Tensor::from).into()),
            },
            // Insert at end via explicit positive position.
            Case {
                seq: test_seq.clone(),
                pos: Some(2),
                value: Tensor::from(3.).into(),
                expected: Ok(test_seq_extended.clone()),
            },
            // Insert at end via explicit negative position.
            Case {
                seq: test_seq.clone(),
                pos: Some(-1),
                value: Tensor::from(3.).into(),
                expected: Ok(test_seq_extended.clone()),
            },
            // Insert at end via implicit position.
            Case {
                seq: test_seq.clone(),
                pos: None,
                value: Tensor::from(3.).into(),
                expected: Ok(test_seq_extended.clone()),
            },
            // Out-of-bounds index
            Case {
                seq: [1., 2.].map(Tensor::from).into(),
                pos: Some(5),
                value: Tensor::from(3.).into(),
                expected: Err(OpError::invalid_value(
                    "Sequence position 5 is out of range. Must be in [-3, 3)",
                )),
            },
            // Data type mismatch
            Case {
                seq: [1., 2.].map(Tensor::from).into(),
                pos: Some(2),
                value: Tensor::from(3i32).into(),
                expected: Err(OpError::invalid_value(
                    "Tensor type does not match sequence type",
                )),
            },
        ];

        cases.test_each(|case| {
            let op = SequenceInsert {};
            let seq = ValueView::Sequence(&case.seq);
            let pos = case.pos.map(Tensor::from);
            let inputs = InputList::from_iter([
                Some(seq),
                Some(case.value.as_view()),
                pos.as_ref().map(|p| p.view().into()),
            ]);
            let new_seq: Result<Sequence, OpError> = op.run_simple(inputs);
            assert_eq!(new_seq, case.expected);
        });
    }

    #[test]
    fn test_sequence_length() {
        let op = SequenceLength {};
        let seq = Value::from(Sequence::from([1i32, 2, 3].map(Tensor::from)));
        let result: Tensor<i32> = op.run_simple(seq.as_view()).unwrap();
        assert_eq!(result.item().copied(), Some(seq.len() as i32));
    }

    #[test]
    fn test_concat_from_sequence() {
        #[derive(Debug)]
        struct Case {
            seq: Sequence,
            axis: i32,
            new_axis: bool,
            expected: Result<Value, OpError>,
        }

        let cases = [
            // Concat along existing axis.
            Case {
                seq: [[0], [1], [2]].map(Tensor::from).into(),
                axis: 0,
                new_axis: false,
                expected: Ok(Tensor::from([0, 1, 2]).into()),
            },
            // Concat along new axis.
            Case {
                seq: [[0], [1], [2]].map(Tensor::from).into(),
                axis: 0,
                new_axis: true,
                expected: Ok(Tensor::from([[0], [1], [2]]).into()),
            },
            // Concat along new axis specified as a negative value.
            Case {
                seq: [
                    Tensor::from([[1, 2, 3], [4, 5, 6]]),
                    Tensor::from([[7, 8, 9], [10, 11, 12]]),
                ]
                .into(),
                axis: -1,
                new_axis: true,
                expected: Ok(
                    Tensor::from([[[1, 7], [2, 8], [3, 9]], [[4, 10], [5, 11], [6, 12]]]).into(),
                ),
            },
            // Concat along a new axis appended to the item shape.
            Case {
                seq: [[0], [1], [2]].map(Tensor::from).into(),
                axis: 1,
                new_axis: true,
                expected: Ok(Tensor::from([[0, 1, 2]]).into()),
            },
            // Invalid axis
            Case {
                seq: [[0], [1], [2]].map(Tensor::from).into(),
                axis: 3,
                new_axis: true,
                expected: Err(OpError::invalid_value(
                    "Axis 3 is out of range. Must be in [-2, 2)",
                )),
            },
        ];

        cases.test_each(|case| {
            let op = ConcatFromSequence {
                axis: case.axis,
                new_axis: case.new_axis,
            };
            let result = op.run_simple(ValueView::Sequence(&case.seq));
            assert_eq!(result, case.expected);
        });
    }

    #[test]
    fn test_split_to_sequence() {
        #[derive(Debug)]
        struct Case {
            input: Value,
            splits: Option<Tensor<i32>>,
            axis: i32,
            keep_dims: bool,
            expected: Result<Sequence, OpError>,
        }

        let cases = [
            // Scalar splits
            Case {
                input: Tensor::from([1, 2, 3, 4, 5]).into(),
                splits: Some(Tensor::from(2)),
                axis: 0,
                keep_dims: true,
                expected: Ok([
                    Tensor::from([1, 2]),
                    Tensor::from([3, 4]),
                    Tensor::from([5]),
                ]
                .into()),
            },
            // Float input
            Case {
                input: Tensor::from([1., 2., 3.]).into(),
                splits: Some(Tensor::from(2)),
                axis: 0,
                keep_dims: true,
                expected: Ok([Tensor::from([1., 2.]), Tensor::from([3.])].into()),
            },
            // UInt8 input
            Case {
                input: Tensor::from([1u8, 2, 3]).into(),
                splits: None,
                axis: 0,
                keep_dims: false,
                expected: Ok([1u8, 2, 3].map(Tensor::from).into()),
            },
            // No splits, keep_dims=true
            Case {
                input: Tensor::from([1, 2, 3]).into(),
                splits: None,
                axis: 0,
                keep_dims: true,
                expected: Ok([[1], [2], [3]].map(Tensor::from).into()),
            },
            // No splits, keep_dims=false
            Case {
                input: Tensor::from([1, 2, 3]).into(),
                splits: None,
                axis: 0,
                keep_dims: false,
                expected: Ok([1, 2, 3].map(Tensor::from).into()),
            },
            // Vector splits
            Case {
                input: Tensor::from([1, 2, 3, 4]).into(),
                splits: Some(Tensor::from([3, 1])),
                axis: 0,
                keep_dims: true,
                expected: Ok([Tensor::from([1, 2, 3]), Tensor::from([4])].into()),
            },
            // Invalid split size
            Case {
                input: Tensor::from([1, 2, 3]).into(),
                splits: Some(Tensor::from(0)),
                axis: 0,
                keep_dims: true,
                expected: Err(OpError::invalid_value("Split size must be >= 1")),
            },
            // Invalid split rank
            Case {
                input: Tensor::from([1, 2, 3]).into(),
                splits: Some(Tensor::from([[1]])),
                axis: 0,
                keep_dims: true,
                expected: Err(OpError::invalid_value(
                    "Split size must be scalar or vector",
                )),
            },
        ];

        cases.test_each(|case| {
            let op = SplitToSequence {
                axis: case.axis,
                keep_dims: case.keep_dims,
            };
            let mut inputs = InputList::new();
            inputs.push(case.input.as_view());
            if let Some(splits) = &case.splits {
                inputs.push(splits.view());
            }
            let result: Result<Sequence, _> = op.run_simple(inputs);
            assert_eq!(result, case.expected);
        });
    }
}
