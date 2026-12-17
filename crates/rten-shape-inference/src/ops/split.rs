use crate::infer_shapes::{InferShapes, InferShapesContext, InferShapesError, resolve_axis};
use crate::sym_expr::SymExpr;
use crate::sym_gen::SymbolGen;
use crate::sym_tensor::SymTensor;

/// Maximum value of the `num_outputs` attribute that shape inference handles.
///
/// Larger values are treated as if `num_outputs` were not set.
const MAX_NUM_OUTPUTS: u32 = 256;

/// Split operator.
///
/// See <https://onnx.ai/onnx/operators/onnx__Split.html>.
pub struct Split {
    /// Axis to split the tensor along.
    pub axis: i32,

    /// Number of pieces to split the tensor into, if split sizes are not
    /// explicitly provided as an input.
    pub num_outputs: Option<u32>,
}

impl InferShapes for Split {
    fn infer_shapes(
        &self,
        inputs: InferShapesContext,
        _sym_gen: &mut SymbolGen,
    ) -> Result<Vec<SymTensor>, InferShapesError> {
        let data = inputs.require(0)?;

        let split_sizes: Vec<SymExpr> = if let Some(splits) = inputs.get(1) {
            let Some(split_sizes) = splits.as_vector() else {
                return Err(InferShapesError::UnknownOutputCount);
            };
            split_sizes.to_vec()
        } else if let Some(n_splits) = self.num_outputs
            && n_splits <= MAX_NUM_OUTPUTS
        {
            if n_splits == 0 {
                return Err(InferShapesError::InvalidValue);
            }
            let Some(mut shape) = data.shape() else {
                return Ok((0..n_splits)
                    .map(|_| SymTensor::unknown("unknown input shape"))
                    .collect());
            };
            let axis = resolve_axis(shape.len(), self.axis)?;
            let axis_size = shape.nth(axis).unwrap();

            // Split into chunks of `ceil(axis_size / n_splits)`, with the
            // last chunk containing the remainder, which may be empty.
            let n_splits_expr = SymExpr::Value(n_splits as i32);
            let chunk_size = axis_size.div_ceil(&n_splits_expr).simplify();
            let last_size =
                (axis_size - (n_splits_expr - SymExpr::Value(1)) * chunk_size.clone()).simplify();

            // The operator fails if the axis size is too small to fill the
            // first `n_splits - 1` chunks.
            if let SymExpr::Value(last_size) = last_size
                && last_size < 0
            {
                return Err(InferShapesError::InvalidValue);
            }

            let mut sizes = vec![chunk_size; n_splits as usize - 1];
            sizes.push(last_size);
            sizes
        } else {
            // The output count needs to be determined from the number of
            // output values this operator has. That information is not
            // currently exposed to the `infer_shapes` method.
            return Err(InferShapesError::UnknownOutputCount);
        };

        let outputs: Result<Vec<SymTensor>, _> = split_sizes
            .into_iter()
            .map(|size| {
                if let Some(shape) = data.shape() {
                    let axis = resolve_axis(shape.len(), self.axis)?;
                    let mut shape: Vec<_> = shape.collect();
                    shape[axis] = size;
                    Ok(SymTensor::from_shape(shape))
                } else {
                    Ok(SymTensor::unknown("unknown input shape"))
                }
            })
            .collect();

        outputs
    }
}

#[cfg(test)]
mod tests {
    use crate::infer_shapes::{InferShapes, InferShapesError};
    use crate::sym_expr::SymExpr;
    use crate::sym_gen::SymbolGen;
    use crate::sym_tensor::{SymTensor, sym_shape, sym_vec};

    use super::Split;

    #[test]
    fn test_split() {
        // Split with explicitly specified split sizes.
        let mut sym_gen = SymbolGen::new();
        let data = sym_shape!("batch", "seq", 2304);
        let splits = sym_vec!(768, 768, 768);
        let op = Split {
            axis: 2,
            num_outputs: None,
        };
        let result = op
            .infer_shapes([data, splits].into(), &mut sym_gen)
            .unwrap();
        assert_eq!(
            result,
            [
                sym_shape!("batch", "seq", 768),
                sym_shape!("batch", "seq", 768),
                sym_shape!("batch", "seq", 768),
            ]
        );
    }

    #[test]
    fn test_split_num_outputs() {
        #[derive(Debug)]
        struct Case {
            data: SymTensor,
            axis: i32,
            num_outputs: u32,
            expected: Result<Vec<SymTensor>, InferShapesError>,
        }

        let seq = SymExpr::from("seq");
        let chunk = seq.div_ceil(&SymExpr::Value(2));

        let cases = [
            // Axis size evenly divisible by output count.
            Case {
                data: sym_shape!("batch", 1536, "seq"),
                axis: 1,
                num_outputs: 2,
                expected: Ok(vec![
                    sym_shape!("batch", 768, "seq"),
                    sym_shape!("batch", 768, "seq"),
                ]),
            },
            // Axis size not evenly divisible by output count.
            Case {
                data: sym_shape!("batch", 10, "seq"),
                axis: 1,
                num_outputs: 3,
                expected: Ok(vec![
                    sym_shape!("batch", 4, "seq"),
                    sym_shape!("batch", 4, "seq"),
                    sym_shape!("batch", 2, "seq"),
                ]),
            },
            // Symbolic axis size.
            Case {
                data: sym_shape!("batch", 4, "seq"),
                axis: 2,
                num_outputs: 2,
                expected: Ok(vec![
                    sym_shape!("batch", 4, chunk.clone()),
                    sym_shape!("batch", 4, (seq.clone() - chunk.clone()).simplify()),
                ]),
            },
            // Remainder is zero, so last chunk is empty.
            Case {
                data: sym_shape!("batch", 6, "seq"),
                axis: 1,
                num_outputs: 4,
                expected: Ok(vec![
                    sym_shape!("batch", 2, "seq"),
                    sym_shape!("batch", 2, "seq"),
                    sym_shape!("batch", 2, "seq"),
                    sym_shape!("batch", 0, "seq"),
                ]),
            },
            // Axis size too small to fill the first `num_outputs - 1` chunks.
            Case {
                data: sym_shape!("batch", 5, "seq"),
                axis: 1,
                num_outputs: 4,
                expected: Err(InferShapesError::InvalidValue),
            },
            // Zero outputs.
            Case {
                data: sym_shape!("batch", 4, "seq"),
                axis: 1,
                num_outputs: 0,
                expected: Err(InferShapesError::InvalidValue),
            },
            // Output count above the limit supported by shape inference.
            Case {
                data: sym_shape!("batch", "seq"),
                axis: 1,
                num_outputs: u32::MAX,
                expected: Err(InferShapesError::UnknownOutputCount),
            },
        ];

        for Case {
            data,
            axis,
            num_outputs,
            expected,
        } in cases
        {
            let mut sym_gen = SymbolGen::new();
            let op = Split {
                axis,
                num_outputs: Some(num_outputs),
            };
            let result = op.infer_shapes([data].into(), &mut sym_gen);
            assert_eq!(result, expected);
        }
    }
}
