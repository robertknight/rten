use std::mem::MaybeUninit;

use rten_shape_inference::{InferShapes, UnaryOp};
use rten_tensor::prelude::*;
use rten_tensor::{Tensor, TensorView, uninit};

use crate::buffer_pool::{AutoReturn, BufferPool};
use crate::operator::{
    IntoOpResult, OpError, OpRunContext, Operator, OutputList, OutputType, OutputTypeList,
    OutputTypesContext,
};
use crate::ops::map_view_as_bits;
use crate::value::BitCastTo;

/// Copy a row of a matrix from `in_row` to `out_row`, zeroing elements on one
/// side of the column `diag`.
fn trilu_row<'a, T: Copy + Default, const UPPER: bool>(
    out_row: &'a mut [MaybeUninit<T>],
    in_row: &[T],
    diag: i32,
) -> &'a mut [T] {
    let mut x = 0;
    uninit::init_from_map(out_row, in_row, |&value| {
        let keep = if UPPER { x >= diag } else { x <= diag };
        x += 1;
        if keep { value } else { T::default() }
    })
}

pub fn trilu<T: Copy + Default>(
    pool: &BufferPool,
    input: TensorView<T>,
    k: i32,
    upper: bool,
) -> Result<Tensor<T>, OpError> {
    if input.ndim() < 2 {
        return Err(OpError::invalid_value("Input must have >= 2 dims"));
    }

    let rows = input.size(input.ndim() - 2);
    let cols = input.size(input.ndim() - 1);

    let input = input.to_contiguous_in(pool).auto_return(pool);
    let in_data = input.data();

    // `max(1)` handles the case where the input is empty.
    let row_len = cols.max(1);

    let output = Tensor::uninit_in(pool, input.shape()).init_with(|out_data| {
        uninit::init_chunks(out_data, row_len, |i, out_row| {
            let in_row = &in_data[i * row_len..][..row_len];

            // Offset of the diagonal `x = y + k` from the start of this row.
            let y = i % rows;
            let diag = (y as i32).saturating_add(k);

            if upper {
                trilu_row::<_, true>(out_row, in_row, diag)
            } else {
                trilu_row::<_, false>(out_row, in_row, diag)
            }
        })
    });

    Ok(output)
}

#[derive(Debug)]
pub struct Trilu {
    pub upper: bool,
}

impl Operator for Trilu {
    fn name(&self) -> &str {
        "Trilu"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(2)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        let inputs = ctx.inputs();
        let input = inputs.require(0)?;
        let k = inputs.get_as(1)?.unwrap_or(0);

        map_view_as_bits!(input, input, dtype, {
            trilu(ctx.pool(), input, k, self.upper)
                .map(|out| out.bit_cast_to(dtype))
                .into_op_result()
        })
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
    use crate::operator::OperatorExt;
    use crate::ops::{OpError, trilu};
    use crate::value::Value;

    use super::Trilu;

    #[test]
    fn test_trilu() {
        #[derive(Debug)]
        struct Case {
            input: Tensor<i32>,
            expected: Tensor<i32>,
            upper: bool,
            k: i32,
        }

        let in_3x3 = Tensor::arange(1, 10, None).into_shape([3, 3].as_slice());

        let cases = [
            // k = 0, upper = true
            Case {
                input: in_3x3.clone(),
                expected: [[1, 2, 3], [0, 5, 6], [0, 0, 9]].into(),
                k: 0,
                upper: true,
            },
            // +ve k, upper = true
            Case {
                input: in_3x3.clone(),
                expected: [[0, 2, 3], [0, 0, 6], [0, 0, 0]].into(),
                k: 1,
                upper: true,
            },
            // -ve k, upper = true
            Case {
                input: in_3x3.clone(),
                expected: [[1, 2, 3], [4, 5, 6], [0, 8, 9]].into(),
                k: -1,
                upper: true,
            },
            // k = 0, upper = false
            Case {
                input: in_3x3.clone(),
                expected: [[1, 0, 0], [4, 5, 0], [7, 8, 9]].into(),
                k: 0,
                upper: false,
            },
            // +ve k, upper = false
            Case {
                input: in_3x3.clone(),
                expected: [[1, 2, 0], [4, 5, 6], [7, 8, 9]].into(),
                k: 1,
                upper: false,
            },
            // -ve k, upper = false
            Case {
                input: in_3x3.clone(),
                expected: [[0, 0, 0], [4, 0, 0], [7, 8, 0]].into(),
                k: -1,
                upper: false,
            },
            // Batch of matrices
            Case {
                input: [
                    [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
                    [[9, 8, 7], [6, 5, 4], [3, 2, 1]],
                ]
                .into(),
                expected: [
                    [[1, 2, 3], [0, 5, 6], [0, 0, 9]],
                    [[9, 8, 7], [0, 5, 4], [0, 0, 1]],
                ]
                .into(),
                k: 0,
                upper: true,
            },
            // Non-square (wide) matrix
            Case {
                input: Tensor::arange(1, 16, None).into_shape([3, 5].as_slice()),
                expected: [[1, 2, 3, 4, 5], [0, 7, 8, 9, 10], [0, 0, 13, 14, 15]].into(),
                k: 0,
                upper: true,
            },
            // Non-square (tall) matrix
            Case {
                input: Tensor::arange(1, 16, None).into_shape([5, 3].as_slice()),
                expected: [[1, 2, 3], [0, 5, 6], [0, 0, 9], [0, 0, 0], [0, 0, 0]].into(),
                k: 0,
                upper: true,
            },
        ];

        cases.test_each(|case| {
            let pool = BufferPool::new();
            let result = trilu(&pool, case.input.view(), case.k, case.upper).unwrap();
            assert_eq!(result, case.expected);
        })
    }

    #[test]
    fn test_trilu_op_dtypes() {
        #[derive(Debug)]
        struct Case {
            input: Value,
            expected: Value,
        }

        let cases = [
            Case {
                input: Tensor::from([[1., 2.], [3., 4.]]).into(),
                expected: Tensor::from([[1., 2.], [0., 4.]]).into(),
            },
            Case {
                input: Tensor::from([[1i8, 2], [3, 4]]).into(),
                expected: Tensor::from([[1i8, 2], [0, 4]]).into(),
            },
            Case {
                input: Tensor::from([[1u8, 2], [3, 4]]).into(),
                expected: Tensor::from([[1u8, 2], [0, 4]]).into(),
            },
        ];

        cases.test_each(|case| {
            let op = Trilu { upper: true };
            let result: Value = op.run_simple(case.input.as_view()).unwrap();
            assert_eq!(result, case.expected);
        })
    }

    #[test]
    fn test_trilu_invalid() {
        let pool = BufferPool::new();
        let input = Tensor::from([1]);
        let result = trilu(&pool, input.view(), 0, true /* upper */);
        assert_eq!(
            result,
            Err(OpError::invalid_value("Input must have >= 2 dims"))
        );
    }
}
