//! Operations on rows.

use rten_gpu_kernel::{Fields, KernelBuilder, KernelTemplate, Slots, Stored, params};

use super::elementwise::UnaryInputs;
use crate::options::ReduceOp;

params! {
    pub(crate) struct ReduceParams {
        pub row_len: u32,
    }
}

/// Reduce each row to one value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Reduce {
    pub op: ReduceOp,
}

impl KernelTemplate for Reduce {
    const NAME: &'static str = "reduce";
    type Inputs = UnaryInputs;
    type Params = ReduceParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let row_len = p.row_len;
        let rows = k.rows(row_len);
        let a = rows.input(inputs.a);
        let out = rows.output_value();

        let sum = || rows.sum(|c| a.load(c));
        let sum_squares = || {
            rows.sum(|c| {
                let x = a.load(c);
                x * x
            })
        };
        out.store(match self.op {
            ReduceOp::Sum => sum(),
            ReduceOp::Mean => sum() / r.param(row_len).to_f32(),
            ReduceOp::L2 => sum_squares().sqrt(),
            ReduceOp::Max => rows.max(|c| a.load(c)),
            ReduceOp::Min => -rows.max(|c| -a.load(c)),
            ReduceOp::Product => rows.product(|c| a.load(c)),
            ReduceOp::L1 => rows.sum(|c| a.load(c).abs()),
            ReduceOp::SumSquare => sum_squares(),
            ReduceOp::LogSum => sum().ln(),
            ReduceOp::LogSumExp => {
                // Subtract the highest value to avoid overflow.
                let highest = rows.max(|c| a.load(c));
                rows.sum(|c| (a.load(c) - highest).exp()).ln() + highest
            }
        })
    }
}

/// Find the position of the first maximum or minimum in each row.
///
/// The result is not specified for rows which contain NaNs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ArgMax {
    /// Find the minimum instead of the maximum.
    pub min: bool,
}

impl KernelTemplate for ArgMax {
    const NAME: &'static str = "arg_max";
    type Inputs = UnaryInputs;
    type Params = ReduceParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let rows = k.rows(p.row_len);
        let a = rows.input(inputs.a);
        let out = rows.output_value();

        // The minimum is the maximum after negating values. The highest value is at least
        // `f32::MIN`, so replace negative infinities in order to find it in rows which only contain
        // these.
        let load = |c| {
            let x = a.load(c);
            let x = if self.min { -x } else { x };
            x.max(f32::MIN)
        };
        let highest = rows.max(load);
        out.store(rows.find(|c| load(c).eq(highest)).to_i32())
    }
}

/// Divide each row by its L1 or L2 norm. Rows whose norm is zero are set to zero.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LpNorm {
    /// Use the L1 norm instead of the L2 norm.
    pub l1: bool,
}

impl KernelTemplate for LpNorm {
    const NAME: &'static str = "lp_norm";
    type Inputs = UnaryInputs;
    type Params = ReduceParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let rows = k.rows(p.row_len);
        let a = rows.input(inputs.a);
        let out = rows.output();
        let norm = if self.l1 {
            rows.sum(|c| a.load(c).abs())
        } else {
            let sum_squares = rows.sum(|c| {
                let x = a.load(c);
                x * x
            });
            sum_squares.sqrt()
        };
        let scale = norm.gt(0.0).select(1.0 / norm, 0.0);
        out.store(|c| a.load(c) * scale)
    }
}

#[cfg(test)]
mod tests {
    use rten_gpu_kernel::Kernel;
    use rten_gpu_kernel::args::Params;
    use rten_gpu_kernel::backend::LaunchGrid;
    use rten_gpu_kernel::interpreter::{Buffers, InputData, OutputData};

    use super::{ArgMax, Reduce, ReduceParams, UnaryInputs};
    use crate::options::ReduceOp;

    const NEG_INF: f32 = f32::NEG_INFINITY;

    #[test]
    fn test_reduce() {
        let a = [1., 2., -3., 4., 0., 0., 3., 4.];
        for (op, expected) in [
            (ReduceOp::Sum, [4., 7.]),
            (ReduceOp::Mean, [1., 1.75]),
            (ReduceOp::L2, [30f32.sqrt(), 5.]),
            (ReduceOp::Max, [4., 4.]),
        ] {
            let kernel = Kernel::from_template(&Reduce { op });
            let mut result = [0.; 2];
            let mut buffers = Buffers::new(&kernel, UnaryInputs { a: &a[..] }, &mut result);
            let params = ReduceParams { row_len: 4 };
            kernel
                .run(params.as_bytes(), &mut buffers, LaunchGrid::Rows(2), 3)
                .unwrap();
            assert_eq!(result, expected, "{op:?}");
        }
    }

    #[test]
    fn test_arg_max() {
        let a = [
            [1., 5., 2., 5., 3.],
            [-3., -2., -1., -4., -5.],
            [NEG_INF, NEG_INF, -4., NEG_INF, -5.],
            [NEG_INF; 5],
        ];
        let kernel = Kernel::from_template(&ArgMax { min: false });
        for threads in [1, 2, 32] {
            let mut result = [-1; 4];
            let mut buffers = Buffers::with_types(
                &kernel,
                UnaryInputs {
                    a: InputData::F32(a.as_flattened()),
                },
                OutputData::I32(&mut result),
            );
            let params = ReduceParams { row_len: 5 };
            kernel
                .run(
                    params.as_bytes(),
                    &mut buffers,
                    LaunchGrid::Rows(4),
                    threads,
                )
                .unwrap();
            assert_eq!(result, [1, 2, 2, 0], "{threads} threads");
        }
    }
}
