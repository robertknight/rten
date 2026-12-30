//! Operations on rows.

use rten_gpu::KernelTemplate;
use rten_gpu_kernel::rows::InputValue;
use rten_gpu_kernel::{
    Chunk, Fields, Input, KernelBuilder, Slots, Stored, Varying, inputs, params,
};

#[cfg(test)]
use super::all_flags;
use super::elementwise::UnaryInputs;
use crate::ops::{MAX_DIMS, ReduceOp};

inputs! {
    /// Inputs of [`Softmax`].
    pub(crate) struct SoftmaxInputs<T> {
        pub a: T,
        pub bias: Option<T>,
    }

    /// Inputs of [`LayerNorm`].
    pub(crate) struct LayerNormInputs<T> {
        pub a: T,
        pub scale: Option<T>,
        pub bias: Option<T>,
    }
}

params! {
    pub(crate) struct ReduceParams {
        pub row_len: u32,
    }

    pub(crate) struct SoftmaxParams {
        pub row_len: u32,
        pub bias_stride: u32,

        /// Shape and strides of outer dimensions of `bias`, innermost first.
        pub outer_shape: [u32; MAX_DIMS - 1],
        pub bias_outer_strides: [u32; MAX_DIMS - 1],
    }

    pub(crate) struct LayerNormParams {
        pub row_len: u32,

        /// Number of channels for instance normalization. Each row is one channel.
        pub channels: u32,
        pub epsilon: f32,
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
    const SPLIT_ROWS: bool = true;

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

/// The scale or bias for a normalization.
enum Weights<'r> {
    /// Contains an element for each position in a row.
    Elements(Input<'r>),

    /// Contains an element for each channel. Each row is one channel.
    Channels(InputValue<'r>),
}

impl<'r> Weights<'r> {
    fn load(&self, chunk: Chunk) -> Varying<'r, f32> {
        match self {
            Weights::Elements(input) => input.load(chunk),
            Weights::Channels(input) => input.load().to_varying(),
        }
    }
}

/// Normalize each row, which is a channel for instance normalization.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LayerNorm {
    pub has_scale: bool,
    pub has_bias: bool,

    /// Divide by the root mean square instead of subtracting the mean and dividing
    /// by the standard deviation.
    pub rms: bool,

    /// The scale and bias have an element for each channel instead of each element in a row.
    pub is_instance_norm: bool,
}

impl LayerNorm {
    #[cfg(test)]
    pub fn all() -> impl Iterator<Item = LayerNorm> {
        all_flags().map(|[has_scale, has_bias, rms, is_instance_norm]| LayerNorm {
            has_scale,
            has_bias,
            rms,
            is_instance_norm,
        })
    }
}

impl KernelTemplate for LayerNorm {
    const NAME: &'static str = "layer_norm";
    type Inputs = LayerNormInputs;
    type Params = LayerNormParams;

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

        let [scale, bias] = [inputs.scale, inputs.bias].map(|slot| {
            if self.is_instance_norm {
                Weights::Channels(rows.repeated_input_values(slot, p.channels))
            } else {
                Weights::Elements(rows.shared_input(slot))
            }
        });
        let out = rows.output();

        let float_len = r.param(row_len).to_f32();
        let mean = (!self.rms).then(|| rows.sum(|c| a.load(c)) / float_len);
        let centered = |c: Chunk| {
            let x = a.load(c);
            mean.map_or(x, |mean| x - mean)
        };
        let sum_squares = rows.sum(|c| {
            let x = centered(c);
            x * x
        });
        let variance = sum_squares / float_len;
        let multiplier = 1.0 / (variance + r.param(p.epsilon)).sqrt();
        out.store(|c| {
            let mut x = centered(c) * multiplier;
            if self.has_scale {
                x = x * scale.load(c);
            }
            if self.has_bias {
                x = x + bias.load(c);
            }
            x
        })
    }
}

/// Compute the softmax of each row.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Softmax {
    /// Add the second input to the first.
    pub has_bias: bool,

    /// Return zeros for rows where all inputs are negative infinity, instead of NaNs.
    pub flush_nans: bool,

    /// Return the logarithm of the result.
    pub log: bool,
}

impl Softmax {
    #[cfg(test)]
    pub fn all() -> impl Iterator<Item = Softmax> {
        all_flags().map(|[has_bias, flush_nans, log]| Softmax {
            has_bias,
            flush_nans,
            log,
        })
    }
}

impl KernelTemplate for Softmax {
    const NAME: &'static str = "softmax";
    const SPLIT_ROWS: bool = true;

    type Inputs = SoftmaxInputs;
    type Params = SoftmaxParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let rows = k.rows(p.row_len);
        let a = rows.input(inputs.a);
        let bias = rows.strided_input::<{ MAX_DIMS - 1 }>(
            inputs.bias,
            p.outer_shape,
            p.bias_outer_strides,
            p.bias_stride,
        );
        let out = rows.output();

        let load = |c: Chunk| {
            let x = a.load(c);
            if self.has_bias { x + bias.load(c) } else { x }
        };

        // This is finite even if all elements are negative infinity.
        let highest = rows.max(load);
        let sum = rows.sum(|c| (load(c) - highest).exp());

        if self.log {
            let log_sum = sum.ln();
            out.store(|c| load(c) - highest - log_sum)
        } else {
            let mut scale = 1.0 / sum;
            if self.flush_nans {
                // The sum is zero if all elements are negative infinity.
                scale = sum.gt(0.0).select(scale, 0.0);
            }
            out.store(|c| (load(c) - highest).exp() * scale)
        }
    }
}

#[cfg(test)]
mod tests {
    use rten_gpu::KernelTemplate;
    use rten_gpu_kernel::Kernel;
    use rten_gpu_kernel::args::Params;
    use rten_gpu_kernel::backend::LaunchGrid;
    use rten_gpu_kernel::interpreter::{Buffers, InputData, OutputData};

    use super::{
        ArgMax, LayerNorm, LayerNormInputs, LayerNormParams, Reduce, ReduceParams, Softmax,
        SoftmaxInputs, SoftmaxParams, UnaryInputs,
    };
    use crate::ops::ReduceOp;

    const NEG_INF: f32 = f32::NEG_INFINITY;

    /// Return the softmax of each row, computed in the simplest way.
    fn reference(op: &Softmax, a: &[f32], bias: &[f32], row_len: usize) -> Vec<f32> {
        let mut result = Vec::new();
        for (a, bias) in a.chunks(row_len).zip(bias.chunks(row_len)) {
            let inputs = a.iter().zip(bias);
            let x: Vec<f64> = inputs
                .map(|(a, b)| f64::from(if op.has_bias { a + b } else { *a }))
                .collect();
            let sum: f64 = x.iter().map(|x| x.exp()).sum();
            result.extend(x.iter().map(|x| {
                if op.log {
                    (x - sum.ln()) as f32
                } else if op.flush_nans && sum == 0. {
                    0.
                } else {
                    (x.exp() / sum) as f32
                }
            }));
        }
        result
    }

    #[test]
    fn test_softmax() {
        // Each matrix has a different bias, which is the same for each of its rows.
        let [matrices, rows, row_len] = [2, 3, 70];
        let n_rows = matrices * rows;
        let mut a: Vec<f32> = (0..n_rows * row_len)
            .map(|i| (i * 7 % 31) as f32 / 8. - 2.)
            .collect();
        a[row_len..row_len * 2].fill(NEG_INF);
        let mut bias: Vec<f32> = (0..matrices * row_len)
            .map(|i| (i * 5 % 17) as f32 / 8.)
            .collect();
        bias[3] = NEG_INF;
        let expanded_bias: Vec<f32> = bias
            .chunks(row_len)
            .flat_map(|matrix| matrix.repeat(rows))
            .collect();

        let params = SoftmaxParams {
            row_len: row_len as u32,
            bias_stride: 1,
            outer_shape: [rows as u32, matrices as u32, 1, 1],
            bias_outer_strides: [0, row_len as u32, 0, 0],
        };
        for op in Softmax::all() {
            let kernel = Kernel::record::<SoftmaxInputs, SoftmaxParams>(|k, inputs, p| {
                op.record(k, inputs, p)
            });
            let expected = reference(&op, &a, &expanded_bias, row_len);
            for threads in [1, 7, 32, 256] {
                let mut result = vec![0.; a.len()];
                let inputs = SoftmaxInputs {
                    a: &a[..],
                    bias: op.has_bias.then_some(&bias[..]),
                };
                let mut buffers = Buffers::new(&kernel, inputs, &mut result);
                kernel
                    .run(
                        params.as_bytes(),
                        &mut buffers,
                        LaunchGrid::Rows(n_rows),
                        threads,
                    )
                    .unwrap();
                for (i, (x, y)) in result.iter().zip(&expected).enumerate() {
                    let is_equal = x == y || (x - y).abs() < 1e-5 || (x.is_nan() && y.is_nan());
                    // The result for rows which are all negative infinity is not specified if
                    // this returns the logarithm.
                    let is_masked = op.log && !(x.is_finite() && y.is_finite());
                    assert!(is_equal || is_masked, "{op:?} {threads} {i}: {x} {y}");
                }
            }
        }
    }

    #[test]
    fn test_reduce() {
        let a = [1., 2., -3., 4., 0., 0., 3., 4.];
        for (op, expected) in [
            (ReduceOp::Sum, [4., 7.]),
            (ReduceOp::Mean, [1., 1.75]),
            (ReduceOp::L2, [30f32.sqrt(), 5.]),
            (ReduceOp::Max, [4., 4.]),
        ] {
            let kernel = Kernel::record::<UnaryInputs, ReduceParams>(|k, inputs, p| {
                Reduce { op }.record(k, inputs, p)
            });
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
        let kernel = Kernel::record::<UnaryInputs, ReduceParams>(|k, inputs, p| {
            ArgMax { min: false }.record(k, inputs, p)
        });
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

    #[test]
    fn test_layer_norm() {
        let [n_rows, row_len, channels] = [6, 5, 3];
        let a: Vec<f32> = (0..n_rows * row_len).map(|i| (i * 7 % 13) as f32).collect();
        let scale = [2., 3., 4., 5., 6.];
        let bias = [1., -1., 2., -2., 3.];
        let epsilon = 0.5f32;
        let params = LayerNormParams {
            row_len: row_len as u32,
            channels: channels as u32,
            epsilon,
        };

        for op in LayerNorm::all() {
            let mut expected = Vec::new();
            for (row, values) in a.chunks(row_len).enumerate() {
                let average = |values: &[f32]| values.iter().sum::<f32>() / row_len as f32;
                let mean = if op.rms { 0. } else { average(values) };
                let squares: Vec<f32> = values.iter().map(|x| (x - mean).powi(2)).collect();
                let deviation = (average(&squares) + epsilon).sqrt();
                expected.extend(values.iter().enumerate().map(|(i, x)| {
                    let index = if op.is_instance_norm {
                        row % channels
                    } else {
                        i
                    };
                    let scale = if op.has_scale { scale[index] } else { 1. };
                    let bias = if op.has_bias { bias[index] } else { 0. };
                    (x - mean) / deviation * scale + bias
                }));
            }

            let kernel = Kernel::record::<LayerNormInputs, LayerNormParams>(|k, inputs, p| {
                op.record(k, inputs, p)
            });
            let param_len = if op.is_instance_norm {
                channels
            } else {
                row_len
            };
            let run = |param_len| {
                let mut result = vec![0.; a.len()];
                let inputs = LayerNormInputs {
                    a: &a[..],
                    scale: Some(&scale[..param_len]),
                    bias: Some(&bias[..param_len]),
                };
                let mut buffers = Buffers::new(&kernel, inputs, &mut result);
                kernel.run(params.as_bytes(), &mut buffers, LaunchGrid::Rows(n_rows), 4)?;
                Ok::<_, String>(result)
            };
            for (actual, expected) in run(param_len).unwrap().iter().zip(&expected) {
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "{op:?} {actual} {expected}"
                );
            }

            // The scale and bias are only required if they are used.
            let is_valid = !op.has_scale && !op.has_bias;
            assert_eq!(run(param_len - 1).is_ok(), is_valid, "{op:?}");
        }
    }

    #[test]
    fn test_softmax_launch() {
        struct Case {
            row_len: u32,
            outer_shape: [u32; 4],
            bias_stride: u32,
            n_rows: usize,
            error: Option<&'static str>,
        }
        let valid = Case {
            row_len: 5,
            outer_shape: [2, 1, 1, 1],
            bias_stride: 1,
            n_rows: 2,
            error: None,
        };
        let cases = [
            Case {
                error: Some("buffer a is too small"),
                n_rows: 3,
                ..valid
            },
            // `n_rows * row_len` is zero as a `u32`.
            Case {
                error: Some("buffer a is too small"),
                row_len: 1 << 16,
                n_rows: 1 << 16,
                ..valid
            },
            Case {
                error: Some("buffer bias is too small"),
                bias_stride: 2,
                ..valid
            },
            Case {
                error: Some("divisor is zero"),
                outer_shape: [2, 1, 0, 1],
                ..valid
            },
            Case {
                error: Some("rows are too long"),
                row_len: u32::MAX,
                ..valid
            },
            Case {
                row_len: 0,
                ..valid
            },
            Case { n_rows: 0, ..valid },
            valid,
        ];
        let op = Softmax {
            has_bias: true,
            flush_nans: false,
            log: false,
        };
        let kernel =
            Kernel::record::<SoftmaxInputs, SoftmaxParams>(|k, inputs, p| op.record(k, inputs, p));
        for case in cases {
            let params = SoftmaxParams {
                row_len: case.row_len,
                bias_stride: case.bias_stride,
                outer_shape: case.outer_shape,
                bias_outer_strides: [0; 4],
            };
            let mut result = [0.; 10];
            let inputs = SoftmaxInputs {
                a: &[1.; 10][..],
                bias: Some(&[1.; 5]),
            };
            let mut buffers = Buffers::new(&kernel, inputs, &mut result);
            let err = kernel
                .run(
                    params.as_bytes(),
                    &mut buffers,
                    LaunchGrid::Rows(case.n_rows),
                    4,
                )
                .err();
            match (&err, case.error) {
                (Some(err), Some(expected)) => assert!(err.contains(expected), "{err}"),
                _ => assert_eq!(err.is_some(), case.error.is_some(), "{err:?}"),
            }
        }
    }
}
