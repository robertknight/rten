//! Layer normalization, which is written using [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{
    Builder, Fields, KernelTemplate, Slots, SubgroupNames, group_sum, inputs, params,
};

#[cfg(test)]
use super::all_flags;

inputs! {
    /// Inputs of [`LayerNorm`].
    pub(crate) struct LayerNormInputs<T> {
        pub a: T,
        pub scale: Option<T>,
        pub bias: Option<T>,
    }
}

params! {
    pub(crate) struct LayerNormParams {
        pub row_len: u32,

        /// Number of channels for instance normalization. Each row is one channel.
        pub channels: u32,
        pub epsilon: f32,
    }
}

/// Normalize each row, which is a channel for instance normalization, using a group of threads for
/// each one.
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

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<LayerNormInputs>,
        p: Fields<'k, LayerNormParams>,
    ) {
        let a = k.input(inputs.a);
        let scale = self.has_scale.then(|| k.input(inputs.scale));
        let bias = self.has_bias.then(|| k.input(inputs.bias));
        let output = k.output();
        let [row] = k.group_position(["row"]);
        let [local] = k.local_position(["local"]);
        let subgroup = k.subgroup(SubgroupNames {
            index: "subgroup",
            lane: "lane",
            count: "n_subgroups",
        });

        let load = |col| k.let_("x", a.load(row * p.row_len + col));
        let float_len = k.let_("float_len", p.row_len.to_f32());

        let mean = (!self.rms).then(|| {
            let thread_sum = k.var("thread_sum", 0.0);
            k.for_step("col", local, p.row_len, k.group_size(), |col| {
                thread_sum.add_assign(load(col));
            });
            let sum = group_sum(k, "sum", thread_sum, subgroup);
            k.let_("mean", sum / float_len)
        });
        let centered = |col| {
            let x = load(col);
            k.let_("centered", mean.map_or(x, |mean| x - mean))
        };

        let thread_squares = k.var("thread_squares", 0.0);
        k.for_step("col", local, p.row_len, k.group_size(), |col| {
            let x = centered(col);
            thread_squares.add_assign(x * x);
        });
        let sum_squares = group_sum(k, "sum_squares", thread_squares, subgroup);
        let deviation = (sum_squares / float_len + p.epsilon).sqrt();
        let multiplier = k.let_("multiplier", 1.0 / deviation);

        k.for_step("col", local, p.row_len, k.group_size(), |col| {
            let weight_index = if self.is_instance_norm {
                row % p.channels
            } else {
                col
            };
            let mut result = centered(col) * multiplier;
            if let Some(scale) = scale {
                result = result * k.let_("scale_value", scale.load(weight_index));
            }
            if let Some(bias) = bias {
                result = result + k.let_("bias_value", bias.load(weight_index));
            }
            output.store(row * p.row_len + col, result);
        });
    }
}

#[cfg(test)]
mod tests {
    use rten_gpu_kernel_ng::args::{InputValues, Params};
    use rten_gpu_kernel_ng::{Grid, Kernel};

    use super::{LayerNorm, LayerNormInputs, LayerNormParams};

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

            let kernel = Kernel::from_template(&op);
            let run = |weights_len| {
                let inputs = LayerNormInputs {
                    a: &a[..],
                    scale: op.has_scale.then_some(&scale[..weights_len]),
                    bias: op.has_bias.then_some(&bias[..weights_len]),
                };
                let inputs = kernel.bind_inputs(inputs.values())?;
                let mut buffers: Vec<_> = inputs.into_iter().map(<[f32]>::to_vec).collect();
                buffers.push(vec![0.; a.len()]);
                let grid = Grid::Groups {
                    count: &[n_rows as u32],
                    size: &[4],
                    min_subgroup_size: 2,
                };
                kernel.run(grid, &params.values(), &mut buffers)?;
                Ok::<_, String>(buffers.pop().unwrap())
            };
            let weights_len = if op.is_instance_norm {
                channels
            } else {
                row_len
            };
            for (actual, expected) in run(weights_len).unwrap().iter().zip(&expected) {
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "{op:?} {actual} {expected}"
                );
            }

            // The launch fails if the scale or bias is too short.
            let has_weights = op.has_scale || op.has_bias;
            assert_eq!(run(weights_len - 1).is_err(), has_weights, "{op:?}");
        }
    }
}
