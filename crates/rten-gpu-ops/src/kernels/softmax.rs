//! Softmax, which is written using [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{
    Builder, Expr, Fields, KernelTemplate, Slots, SubgroupNames, group_max, group_sum, inputs,
    params,
};

#[cfg(test)]
use super::all_flags;
use crate::shape::MAX_DIMS;

inputs! {
    /// Inputs of [`Softmax`].
    pub(crate) struct SoftmaxInputs<T> {
        pub a: T,
        pub bias: Option<T>,
    }
}

params! {
    pub(crate) struct SoftmaxParams {
        pub row_len: u32,
        pub bias_stride: u32,

        /// Shape and strides of outer dimensions of `bias`, innermost first.
        pub outer_shape: [u32; MAX_DIMS - 1],
        pub bias_outer_strides: [u32; MAX_DIMS - 1],
    }
}

/// Compute the softmax of each row, using a group of threads for each one.
///
/// Each thread only loads elements that it stores the result for later, so the output can be the
/// same tensor as `a`.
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
    type Inputs = SoftmaxInputs;
    type Params = SoftmaxParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<SoftmaxInputs>,
        p: Fields<'k, SoftmaxParams>,
    ) {
        let a = k.input(inputs.a);
        let bias = self.has_bias.then(|| k.input(inputs.bias));
        let output = k.output();
        let [row] = k.group_position(["row"]);
        let [local] = k.local_position(["local"]);
        let subgroup = k.subgroup(SubgroupNames {
            index: "subgroup",
            lane: "lane",
            count: "n_subgroups",
        });

        let bias = bias.map(|bias| {
            let offset = broadcast_offset(row, p.outer_shape, p.bias_outer_strides);
            (bias, k.let_("bias_offset", offset))
        });
        // Load an element in the group's row.
        let load = |col| {
            let x = k.let_("x", a.load(row * p.row_len + col));
            match bias {
                Some((bias, offset)) => {
                    x + k.let_("bias_value", bias.load(offset + col * p.bias_stride))
                }
                None => x,
            }
        };

        // Find the highest value, which is subtracted to avoid overflow. This is finite even if all
        // elements are negative infinity.
        let thread_max = k.var("thread_max", f32::MIN);
        k.for_step("col", local, p.row_len, k.group_size(), |col| {
            thread_max.max_assign(load(col));
        });
        let highest = group_max(k, "highest", thread_max, subgroup);

        let thread_sum = k.var("thread_sum", 0.0);
        k.for_step("col", local, p.row_len, k.group_size(), |col| {
            thread_sum.add_assign((load(col) - highest).exp());
        });
        let sum = group_sum(k, "sum", thread_sum, subgroup);

        if self.log {
            let log_sum = k.let_("log_sum", sum.ln());
            k.for_step("col", local, p.row_len, k.group_size(), |col| {
                output.store(row * p.row_len + col, load(col) - highest - log_sum);
            });
        } else {
            let scale = if self.flush_nans {
                // The sum is zero if all elements are negative infinity.
                sum.greater_than(0.0).select(1.0 / sum, 0.0)
            } else {
                1.0 / sum
            };
            let scale = k.let_("scale", scale);
            k.for_step("col", local, p.row_len, k.group_size(), |col| {
                let result = (load(col) - highest).exp() * scale;
                output.store(row * p.row_len + col, result);
            });
        }
    }
}

/// Return the offset of a row in a tensor which is broadcast to several dimensions, given the shape
/// and the tensor's strides. The innermost dimension is first.
fn broadcast_offset<'k, const N: usize>(
    row: Expr<'k, u32>,
    shape: [Expr<'k, u32>; N],
    strides: [Expr<'k, u32>; N],
) -> Expr<'k, u32> {
    let mut rest = row;
    let offsets = std::array::from_fn::<_, N, _>(|dim| {
        let position = rest % shape[dim];
        rest = rest / shape[dim];
        position * strides[dim]
    });
    let offset = offsets.into_iter().reduce(|sum, offset| sum + offset);
    offset.expect("there are no dimensions")
}

#[cfg(test)]
mod tests {
    use rten_gpu_kernel_ng::args::{InputValues, Params};
    use rten_gpu_kernel_ng::{Grid, Kernel};

    use super::{Softmax, SoftmaxInputs, SoftmaxParams};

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
            outer_shape: [rows as u32, matrices as u32, 1, 1, 1],
            bias_outer_strides: [0, row_len as u32, 0, 0, 0],
        };
        for op in Softmax::all() {
            let expected = reference(&op, &a, &expanded_bias, row_len);
            let check = |name: &str, result: &[f32]| {
                for (i, (x, y)) in result.iter().zip(&expected).enumerate() {
                    let is_equal = x == y || (x - y).abs() < 1e-5 || (x.is_nan() && y.is_nan());
                    // The result for rows which are all negative infinity is not specified if
                    // this returns the logarithm.
                    let is_masked = op.log && !(x.is_finite() && y.is_finite());
                    assert!(is_equal || is_masked, "{op:?} {name} {i}: {x} {y}");
                }
            };
            let bias = op.has_bias.then_some(&bias[..]);

            let kernel = Kernel::from_template(&op);
            for (group_size, min_subgroup_size) in [(1, 1), (7, 7), (32, 32), (64, 16), (256, 32)] {
                let inputs = SoftmaxInputs { a: &a[..], bias };
                let inputs = kernel.bind_inputs(inputs.values()).unwrap();
                let mut buffers: Vec<Vec<f32>> = inputs.iter().map(|x| x.to_vec()).collect();
                // Use a value which isn't expected, so that this fails if it isn't replaced.
                buffers.push(vec![100.; a.len()]);
                let grid = Grid::Groups {
                    count: &[n_rows as u32],
                    size: &[group_size],
                    min_subgroup_size,
                };
                kernel.run(grid, &params.values(), &mut buffers).unwrap();
                check(&format!("group size {group_size}"), &buffers[inputs.len()]);
            }
        }
    }

    #[test]
    fn test_softmax_launch() {
        struct Case {
            row_len: u32,
            outer_shape: [u32; 5],
            bias_stride: u32,
            n_rows: u32,
            error: Option<&'static str>,
        }
        let valid = Case {
            row_len: 5,
            outer_shape: [2, 1, 1, 1, 1],
            bias_stride: 1,
            n_rows: 2,
            error: None,
        };
        let cases = [
            Case {
                error: Some("\"a\""),
                n_rows: 3,
                ..valid
            },
            // `n_rows * row_len` is zero as a `u32`.
            Case {
                error: Some("\"a\""),
                row_len: 1 << 16,
                n_rows: 1 << 16,
                ..valid
            },
            Case {
                error: Some("\"bias\""),
                bias_stride: 2,
                ..valid
            },
            Case {
                error: Some("zero"),
                outer_shape: [2, 1, 0, 1, 1],
                ..valid
            },
            Case {
                error: Some("end is too large for loop"),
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
        let kernel = Kernel::from_template(&op);
        for case in cases {
            let params = SoftmaxParams {
                row_len: case.row_len,
                bias_stride: case.bias_stride,
                outer_shape: case.outer_shape,
                bias_outer_strides: [0; 5],
            };
            let grid = Grid::Groups {
                count: &[case.n_rows],
                size: &[32],
                min_subgroup_size: 32,
            };
            let result = kernel.check_launch(grid, &params.values(), &[10, 5, 10]);
            match (&result, case.error) {
                (Err(err), Some(expected)) => assert!(err.contains(expected), "{err}"),
                _ => assert_eq!(result.is_err(), case.error.is_some(), "{result:?}"),
            }
        }
    }
}
