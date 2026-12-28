//! Softmax, using the same buffers, parameters and variants as the kernel in rten-gpu.

use crate::{Chunk, Group, Kernel};

/// Maximum number of dimensions before the last one.
const MAX_OUTER_DIMS: usize = 4;

/// Variants of softmax.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Softmax {
    /// Add the second input to the first.
    pub has_bias: bool,

    /// Return zeros for rows where all inputs are negative infinity, instead of NaNs.
    pub flush_nans: bool,

    /// Return the logarithm of the result.
    pub log: bool,
}

impl Softmax {
    /// Return the variant which rten-gpu identifies with a given code.
    pub fn from_code(code: i32) -> Softmax {
        Softmax {
            has_bias: code & 1 != 0,
            flush_nans: code & 2 != 0,
            log: code & 4 != 0,
        }
    }

    /// Return all variants and their codes.
    pub fn variants() -> [(i32, Kernel); 8] {
        std::array::from_fn(|code| {
            let code = code as i32;
            let softmax = Softmax::from_code(code);
            (code, Kernel::record(|g| softmax.build(g)))
        })
    }

    fn build(self, g: &Group) {
        let row_len = g.param("row_len");
        let a = g.input_rows("a", row_len);
        let bias = g.strided_input_rows::<MAX_OUTER_DIMS>(
            "bias",
            row_len,
            g.param_array("outer_shape"),
            g.param_array("bias_outer_strides"),
            g.param("bias_stride"),
        );
        let out = g.output_rows("result", row_len);

        let load = |c: Chunk| {
            let x = a.load(c);
            if self.has_bias { x + bias.load(c) } else { x }
        };
        let chunks = g.chunks(row_len);

        // This is finite even if all elements are negative infinity.
        let highest = chunks.max(load);
        let sum = chunks.sum(|c| (load(c) - highest).exp());

        if self.log {
            let log_sum = sum.ln();
            chunks.for_each(|c| out.store(c, load(c) - highest - log_sum));
        } else {
            let mut scale = 1.0 / sum;
            if self.flush_nans {
                // The sum is zero if all elements are negative infinity.
                scale = sum.gt(0.0).select(scale, 0.0);
            }
            chunks.for_each(|c| out.store(c, (load(c) - highest).exp() * scale));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Softmax;
    use crate::{Buffers, Params};

    const NEG_INF: f32 = f32::NEG_INFINITY;

    /// Return the softmax of each row, computed in the simplest way.
    fn reference(softmax: Softmax, a: &[f32], bias: &[f32], row_len: usize) -> Vec<f32> {
        let mut result = Vec::new();
        for (a, bias) in a.chunks(row_len).zip(bias.chunks(row_len)) {
            let inputs = a.iter().zip(bias);
            let x: Vec<f64> = inputs
                .map(|(a, b)| f64::from(if softmax.has_bias { a + b } else { *a }))
                .collect();
            let sum: f64 = x.iter().map(|x| x.exp()).sum();
            result.extend(x.iter().map(|x| {
                if softmax.log {
                    (x - sum.ln()) as f32
                } else if softmax.flush_nans && sum == 0. {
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

        let params = Params::new([
            ("row_len", &[row_len as u32][..]),
            ("bias_stride", &[1]),
            ("outer_shape", &[rows as u32, matrices as u32, 1, 1]),
            ("bias_outer_strides", &[0, row_len as u32, 0, 0]),
        ]);
        for (code, kernel) in Softmax::variants() {
            let softmax = Softmax::from_code(code);
            let expected = reference(softmax, &a, &expanded_bias, row_len);
            for lanes in [1, 7, 32, 256] {
                let mut result = vec![0.; a.len()];
                let mut buffers =
                    Buffers::new([("a", &a[..]), ("bias", &bias)], ("result", &mut result));
                kernel.run(&params, &mut buffers, n_rows, lanes).unwrap();
                for (i, (x, y)) in result.iter().zip(&expected).enumerate() {
                    let is_equal = x == y || (x - y).abs() < 1e-5 || (x.is_nan() && y.is_nan());
                    // The result for rows which are all negative infinity is not specified if
                    // this returns the logarithm.
                    let is_masked = softmax.log && !(x.is_finite() && y.is_finite());
                    assert!(is_equal || is_masked, "{softmax:?} {lanes} {i}: {x} {y}");
                }
            }
        }
    }

    #[test]
    fn test_check_launch() {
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
                error: Some("buffer result is too small"),
                n_rows: 3,
                ..valid
            },
            // `n_rows * row_len` is zero as a `u32`.
            Case {
                error: Some("buffer result is too small"),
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
                error: Some("size of zero"),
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
        let (_, kernel) = &Softmax::variants()[1];
        for case in cases {
            let params = Params::new([
                ("row_len", &[case.row_len][..]),
                ("bias_stride", &[case.bias_stride]),
                ("outer_shape", &case.outer_shape),
                ("bias_outer_strides", &[0; 4]),
            ]);
            let mut result = [0.; 10];
            let inputs = [("a", &[1.; 10][..]), ("bias", &[1.; 5])];
            let mut buffers = Buffers::new(inputs, ("result", &mut result));
            let err = kernel.run(&params, &mut buffers, case.n_rows, 4).err();
            match (&err, case.error) {
                (Some(err), Some(expected)) => assert!(err.contains(expected), "{err}"),
                _ => assert_eq!(err.is_some(), case.error.is_some(), "{err:?}"),
            }
        }
    }
}
