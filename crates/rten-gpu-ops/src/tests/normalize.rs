//! Tests for softmax and normalization, and for the other operations on rows.

use rten_gpu::Device;

use super::{check_values, device, eval, for_each_parallel, max_diff, pairs, values};
use crate::ReduceOp;
use crate::kernels::layer_norm::LayerNorm;
use crate::kernels::softmax::Softmax;

/// Check the results of operations on rows.
#[test]
fn test_rows() {
    let device = device();
    let lengths = [1, 31, 70, 600, 3000];
    for_each_parallel(pairs(&lengths, &ReduceOp::ALL), |(len, op)| {
        check_rows(device, len, RowOp::Reduce(op));
    });
    let layer_norms: Vec<_> = LayerNorm::all().filter(|op| !op.is_instance_norm).collect();
    for_each_parallel(pairs(&lengths, &layer_norms), |(len, op)| {
        check_rows(device, len, RowOp::LayerNorm(op));
    });
    let softmaxes: Vec<_> = Softmax::all().collect();
    for_each_parallel(pairs(&lengths, &softmaxes), |(len, op)| {
        check_rows(device, len, RowOp::Softmax(op));
    });
}

enum RowOp {
    Reduce(ReduceOp),
    LayerNorm(LayerNorm),
    Softmax(Softmax),
}

fn check_rows(device: &dyn Device, len: usize, op: RowOp) {
    let n_rows = 3;
    let data = values(n_rows * len, 1);
    let (scale_data, bias_data) = (values(len, 2), values(len, 3));
    let a = device.tensor(&data, &[n_rows, len]).unwrap();
    let scale = device.tensor(&scale_data, &[len]).unwrap();
    let bias = device.tensor(&bias_data, &[len]).unwrap();

    let check = |name: &str, actual: &[f32], compute_row: &dyn Fn(&[f64]) -> Vec<f64>| {
        let data: Vec<f64> = data.iter().map(|x| *x as f64).collect();
        let expected: Vec<f64> = data.chunks(len).flat_map(compute_row).collect();
        assert_eq!(actual.len(), expected.len());
        for (i, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            // The logarithm of a negative sum is NaN.
            if expected.is_nan() && actual.is_nan() {
                continue;
            }
            // Rounding errors in sums increase with the length.
            let tolerance = (2e-5 + 1e-8 * len as f64) * expected.abs().max(1.);
            assert!(
                (*actual as f64 - expected).abs() <= tolerance,
                "{name} length {len} index {i}: {actual} vs {expected}"
            );
        }
    };
    let mean = |row: &[f64]| row.iter().sum::<f64>() / len as f64;
    let square = |row: &[f64]| row.iter().map(|x| x * x).collect::<Vec<_>>();

    match op {
        RowOp::Reduce(op) => {
            let result = eval(device, |enc| enc.reduce(op, &a, 1)).unwrap();
            check(&format!("{op:?}"), &result, &|row| {
                vec![match op {
                    ReduceOp::Mean => mean(row),
                    ReduceOp::Sum => row.iter().sum(),
                    ReduceOp::L2 => square(row).iter().sum::<f64>().sqrt(),
                    ReduceOp::Max => row.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    ReduceOp::Min => row.iter().copied().fold(f64::INFINITY, f64::min),
                    ReduceOp::Product => row.iter().product(),
                    ReduceOp::L1 => row.iter().map(|x| x.abs()).sum(),
                    ReduceOp::SumSquare => square(row).iter().sum(),
                    ReduceOp::LogSum => row.iter().sum::<f64>().ln(),
                    ReduceOp::LogSumExp => row.iter().map(|x| x.exp()).sum::<f64>().ln(),
                }]
            });
        }

        RowOp::LayerNorm(op) => {
            let epsilon = 1e-3;
            let result = eval(device, |enc| {
                let scale = op.has_scale.then_some(&scale);
                let bias = op.has_bias.then_some(&bias);
                enc.layer_norm(&a, 1, scale, bias, epsilon, op.rms)
            })
            .unwrap();
            check(&format!("{op:?}"), &result, &|row| {
                let center = if op.rms { 0. } else { mean(row) };
                let centered: Vec<f64> = row.iter().map(|x| x - center).collect();
                let std_dev = (mean(&square(&centered)) + epsilon as f64).sqrt();
                let normalize = |(i, x): (usize, &f64)| {
                    let scale = if op.has_scale { scale_data[i] } else { 1. };
                    let bias = if op.has_bias { bias_data[i] } else { 0. };
                    x / std_dev * scale as f64 + bias as f64
                };
                centered.iter().enumerate().map(normalize).collect()
            });
        }

        RowOp::Softmax(op) => {
            // Use a column of a larger tensor for the bias, so that it has a stride.
            let mut strided_data = vec![f32::NAN; len * 2];
            for (i, value) in bias_data.iter().enumerate() {
                strided_data[i * 2] = *value;
            }
            let strided_bias = device
                .tensor(&strided_data, &[len, 2])
                .unwrap()
                .permute(&[1, 0])
                .unwrap()
                .slice(0, 0, 1)
                .unwrap();
            let result = eval(device, |enc| {
                enc.softmax(&a, op.has_bias.then_some(&strided_bias), op.flush_nans)
            })
            .unwrap();
            check(&format!("{op:?}"), &result, &|row| {
                let bias = |i: usize| if op.has_bias { bias_data[i] } else { 0. };
                let exp = |(i, x): (usize, &f64)| (x + bias(i) as f64).exp();
                let exp: Vec<f64> = row.iter().enumerate().map(exp).collect();
                let sum: f64 = exp.iter().sum();
                exp.iter().map(|x| x / sum).collect()
            });
        }
    }
}

/// Test softmax with infinities, which are used in attention masks.
#[test]
fn test_softmax() {
    let device = device();
    for_each_parallel([1, 70, 600, 3000], |len| {
        check_softmax(device, len);
    });

    // Use a different bias for each matrix in a batch. The bias doesn't start at
    // the beginning of its buffer.
    let a_data = values(2 * 3 * 4, 1);
    let bias_data = values(3 * 4, 2);
    let a = device.tensor(&a_data, &[2, 3, 4]).unwrap();
    let bias = device.tensor(&bias_data, &[3, 1, 4]).unwrap();
    let bias = bias.slice(0, 1, 3).unwrap();
    let result = eval(device, |enc| enc.softmax(&a, Some(&bias), false)).unwrap();
    let mut expected = Vec::new();
    for (row, x) in a_data.chunks(4).enumerate() {
        let bias = &bias_data[(1 + row / 3) * 4..][..4];
        let exp: Vec<f32> = x.iter().zip(bias).map(|(x, b)| (x + b).exp()).collect();
        let sum: f32 = exp.iter().sum();
        expected.extend(exp.iter().map(|x| x / sum));
    }
    assert!(max_diff(&result, &expected) < 1e-6);
}

fn check_softmax(device: &dyn Device, len: usize) {
    let mut data = values(len * 2, 1);
    data[len..].fill(f32::NEG_INFINITY);
    let a = device.tensor(&data, &[2, len]).unwrap();
    let mut bias_data = values(len, 2);
    if len > 1 {
        bias_data[len / 2] = f32::NEG_INFINITY;
    }
    let bias = device.tensor(&bias_data, &[1, len]).unwrap();

    let result = eval(device, |enc| enc.softmax(&a, Some(&bias), true)).unwrap();

    let exp: Vec<f32> = (0..len).map(|i| (data[i] + bias_data[i]).exp()).collect();
    let sum: f32 = exp.iter().sum();
    let expected: Vec<f32> = exp.iter().map(|x| x / sum).collect();
    assert!(max_diff(&result[..len], &expected) < 1e-6);
    if len > 1 {
        assert_eq!(result[len / 2], 0.);
    }
    assert_eq!(result[len..], vec![0.; len]);

    let result = eval(device, |enc| enc.softmax(&a, None, false)).unwrap();
    assert!(result[len..].iter().all(|x| x.is_nan()));

    // This is accurate for elements where the softmax rounds to zero.
    let mut data = values(len, 1);
    if len > 1 {
        data[len / 2] = -200.;
    }
    let a = device.tensor(&data, &[1, len]).unwrap();
    let result = eval(device, |enc| enc.log_softmax(&a)).unwrap();
    let log_sum = data.iter().map(|x| x.exp()).sum::<f32>().ln();
    let expected: Vec<f32> = data.iter().map(|x| x - log_sum).collect();
    assert!(max_diff(&result, &expected) < 1e-4);
}

/// Test normalizing channels.
#[test]
fn test_instance_norm() {
    let device = device();
    // The long rows are divided between several SIMD groups by some backends.
    for shape in [&[2, 3, 5][..], &[1, 4, 7, 9], &[2, 3, 5000]] {
        let channels = shape[1];
        let data = values(shape.iter().product(), 1);
        let x = device.tensor(&data, shape).unwrap();
        let scale = values(channels, 2);
        let bias = values(channels, 3);
        let scale_tensor = device.tensor(&scale, &[channels]).unwrap();
        let bias_tensor = device.tensor(&bias, &[channels]).unwrap();

        let result = eval(device, |enc| {
            enc.instance_norm(&x, &scale_tensor, &bias_tensor, 1e-5)
        })
        .unwrap();

        let row_len = data.len() / (shape[0] * channels);
        let mut expected = Vec::new();
        for (i, row) in data.chunks(row_len).enumerate() {
            let mean = row.iter().sum::<f32>() / row_len as f32;
            let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / row_len as f32;
            let multiplier = scale[i % channels] / (variance + 1e-5).sqrt();
            expected.extend(
                row.iter()
                    .map(|x| (x - mean) * multiplier + bias[i % channels]),
            );
        }
        let diff = max_diff(&result, &expected);
        assert!(diff < 1e-3, "{shape:?}: {diff}");
    }
}

#[test]
fn test_batch_norm() {
    let device = device();
    let data = values(2 * 3 * 4, 1);
    let a = device.tensor(&data, &[2, 3, 4]).unwrap();
    let [scale, bias, mean, variance] = [
        [1., 2., 3f32],
        [0.5, -0.5, 1.],
        [0.1, 0.2, 0.3],
        [0.5, 1., 2.],
    ];
    let weights = [scale, bias, mean, variance].map(|x| device.tensor(&x, &[3]).unwrap());
    let epsilon = 0.01;
    let result = eval(device, |enc| {
        enc.batch_norm(&a, weights.each_ref(), epsilon)
    });
    let expected: Vec<f32> = (data.iter().enumerate())
        .map(|(i, x)| {
            let channel = i / 4 % 3;
            let std_dev = (variance[channel] + epsilon).sqrt();
            (x - mean[channel]) / std_dev * scale[channel] + bias[channel]
        })
        .collect();
    check_values("batch_norm", &result.unwrap(), &expected);
}

#[test]
fn test_lp_norm() {
    let device = device();
    for len in [1, 70, 3000] {
        let mut data = values(len * 3, 1);
        data[len..len * 2].fill(0.);
        let a = device.tensor(&data, &[3, len]).unwrap();
        for l1 in [false, true] {
            let result = eval(device, |enc| enc.lp_norm(&a, l1)).unwrap();
            let expected: Vec<f32> = (data.chunks(len))
                .flat_map(|row| {
                    let norm: f32 = if l1 {
                        row.iter().map(|x| x.abs()).sum()
                    } else {
                        row.iter().map(|x| x * x).sum::<f32>().sqrt()
                    };
                    row.iter()
                        .map(move |x| if norm == 0. { 0. } else { x / norm })
                })
                .collect();
            check_values("lp_norm", &result, &expected);
        }
    }
}
