//! Tests for matrix multiplication.

use rten_gpu::{Device, GpuError};

use super::{
    device, eval, eval_tensor, for_each_parallel, max_diff, pairs, set_matmul_method, tile_matmuls,
    values,
};
use crate::algorithms::matmul::MatMulMethod;

/// Test matmuls with various sizes, strides and batches.
#[test]
fn test_matmul() {
    let device = device();
    check_matmul(device, None);
}

/// Test matmuls using each type of tile.
#[test]
fn test_tile_matmul() {
    let device = device();
    for &implementation in tile_matmuls() {
        let method = Some(MatMulMethod::Tiles(implementation));
        check_matmul(device, method);
        check_matmul_bias(device, method);
    }
}

fn check_matmul(device: &dyn Device, method: Option<MatMulMethod>) {
    struct Case {
        batch: usize,
        rows: usize,
        depth: usize,
        cols: usize,
        transpose_a: bool,
        transpose_b: bool,
        /// Use the same `b` matrix for all batches.
        single_b: bool,
    }

    let mut cases = Vec::new();
    let sizes = [
        (1, 1, 1, 1),
        (1, 1, 576, 300),
        (2, 4, 37, 129),
        (1, 32, 16, 32),
        (1, 64, 64, 96),
        (2, 33, 17, 31),
        (3, 7, 100, 130),
        (2, 70, 40, 65),
        (2, 12, 24, 20),
        (1, 50, 200, 49),
        (2, 9, 130, 100),
        (1, 100, 128, 5),
    ];
    let flags: Vec<i32> = (0..8).collect();
    for ((batch, rows, depth, cols), flags) in pairs(&sizes, &flags) {
        cases.push(Case {
            batch,
            rows,
            depth,
            cols,
            transpose_a: flags & 1 != 0,
            transpose_b: flags & 2 != 0,
            single_b: flags & 4 != 0,
        });
    }

    for_each_parallel(cases, |case| {
        let Case {
            batch,
            rows,
            depth,
            cols,
            transpose_a,
            transpose_b,
            single_b,
        } = case;

        let make = |batch: Option<usize>, rows, cols, transpose, seed| {
            let data = values(batch.unwrap_or(1) * rows * cols, seed);
            let (d0, d1) = if transpose {
                (cols, rows)
            } else {
                (rows, cols)
            };
            let shape: Vec<usize> = batch.into_iter().chain([d0, d1]).collect();
            let tensor = device.tensor(&data, &shape).unwrap();
            let tensor = match (transpose, batch) {
                (true, Some(_)) => tensor.permute(&[0, 2, 1]).unwrap(),
                (true, None) => tensor.permute(&[1, 0]).unwrap(),
                (false, _) => tensor,
            };
            let get = move |b: usize, r: usize, c: usize| {
                let index = if transpose {
                    c * rows + r
                } else {
                    r * cols + c
                };
                data[b * rows * cols + index]
            };
            (tensor, get)
        };
        let (a, get_a) = make(Some(batch), rows, depth, transpose_a, 1);
        let (b, get_b) = make((!single_b).then_some(batch), depth, cols, transpose_b, 2);

        let result = eval(device, |enc| {
            set_matmul_method(enc, method);
            enc.matmul(&a, &b, 0.5)
        })
        .unwrap();

        let mut expected = Vec::new();
        for i in 0..batch {
            for r in 0..rows {
                for c in 0..cols {
                    let b_index = if single_b { 0 } else { i };
                    expected.push(
                        (0..depth)
                            .map(|k| get_a(i, r, k) * get_b(b_index, k, c) * 0.5)
                            .sum(),
                    );
                }
            }
        }
        let diff = max_diff(&result, &expected);
        assert!(
            diff < 1e-4,
            "{batch}x{rows}x{depth}x{cols} {transpose_a} {transpose_b} {single_b}: {diff}"
        );
    });
}

/// Test adding a bias to each column of a matmul's output.
#[test]
fn test_matmul_bias() {
    let device = device();
    check_matmul_bias(device, None);
}

fn check_matmul_bias(device: &dyn Device, method: Option<MatMulMethod>) {
    // Cover cases that use different kernels.
    let sizes = [[1, 1, 40, 70], [2, 3, 16, 130], [2, 40, 24, 67]];
    for_each_parallel(
        pairs(&sizes, &[false, true]),
        |([batch, rows, depth, cols], transpose)| {
            let a_data = values(batch * rows * depth, 1);
            let b_data = values(depth * cols, 2);
            let bias_data = values(cols * 2, 3);
            let a = device.tensor(&a_data, &[batch, rows, depth]).unwrap();
            let b = device.tensor(&b_data, &[depth, cols]).unwrap();
            // Use a bias which is not contiguous.
            let bias = device.tensor(&bias_data, &[cols, 2]).unwrap();
            let bias = bias.slice(1, 0, 1).unwrap().squeeze(1).unwrap();

            let b = if transpose {
                eval_tensor(device, |enc| enc.contiguous(&b.permute(&[1, 0])?))
                    .permute(&[1, 0])
                    .unwrap()
            } else {
                b.clone()
            };
            let result = eval(device, |enc| {
                set_matmul_method(enc, method);
                enc.matmul_add(&a, &b, 0.5, Some(&bias))
            })
            .unwrap();
            let expected: Vec<f32> = (0..batch * rows * cols)
                .map(|i| {
                    let (row, col) = (i / cols, i % cols);
                    let product: f32 = (0..depth)
                        .map(|k| a_data[row * depth + k] * b_data[k * cols + col])
                        .sum();
                    product * 0.5 + bias_data[col * 2]
                })
                .collect();
            assert!(max_diff(&result, &expected) < 1e-4);
        },
    );

    let a = device.tensor(&[1f32; 4], &[2, 2]).unwrap();
    let bias = device.tensor(&[1f32], &[1]).unwrap();
    let result = eval(device, |enc| enc.matmul_add(&a, &a, 1., Some(&bias)));
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}

/// Test that matrix multiplication is only less accurate when TF32 is enabled.
#[test]
#[cfg(feature = "test-cuda")]
fn test_tf32() {
    let device = device();
    let n = 64;
    let (a_data, b_data) = (values(n * n, 1), values(n * n, 2));
    let a = device.tensor(&a_data, &[n, n]).unwrap();
    let b = device.tensor(&b_data, &[n, n]).unwrap();
    let expected: Vec<f32> = (0..n * n)
        .map(|i| {
            (0..n)
                .map(|k| a_data[i / n * n + k] * b_data[k * n + i % n])
                .sum()
        })
        .collect();
    for (tf32, tolerance) in [(true, 1e-1), (false, 1e-4)] {
        let result = eval(device, |enc| {
            enc.set_tf32(tf32);
            enc.matmul(&a, &b, 1.)
        });
        assert!(max_diff(&result.unwrap(), &expected) < tolerance);
    }

    // The setting doesn't affect later encoders.
    let result = eval(device, |enc| {
        enc.set_tf32(true);
        enc.matmul(&a, &b, 1.)
    });
    result.unwrap();
    let result = eval(device, |enc| enc.matmul(&a, &b, 1.)).unwrap();
    assert!(max_diff(&result, &expected) < 1e-4);
}
