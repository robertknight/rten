//! Benchmarks.

use rten_gpu::{BufferPool, Device, GpuError, Tensor};

use super::{device, set_matmul_method, test_tensor, tile_matmuls};
use crate::algorithms::matmul::MatMulMethod;
use crate::{OpEncoder, UnaryOp, Window};

/// Return the shortest time in milliseconds to run an operation, from several runs which each
/// repeat it `n_ops` times.
fn best_time(
    device: &dyn Device,
    n_runs: usize,
    n_ops: usize,
    mut op: impl FnMut(&mut OpEncoder) -> Result<Tensor, GpuError>,
) -> f64 {
    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    let time = (0..n_runs)
        .map(|_| {
            for _ in 0..n_ops {
                op(&mut encoder).unwrap();
            }
            encoder.finish().unwrap() / n_ops as f64
        })
        .fold(f64::MAX, f64::min);
    time * 1000.
}

/// Print the speed of matmuls from transformer models.
#[test]
#[ignore = "benchmark"]
fn bench_matmul() {
    let device = device();
    measure_matmul(device, None);
}

/// Print the speed of matmuls using tiles.
#[test]
#[ignore = "benchmark"]
fn bench_tile_matmul() {
    let device = device();
    for &implementation in tile_matmuls() {
        measure_matmul(device, Some(MatMulMethod::Tiles(implementation)));
    }
}

/// Print the speed of matmuls with few output rows.
#[test]
#[ignore = "benchmark"]
fn bench_matmul_few_rows() {
    let device = device();
    for (depth, cols) in [
        (576, 576),
        (576, 1536),
        (1536, 576),
        (576, 49152),
        (4096, 16),
    ] {
        for transpose in [false, true] {
            // Use different matrices, so they are not in the GPU's cache.
            let n = (100_000_000 / (depth * cols * 4)).max(1);
            let shape = if transpose {
                [cols, depth]
            } else {
                [depth, cols]
            };
            let bs: Vec<_> = (0..n)
                .map(|_| device.tensor(&vec![0.5f32; depth * cols], &shape).unwrap())
                .map(|b| {
                    if transpose {
                        b.permute(&[1, 0]).unwrap()
                    } else {
                        b
                    }
                })
                .collect();
            for rows in [1, 4, 7, 12, 16] {
                let a = device
                    .tensor(&vec![1f32; rows * depth], &[rows, depth])
                    .unwrap();
                let mut best = f64::MAX;
                for _ in 0..8 {
                    let mut enc = OpEncoder::new(device, BufferPool::new()).unwrap();
                    for b in &bs {
                        enc.matmul(&a, b, 1.).unwrap();
                    }
                    best = best.min(enc.finish().unwrap());
                }
                let bytes = (n * depth * cols * 4) as f64;
                println!(
                    "{depth}x{cols} transpose {transpose} rows {rows}: {:.0} GB/s",
                    bytes / best / 1e9
                );
            }
        }
    }
}

fn measure_matmul(device: &dyn Device, method: Option<MatMulMethod>) {
    struct Case {
        a_shape: Vec<usize>,
        b_shape: Vec<usize>,
    }

    for Case { a_shape, b_shape } in [
        Case {
            a_shape: vec![512, 768],
            b_shape: vec![768, 2304],
        },
        Case {
            a_shape: vec![512, 768],
            b_shape: vec![768, 50368],
        },
        Case {
            a_shape: vec![12, 512, 512],
            b_shape: vec![12, 512, 64],
        },
        Case {
            a_shape: vec![12, 512, 64],
            b_shape: vec![12, 64, 512],
        },
    ] {
        let tensor = |shape: &[usize], seed| test_tensor(device, shape, seed);
        let a = tensor(&a_shape, 1);
        let b = tensor(&b_shape, 2);
        let flops = 2 * a.len() * b_shape[b_shape.len() - 1];
        let n_ops = (20_000_000_000 / flops).clamp(2, 60);
        let time = best_time(device, 5, n_ops, |enc| {
            set_matmul_method(enc, method);
            enc.matmul(&a, &b, 1.)
        });
        println!(
            "matmul {a_shape:?} x {b_shape:?}: {:.3} ms, {:.2} TFLOPS",
            time,
            flops as f64 / time / 1e9
        );
    }
}

/// Print the speed of attention, with and without combining its operations.
#[test]
#[ignore = "benchmark"]
fn bench_attention() {
    let device = device();
    // Batch size, number of heads, sequence length and size of each head.
    for [batch, heads, seq, depth] in [
        [1, 6, 32, 64],
        [1, 12, 64, 32],
        [1, 12, 64, 64],
        [1, 12, 128, 32],
        [1, 12, 128, 64],
        [1, 12, 256, 64],
        [1, 12, 512, 64],
        [25, 12, 196, 64],
        [1, 8, 1500, 64],
        [1, 12, 4096, 64],
    ] {
        let tensor = |shape: &[usize], seed| test_tensor(device, shape, seed);
        let shape = [batch, heads, seq, depth];
        let (q, v) = (tensor(&shape, 1), tensor(&shape, 2));
        let k = tensor(&shape, 3).permute(&[0, 1, 3, 2]).unwrap();
        let bias = tensor(&[batch, 1, seq, seq], 4);
        let n_ops = (20_000_000_000 / (4 * q.len() * seq)).clamp(2, 60);

        let measure = |bias: Option<&Tensor>, combine: bool| {
            best_time(device, 5, n_ops, |enc| {
                let scores = enc.matmul(&q, &k, 0.125)?;
                if combine {
                    let weights = enc.softmax_overwrite(&scores, bias, false)?;
                    enc.matmul_overwrite(&weights, &v, 1.)
                } else {
                    let weights = enc.softmax(&scores, bias, false)?;
                    enc.matmul(&weights, &v, 1.)
                }
            })
        };
        println!(
            "attention {shape:?}: {:.3} ms, separate {:.3} ms. With bias {:.3} ms, separate {:.3} ms",
            measure(None, true),
            measure(None, false),
            measure(Some(&bias), true),
            measure(Some(&bias), false),
        );
    }
}

/// Print the speed of convolutions from ResNet-50.
#[test]
#[ignore = "benchmark"]
fn bench_conv() {
    let device = device();
    // Kernel size, stride, input channels, output channels, input size.
    for [kernel, stride, in_c, out_c, in_size] in [
        [7, 2, 3, 64, 224],
        [1, 1, 64, 256, 56],
        [3, 1, 64, 64, 56],
        [3, 2, 128, 128, 56],
        [3, 1, 128, 128, 28],
        [1, 2, 512, 1024, 28],
        [1, 1, 1024, 256, 14],
        [3, 1, 256, 256, 14],
        [3, 2, 512, 512, 14],
        [1, 1, 2048, 512, 7],
        [1, 1, 512, 2048, 7],
        [3, 1, 512, 512, 7],
        [3, 1, 512, 512, 16],
        [3, 1, 32, 32, 128],
        [3, 1, 512, 512, 32],
        [3, 1, 256, 256, 50],
        [3, 1, 64, 64, 200],
        [3, 1, 1024, 256, 64],
        [3, 1, 64, 64, 512],
        [3, 1, 128, 64, 512],
    ] {
        let tensor = |shape: &[usize], seed| test_tensor(device, shape, seed);
        let x = tensor(&[1, in_c, in_size, in_size], 1);
        let weights = tensor(&[out_c, in_c, kernel, kernel], 2);
        let out_size = in_size / stride;
        let window = Window {
            strides: [stride; 2],
            dilations: [1; 2],
            pad_start: [kernel / 2; 2],
            out_size: [out_size; 2],
        };
        let flops = 2 * weights.len() * out_size * out_size;
        let n_ops = (10_000_000_000 / flops).clamp(2, 60);
        let time = best_time(device, 5, n_ops, |enc| {
            enc.conv(&x, &weights, None, 1, &window)
        });
        println!(
            "conv {kernel}x{kernel} stride {stride}, {in_c} -> {out_c}, size {in_size}: {:.3} ms, {:.2} TFLOPS",
            time,
            flops as f64 / time / 1e9
        );
    }
}

/// Print the speed of depthwise convolutions.
#[test]
#[ignore = "benchmark"]
fn bench_conv_depthwise() {
    let device = device();
    // Kernel size, stride, number of channels, input size.
    for [kernel, stride, channels, in_size] in [
        [3, 1, 16, 700],
        [3, 1, 32, 350],
        [3, 1, 64, 175],
        [3, 1, 256, 25],
        [3, 2, 64, 160],
        [5, 1, 64, 40],
        [5, 1, 672, 14],
        [5, 2, 144, 59],
        [7, 1, 96, 56],
        [9, 1, 96, 56],
    ] {
        let tensor = |shape: &[usize], seed| test_tensor(device, shape, seed);
        let x = tensor(&[1, channels, in_size, in_size], 1);
        let weights = tensor(&[channels, 1, kernel, kernel], 2);
        let bias = tensor(&[channels], 3);
        let window = Window {
            strides: [stride; 2],
            dilations: [1; 2],
            pad_start: [kernel / 2; 2],
            out_size: [in_size.div_ceil(stride); 2],
        };
        let measure = |bias: Option<&Tensor>, activation| {
            // Avoid using a lot of memory, as outputs are not reused.
            let n_ops = (30_000_000 / x.len()).clamp(4, 60);
            best_time(device, 12, n_ops, |enc| {
                let y = enc.conv(&x, &weights, bias, channels, &window)?;
                enc.unary_overwrite(activation, &y)
            })
        };
        println!(
            "depthwise {kernel}x{kernel} stride {stride}, {channels} channels, size {in_size}: {:.3} ms, with bias and Relu {:.3} ms",
            measure(None, UnaryOp::Identity),
            measure(Some(&bias), UnaryOp::Relu),
        );
    }
}

/// Print the speed of transposed convolutions.
#[test]
#[ignore = "benchmark"]
fn bench_conv_transpose() {
    let device = device();
    // Kernel size, input channels, output channels, input size.
    for [kernel, in_c, out_c, in_size] in [
        [3, 16, 8, 350],
        [3, 32, 16, 175],
        [3, 32, 32, 88],
        [3, 128, 64, 24],
        [2, 256, 64, 64],
        [2, 64, 32, 128],
        [4, 256, 256, 32],
    ] {
        let tensor = |shape: &[usize], seed| test_tensor(device, shape, seed);
        let x = tensor(&[1, in_c, in_size, in_size], 1);
        let weights = tensor(&[in_c, out_c, kernel, kernel], 2);
        let bias = tensor(&[out_c], 3);
        let window = Window {
            strides: [2; 2],
            dilations: [1; 2],
            pad_start: [(kernel - 1) / 2; 2],
            out_size: [in_size * 2; 2],
        };
        let time = best_time(device, 12, 10, |enc| {
            enc.conv_transpose(&x, &weights, Some(&bias), &window)
        });
        println!(
            "conv_transpose {kernel}x{kernel} stride 2, {in_c} -> {out_c}, size {in_size}: {:.3} ms",
            time
        );
    }
}
