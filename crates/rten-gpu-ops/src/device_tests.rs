//! Tests and benchmarks of operations.
//!
//! These run on the CPU by default, or on a GPU if the feature for a backend is enabled,
//! such as `test-cuda`.

use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::{LazyLock, Mutex};

use rten_gpu::backend::{KernelFormat, Language};
use rten_gpu::{
    BufferPool, DataType, Device, Element, Encoder, GpuError, Grid, KernelCall, Tensor,
};
use rten_gpu_kernel::NoInputs;

use crate::algorithms::conv::{Conv, conv};
use crate::algorithms::matmul::{MatMul, MatMulMethod, MatMulOptions, matmul};
use crate::kernels::elementwise::{Fill, FillParams};
use crate::kernels::matmul::TileMatMul;
use crate::kernels::params::{MatMulParams, WindowParams};
use crate::kernels::rows::{LayerNorm, Softmax};
use crate::kernels::variants::kernel_variants;
use crate::{
    BinaryOp, CompareOp, Direction, Interpolation, LogicalOp, OpEncoder, PoolOp, RecurrentInputs,
    ReduceOp, ResizeAxis, UnaryOp, Window,
};

/// Connect to the device to test.
#[allow(unreachable_code)] // If a GPU is used
fn connect() -> Box<dyn Device> {
    #[cfg(feature = "test-cuda")]
    return Box::new(rten_cuda::CudaDevice::new().unwrap());
    #[cfg(all(feature = "test-metal", target_os = "macos"))]
    return Box::new(rten_metal::MetalDevice::new().unwrap());
    #[cfg(feature = "test-vulkan")]
    return Box::new(rten_vulkan::VulkanDevice::new().unwrap());

    Box::new(rten_gpu::testing::CpuDevice)
}

fn device() -> &'static dyn Device {
    static DEVICE: LazyLock<Box<dyn Device>> = LazyLock::new(connect);
    DEVICE.as_ref()
}

/// Return the tile matmuls that the device supports.
fn tile_matmuls() -> &'static [TileMatMul] {
    match device().kernel_format() {
        KernelFormat::Recorded => &[
            TileMatMul::Blocks,
            TileMatMul::Shared,
            TileMatMul::SmallShared,
        ],
        KernelFormat::Source(Language::Metal) => &[TileMatMul::Blocks, TileMatMul::Shared],
        KernelFormat::Source(Language::Cuda) => &[TileMatMul::Shared],
        KernelFormat::SpirV => &[TileMatMul::SmallShared],
    }
}

/// Return the default for the device, which is `None`, and the methods that use tiles.
fn matmul_methods() -> impl Iterator<Item = Option<MatMulMethod>> {
    let tiles = tile_matmuls().iter().copied().map(MatMulMethod::Tiles);
    [None].into_iter().chain(tiles.map(Some))
}

/// Return all combinations of items from two lists.
fn pairs<A: Clone, B: Clone>(a: &[A], b: &[B]) -> Vec<(A, B)> {
    a.iter()
        .flat_map(|a| b.iter().map(|b| (a.clone(), b.clone())))
        .collect()
}

/// Call a function with each item, using several threads.
///
/// This reduces the time for tests which use many kernels, on devices where compiling them is slow.
fn for_each_parallel<T: Send>(
    items: impl IntoIterator<Item = T, IntoIter: Send>,
    check: impl Fn(T) + Sync,
) {
    const N_THREADS: usize = 8;

    let items = Mutex::new(items.into_iter());
    let next = || items.lock().unwrap().next();
    std::thread::scope(|scope| {
        for _ in 0..N_THREADS {
            scope.spawn(|| {
                while let Some(item) = next() {
                    check(item);
                }
            });
        }
    });
}

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 7919 + seed * 104_729) % 2003) as f32 / 1001. - 1.)
        .collect()
}

fn test_tensor(device: &dyn Device, shape: &[usize], seed: usize) -> Tensor {
    device
        .tensor(&values(shape.iter().product(), seed), shape)
        .unwrap()
}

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

/// Check that results are close to the expected values.
fn check_values(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() < 1e-5,
            "{name} index {i}: {actual} vs {expected}"
        );
    }
}

fn eval(
    device: &dyn Device,
    op: impl FnOnce(&mut OpEncoder) -> Result<Tensor, GpuError>,
) -> Result<Vec<f32>, GpuError> {
    eval_with_type(device, op)
}

/// Compute a tensor which contains elements of type `T`.
fn eval_with_type<T: Element>(
    device: &dyn Device,
    op: impl FnOnce(&mut OpEncoder) -> Result<Tensor, GpuError>,
) -> Result<Vec<T>, GpuError> {
    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    let out = op(&mut encoder)?;
    let out = encoder.contiguous(&out)?;
    encoder.finish()?;
    let mut data = Vec::new();
    encoder.read(&out, &mut data)?;
    Ok(data)
}

/// Compute a tensor which can be used by other encoders.
fn eval_tensor(
    device: &dyn Device,
    op: impl FnOnce(&mut OpEncoder) -> Result<Tensor, GpuError>,
) -> Tensor {
    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    let out = op(&mut encoder).unwrap();
    encoder.finish().unwrap();
    out
}

/// Return the largest difference between two lists of values, or NaN if any difference is NaN.
fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        // `f32::max` ignores NaNs.
        .fold(0., |max, diff| {
            if diff.is_nan() || diff > max {
                diff
            } else {
                max
            }
        })
}

/// Compute a convolution. The number of groups is determined by the shapes.
fn conv_reference(
    x: &[f32],
    [batch, channels, in_h, in_w]: [usize; 4],
    weights: &[f32],
    [out_channels, group_in, kernel_h, kernel_w]: [usize; 4],
    bias: Option<&[f32]>,
    window: &Window,
) -> Vec<f32> {
    let group_out = out_channels / (channels / group_in);
    let kernel_len = group_in * kernel_h * kernel_w;
    let [out_h, out_w] = window.out_size;
    let mut out = Vec::new();
    for i in 0..batch * out_channels * out_h * out_w {
        let (out_x, out_y) = (i % out_w, i / out_w % out_h);
        let image = i / (out_h * out_w);
        let (out_c, n) = (image % out_channels, image / out_channels);
        let mut sum = bias.map_or(0., |bias| bias[out_c]);
        for k in 0..kernel_len {
            let in_c = out_c / group_out * group_in + k / (kernel_h * kernel_w);
            let (kernel_x, kernel_y) = (k % kernel_w, k / kernel_w % kernel_h);
            let y = out_y * window.strides[0] + kernel_y * window.dilations[0];
            let x_pos = out_x * window.strides[1] + kernel_x * window.dilations[1];
            let y = y.wrapping_sub(window.pad_start[0]);
            let x_pos = x_pos.wrapping_sub(window.pad_start[1]);
            if y < in_h && x_pos < in_w {
                let index = ((n * channels + in_c) * in_h + y) * in_w + x_pos;
                sum += weights[out_c * kernel_len + k] * x[index];
            }
        }
        out.push(sum);
    }
    out
}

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

/// Use an implementation of matmuls instead of the default for the device, if it is set.
fn set_matmul_method(encoder: &mut OpEncoder, method: Option<MatMulMethod>) {
    let options = &mut encoder.matmul_options;
    options.method = method.unwrap_or(options.method);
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

/// Test operations which can be combined with the unary operation after them.
#[test]
fn test_activation() {
    let device = device();
    type Compute<'a> = &'a (dyn Fn(&mut OpEncoder) -> Result<Tensor, GpuError> + Sync);

    let x = device
        .tensor(&values(2 * 3 * 12 * 13, 1), &[2, 3, 12, 13])
        .unwrap();
    let weights = device
        .tensor(&values(20 * 3 * 9, 2), &[20, 3, 3, 3])
        .unwrap();
    let pointwise_weights = device.tensor(&values(20 * 3, 2), &[20, 3, 1, 1]).unwrap();
    let bias = device.tensor(&values(20, 3), &[20]).unwrap();
    let matrix = device.tensor(&values(13 * 35, 4), &[13, 35]).unwrap();
    let window = |pad: usize| Window {
        strides: [1, 1],
        dilations: [1, 1],
        pad_start: [pad, pad],
        out_size: [12, 13],
    };

    let computations: [(&str, Compute); 6] = [
        ("conv", &|enc| {
            enc.conv(&x, &weights, Some(&bias), 1, &window(1))
        }),
        ("pointwise conv", &|enc| {
            enc.conv(&x, &pointwise_weights, None, 1, &window(0))
        }),
        ("matmul", &|enc| enc.matmul(&x, &matrix, 0.5)),
        ("matmul with few rows", &|enc| {
            enc.matmul(&x.slice(2, 0, 2)?, &matrix, 0.5)
        }),
        ("matmul with few rows, transposed", &|enc| {
            enc.matmul(&x.slice(2, 0, 2)?, &x.permute(&[0, 1, 3, 2])?, 0.5)
        }),
        ("binary", &|enc| {
            enc.binary(BinaryOp::Sub, &x, &x.slice(3, 1, 2)?)
        }),
    ];
    for_each_parallel(
        pairs(&computations, &UnaryOp::ALL),
        |((name, compute), op)| {
            let result = eval(device, |enc| {
                let y = compute(enc)?;
                let y = enc.reshape(&y, &[y.len()])?;
                enc.unary_overwrite(op, &y)
            });
            let expected = eval(device, |enc| {
                let y = compute(enc)?;
                enc.unary(op, &y)
            });
            for (actual, expected) in result.unwrap().into_iter().zip(expected.unwrap()) {
                let tolerance = 1e-5 * expected.abs().max(1.);
                assert!(
                    (actual - expected).abs() <= tolerance
                        || (actual == expected || !expected.is_finite()),
                    "{name} {op:?}: {actual} vs {expected}"
                );
            }
        },
    );

    // Check cases where operations can't be combined, or are not adjacent.
    let a = device.tensor(&[1f32, 2., 3.], &[3]).unwrap();
    let result = eval(device, |enc| {
        // There is already an activation.
        let sum = enc.binary(BinaryOp::Add, &a, &a)?;
        let sum = enc.unary_overwrite(UnaryOp::Neg, &sum)?;
        let sum = enc.unary_overwrite(UnaryOp::Exp, &sum)?;

        // The activation is applied to part of the output.
        let product = enc.binary(BinaryOp::Mul, &a, &a)?;
        let part = enc.unary_overwrite(UnaryOp::Neg, &product.slice(0, 1, 3)?)?;

        // There is an unrelated operation in between.
        let unrelated = enc.binary(BinaryOp::Add, &a, &a)?;
        let other = enc.unary(UnaryOp::Neg, &a)?;
        let unrelated = enc.unary_overwrite(UnaryOp::Neg, &unrelated)?;

        // Another operation uses the output first.
        let difference = enc.binary(BinaryOp::Sub, &a, &product)?;
        let copy = enc.unary(UnaryOp::Identity, &difference)?;
        let difference = enc.unary_overwrite(UnaryOp::Neg, &difference)?;
        enc.concat(&[sum, part, other, unrelated, copy, difference], 0)
    });
    let expected = [
        (-2f32).exp(),
        (-4f32).exp(),
        (-6f32).exp(),
        -4.,
        -9.,
        -1.,
        -2.,
        -3.,
        -2.,
        -4.,
        -6.,
        0.,
        -2.,
        -6.,
        0.,
        2.,
        6.,
    ];
    assert!(max_diff(&result.unwrap(), &expected) < 1e-5);
}

/// Test copying a tensor with the maximum number of dimensions, where none can be merged.
#[test]
fn test_max_dims() {
    let device = device();
    let shape = [2, 3, 4, 2, 3, 2];
    let data = values(shape.iter().product(), 1);
    let reversed = device
        .tensor(&data, &shape)
        .unwrap()
        .permute(&[5, 4, 3, 2, 1, 0])
        .unwrap();

    let result = eval(device, |enc| enc.contiguous(&reversed)).unwrap();

    let mut expected = Vec::new();
    for out_index in 0..data.len() {
        // Convert the position in the output to a position in the input.
        let (mut rest, mut index, mut stride) = (out_index, 0, data.len());
        for size in shape {
            stride /= size;
            index += (rest % size) * stride;
            rest /= size;
        }
        expected.push(data[index]);
    }
    assert_eq!(result, expected);

    let too_many = device
        .tensor(&values(128, 1), &[2; 7])
        .unwrap()
        .permute(&[6, 5, 4, 3, 2, 1, 0])
        .unwrap();
    let result = eval(device, |enc| enc.contiguous(&too_many));
    assert!(matches!(result, Err(GpuError::Unsupported(_))));
}

/// Test a binary operation with transposed and broadcast inputs.
#[test]
fn test_binary() {
    let device = device();
    let a_data = values(24, 1);
    let b_data = values(12, 2);
    let a = device
        .tensor(&a_data, &[4, 3, 2])
        .unwrap()
        .permute(&[2, 0, 1])
        .unwrap();
    let b = device.tensor(&b_data, &[4, 3]).unwrap();

    let result = eval(device, |enc| enc.binary(BinaryOp::Sub, &a, &b)).unwrap();

    let mut expected = Vec::new();
    for i in 0..2 {
        for j in 0..4 {
            for k in 0..3 {
                expected.push(a_data[(j * 3 + k) * 2 + i] - b_data[j * 3 + k]);
            }
        }
    }
    assert_eq!(result, expected);

    let invalid = device.tensor(&b_data, &[2, 6]).unwrap();
    let result = eval(device, |enc| enc.binary(BinaryOp::Sub, &a, &invalid));
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}

/// Compute the error function.
fn erf(x: f64) -> f64 {
    if x.abs() > 6. {
        return x.signum();
    }
    // Sum a series whose terms have the same sign, so there is no cancellation.
    let mut term = x;
    let mut sum = x;
    for n in 1..200 {
        term *= 2. * x * x / (2 * n + 1) as f64;
        sum += term;
    }
    std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp() * sum
}

/// Compute the expected result of a unary operation.
fn unary_reference(op: UnaryOp, x: f64) -> f64 {
    match op {
        UnaryOp::Identity => x,
        UnaryOp::Erf => erf(x),
        UnaryOp::Exp => x.exp(),
        UnaryOp::Gelu => 0.5 * x * (1. + erf(x * std::f64::consts::FRAC_1_SQRT_2)),
        UnaryOp::ApproxGelu => {
            let y = (2. / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
            0.5 * x * (1. + y.tanh())
        }
        UnaryOp::Neg => -x,
        UnaryOp::Relu => x.max(0.),
        UnaryOp::Sigmoid => 1. / (1. + (-x).exp()),
        UnaryOp::Silu => x / (1. + (-x).exp()),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Abs => x.abs(),
        UnaryOp::Cos => x.cos(),
        UnaryOp::Sin => x.sin(),
        UnaryOp::Log => x.ln(),
        UnaryOp::Reciprocal => 1. / x,
        UnaryOp::Ceil => x.ceil(),
        UnaryOp::Floor => x.floor(),
        UnaryOp::Softplus => x.max(0.) + (-x.abs()).exp().ln_1p(),
        UnaryOp::Acos => x.acos(),
        UnaryOp::Acosh => x.acosh(),
        UnaryOp::Asin => x.asin(),
        UnaryOp::Asinh => x.asinh(),
        UnaryOp::Atan => x.atan(),
        UnaryOp::Atanh => x.atanh(),
        UnaryOp::Cosh => x.cosh(),
        UnaryOp::Round => x.round_ties_even(),
        UnaryOp::Sign if x == 0. => 0.,
        UnaryOp::Sign => x.signum(),
        UnaryOp::Sinh => x.sinh(),
        UnaryOp::Softsign => x / (1. + x.abs()),
        UnaryOp::Tan => x.tan(),
        UnaryOp::LeakyRelu { alpha } => x.max(0.) + alpha as f64 * x.min(0.),
        UnaryOp::Clip { min, max } => x.clamp(min as f64, max as f64),
        UnaryOp::HardSwish => x * (x / 6. + 0.5).clamp(0., 1.),
        UnaryOp::HardSigmoid { alpha, beta } => (alpha as f64 * x + beta as f64).clamp(0., 1.),
        UnaryOp::Elu { alpha } if x < 0. => alpha as f64 * x.exp_m1(),
        UnaryOp::Elu { .. } => x,
        UnaryOp::Swish { alpha } => x / (1. + (-alpha as f64 * x).exp()),
    }
}

/// Compute the expected result of a binary operation.
fn binary_reference(op: BinaryOp, x: f64, y: f64) -> f64 {
    match op {
        BinaryOp::Add => x + y,
        BinaryOp::Sub => x - y,
        BinaryOp::Mul => x * y,
        BinaryOp::Div => x / y,
        BinaryOp::Pow => x.powf(y),
        BinaryOp::Min => x.min(y),
        BinaryOp::Max => x.max(y),
        BinaryOp::Mod => {
            let rem = x % y;
            if rem * y < 0. { rem + y } else { rem }
        }
        BinaryOp::Fmod => x % y,
        BinaryOp::PRelu if x < 0. => x * y,
        BinaryOp::PRelu => x,
    }
}

/// Check the results of elementwise operations.
#[test]
fn test_elementwise() {
    let device = device();
    let mut x: Vec<f32> = (-400..=400).map(|i| i as f32 * 0.05).collect();
    // Range reduction in `sin` and `cos` is accurate up to this size.
    x.extend((0..800).map(|i| i as f32 * 10.123));
    x.extend([1e-5, 1000.3, -5000.7, 1e10, -1e10, f32::NEG_INFINITY]);

    let check = |name: &str, inputs: [f32; 2], actual: f32, expected: f64| {
        // Results are unspecified if there are infinities or NaNs, except that
        // attention masks can contain negative infinity.
        let expected = expected as f32;
        let is_mask = inputs.contains(&f32::NEG_INFINITY) && ["Identity", "Add"].contains(&name);
        if is_mask {
            assert_eq!(actual, expected, "{name}{inputs:?}");
            return;
        }
        if !expected.is_finite() || !inputs.iter().all(|x| x.is_finite()) {
            return;
        }
        let tolerance = 2e-6 + 2e-5 * expected.abs();
        assert!(
            (actual - expected).abs() <= tolerance,
            "{name}{inputs:?}: {actual} vs {expected}"
        );
    };

    let a = device.tensor(&x, &[x.len()]).unwrap();
    for_each_parallel(UnaryOp::ALL, |op| {
        let result = eval(device, |enc| enc.unary(op, &a)).unwrap();
        for (x, actual) in x.iter().zip(result) {
            // These are not accurate for large inputs.
            if matches!(op, UnaryOp::Sin | UnaryOp::Cos) && x.abs() > 8192. {
                continue;
            }
            let expected = unary_reference(op, *x as f64);
            // Errors in the input are magnified near the asymptotes of `tan`.
            if op == UnaryOp::Tan && (x.abs() > 8192. || expected.abs() > 10.) {
                continue;
            }
            check(&format!("{op:?}"), [*x, 0.], actual, expected);
        }
    });

    let y = [-3., -2., -0.5, 0., 0.5, 1., 2., 3., f32::NEG_INFINITY];
    let a = device.tensor(&x, &[x.len(), 1]).unwrap();
    let b = device.tensor(&y, &[1, y.len()]).unwrap();
    for_each_parallel(BinaryOp::ALL, |op| {
        let result = eval(device, |enc| enc.binary(op, &a, &b)).unwrap();
        for (i, actual) in result.into_iter().enumerate() {
            let inputs = [x[i / y.len()], y[i % y.len()]];
            let is_remainder = matches!(op, BinaryOp::Mod | BinaryOp::Fmod);
            if is_remainder && (inputs[0] / inputs[1]).abs() > 1e7 {
                continue;
            }
            let expected = binary_reference(op, inputs[0] as f64, inputs[1] as f64);
            check(&format!("{op:?}"), inputs, actual, expected);
        }
    });
}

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

#[test]
fn test_arg_max() {
    let device = device();
    // The last length uses several subgroups.
    for len in [1, 31, 70, 600, 3000] {
        // Each row contains its highest value twice, except for the last one.
        let positions = [0, len / 3, len / 2, len - 1];
        let mut data = values(positions.len() * len, 1);
        for (row, position) in data.chunks_exact_mut(len).zip(positions) {
            row[position] = 2.;
            row[(position + len / 4).min(len - 1)] = 2.;
        }
        // Rows which contain negative infinities.
        let mut masked = vec![f32::NEG_INFINITY; len * 2];
        masked[len - 1] = -5.;
        data.extend(masked);
        let n_rows = positions.len() + 2;

        let a = device.tensor(&data, &[n_rows, len]).unwrap();
        let result: Vec<i32> = eval_with_type(device, |enc| {
            let result = enc.arg_max(&a, false)?;
            assert_eq!(result.dtype(), DataType::Int32);
            assert_eq!(result.shape(), [n_rows]);
            Ok(result)
        })
        .unwrap();
        let expected = positions.into_iter().chain([len - 1, 0]);
        let expected: Vec<i32> = expected.map(|position| position as i32).collect();
        assert_eq!(result, expected, "length {len}");

        let negated: Vec<f32> = data.iter().map(|x| -x).collect();
        let a = device.tensor(&negated, &[n_rows, len]).unwrap();
        let result: Vec<i32> = eval_with_type(device, |enc| enc.arg_max(&a, true)).unwrap();
        assert_eq!(result, expected, "minimum, length {len}");
    }

    for shape in [&[2, 0][..], &[]] {
        let a = device
            .tensor(&vec![0.; shape.iter().product()], shape)
            .unwrap();
        let result = eval_with_type::<i32>(device, |enc| enc.arg_max(&a, false));
        assert!(result.is_err(), "{shape:?}");
    }
}

/// Test comparisons and other operations which return integers.
#[test]
fn test_int_outputs() {
    let device = device();
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let x = [1., -2.7, 3.5, 0., -0.0, 1e6, inf, -inf, nan];
    let y = [1f32, 0., 4.];
    let x_ints = [0, 1, -1, i32::MIN, i32::MAX, 7, -8];
    let y_ints = [0, -1, 7];
    let tensors = [
        device.tensor(&x, &[x.len(), 1]).unwrap(),
        device.tensor(&y, &[y.len()]).unwrap(),
        device.tensor(&x_ints, &[x_ints.len(), 1]).unwrap(),
        device.tensor(&y_ints, &[y_ints.len()]).unwrap(),
    ];
    let [x_tensor, y_tensor, x_int_tensor, y_int_tensor] = &tensors;

    fn compare<T: PartialOrd>(op: CompareOp, x: T, y: T) -> i32 {
        i32::from(match op {
            CompareOp::Equal => x == y,
            CompareOp::Less => x < y,
            CompareOp::LessOrEqual => x <= y,
        })
    }
    for op in CompareOp::ALL {
        let result =
            eval_with_type::<i32>(device, |enc| enc.compare(op, x_tensor, y_tensor)).unwrap();
        let expected = pairs(&x, &y).into_iter().map(|(x, y)| compare(op, x, y));
        assert_eq!(result, expected.collect::<Vec<_>>(), "{op:?}");

        let result =
            eval_with_type::<i32>(device, |enc| enc.compare(op, x_int_tensor, y_int_tensor));
        let expected = pairs(&x_ints, &y_ints).into_iter();
        let expected = expected.map(|(x, y)| compare(op, x, y));
        assert_eq!(result.unwrap(), expected.collect::<Vec<_>>(), "{op:?}");
    }

    for op in LogicalOp::ALL {
        let result =
            eval_with_type::<i32>(device, |enc| enc.logical(op, x_int_tensor, y_int_tensor));
        let expected = pairs(&x_ints, &y_ints).into_iter().map(|(x, y)| {
            let (x, y) = (x != 0, y != 0);
            i32::from(match op {
                LogicalOp::And => x && y,
                LogicalOp::Or => x || y,
                LogicalOp::Xor => x != y,
            })
        });
        assert_eq!(result.unwrap(), expected.collect::<Vec<_>>(), "{op:?}");
    }

    let result: Vec<i32> = eval_with_type(device, |enc| enc.is_nan(x_tensor)).unwrap();
    assert_eq!(result, x.map(|x| i32::from(x.is_nan())));
    let result: Vec<i32> = eval_with_type(device, |enc| enc.is_inf(x_tensor)).unwrap();
    assert_eq!(result, x.map(|x| i32::from(x.is_infinite())));

    // Only the first elements fit in an integer.
    let finite = x_tensor.slice(0, 0, 6).unwrap();
    let result = eval_with_type::<i32>(device, |enc| enc.cast(&finite, DataType::Int32));
    assert_eq!(result.unwrap(), [1, -2, 3, 0, 0, 1_000_000]);
    let result = eval(device, |enc| enc.cast(x_int_tensor, DataType::Float32));
    assert_eq!(result.unwrap(), x_ints.map(|x| x as f32));

    // Copy a tensor which is not contiguous.
    let matrix = device.tensor(&[1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    let transposed = matrix.permute(&[1, 0]).unwrap();
    let result = eval_with_type::<i32>(device, |enc| enc.contiguous(&transposed));
    assert_eq!(result.unwrap(), [1, 4, 2, 5, 3, 6]);

    let result = eval_with_type::<i32>(device, |enc| {
        enc.compare(CompareOp::Equal, x_tensor, x_int_tensor)
    });
    assert!(result.is_err());
}

#[test]
fn test_triangle_and_eye() {
    let device = device();
    let shape = [2, 3, 4];
    let data = values(24, 1);
    let a = device.tensor(&data, &shape).unwrap();
    for k in [i32::MIN, -3, -2, -1, 0, 1, 3, 4, i32::MAX] {
        let distance = |i: usize| (i % 4) as i64 - (i / 4 % 3) as i64 - i64::from(k);
        for upper in [false, true] {
            let result = eval(device, |enc| enc.triangle(&a, k, upper, 0.5)).unwrap();
            let keep = |i| {
                if upper {
                    distance(i) >= 0
                } else {
                    distance(i) <= 0
                }
            };
            let expected: Vec<f32> = (0..data.len())
                .map(|i| if keep(i) { data[i] } else { 0.5 })
                .collect();
            assert_eq!(result, expected, "k {k} upper {upper}");

            let value = f32::NEG_INFINITY;
            let result = eval(device, |enc| enc.fill_triangle([3, 4], k, upper, value)).unwrap();
            let expected: Vec<f32> = (0..12).map(|i| if keep(i) { value } else { 0. }).collect();
            assert_eq!(result, expected, "k {k} upper {upper}");
        }
        let result = eval(device, |enc| enc.eye([3, 4], k)).unwrap();
        let expected: Vec<f32> = (0..12).map(|i| f32::from(distance(i) == 0)).collect();
        assert_eq!(result, expected, "k {k}");
    }
}

#[test]
fn test_range() {
    let result = eval(device(), |enc| enc.range(1.5, -0.25, 1000)).unwrap();
    let expected: Vec<f32> = (0..1000).map(|i| 1.5 - i as f32 * 0.25).collect();
    assert_eq!(result, expected);
}

#[test]
fn test_gather_elements() {
    let device = device();
    let shape = [4, 5, 6];
    let data = values(120, 1);
    let a = device.tensor(&data, &shape).unwrap();
    // The indices are smaller than the input in the other dimensions.
    let index_shape = [3, 4, 5];
    for dim in 0..3 {
        let size = shape[dim] as i32;
        let indices: Vec<i32> = (0..60).map(|i| i * 7 % (size * 2) - size).collect();
        let index_tensor = device.tensor(&indices, &index_shape).unwrap();
        let result = eval(device, |enc| enc.gather_elements(&a, &index_tensor, dim)).unwrap();
        let expected: Vec<f32> = (0..60)
            .map(|i| {
                let mut position = [i / 20, i / 5 % 4, i % 5];
                position[dim] = indices[i].rem_euclid(size) as usize;
                data[(position[0] * 5 + position[1]) * 6 + position[2]]
            })
            .collect();
        assert_eq!(result, expected, "dimension {dim}");
    }

    let indices = device.tensor(&[0], &[1, 1, 1]).unwrap();
    let empty = a.slice(1, 0, 0).unwrap();
    let result = eval(device, |enc| enc.gather_elements(&empty, &indices, 1));
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}

#[test]
fn test_scatter_nd() {
    let device = device();
    let shape = [3, 4, 5];
    let data = values(60, 1);
    let a = device.tensor(&data, &shape).unwrap();

    struct Case<'a> {
        /// Outer dimensions of the indices.
        outer_shape: &'a [usize],
        index_len: usize,
        indices: &'a [i32],
    }
    let cases = [
        Case {
            outer_shape: &[2],
            index_len: 1,
            indices: &[2, -3],
        },
        Case {
            outer_shape: &[2, 2],
            index_len: 2,
            indices: &[0, 1, 2, -1, -2, 0, 1, 3],
        },
        Case {
            outer_shape: &[3],
            index_len: 3,
            indices: &[0, 0, 0, 1, -1, 2, 2, 3, 4],
        },
        // Indices where one position is out of range.
        Case {
            outer_shape: &[5],
            index_len: 2,
            indices: &[3, 0, 0, 4, -4, 0, 0, -5, 1, 1],
        },
        Case {
            outer_shape: &[],
            index_len: 1,
            indices: &[1],
        },
        Case {
            outer_shape: &[0],
            index_len: 2,
            indices: &[],
        },
    ];
    for Case {
        outer_shape,
        index_len,
        indices,
    } in cases
    {
        let index_shape = [outer_shape, &[index_len]].concat();
        let index_tensor = device.tensor(indices, &index_shape).unwrap();
        let update_shape = [outer_shape, &shape[index_len..]].concat();
        let updates = values(update_shape.iter().product(), 2);
        let update_tensor = device.tensor(&updates, &update_shape).unwrap();
        let result = eval(device, |enc| {
            enc.scatter_nd(&a, &index_tensor, &update_tensor)
        })
        .unwrap();

        let mut expected = data.clone();
        let slice_len: usize = shape[index_len..].iter().product();
        for (i, index) in indices.chunks(index_len).enumerate() {
            let mut start = Some(0);
            for (index, size) in index.iter().zip(shape) {
                let size = size as i32;
                let position = if *index < 0 { index + size } else { *index };
                start = start
                    .filter(|_| (0..size).contains(&position))
                    .map(|start| start * size as usize + position as usize);
            }
            if let Some(start) = start {
                expected[start * slice_len..][..slice_len]
                    .copy_from_slice(&updates[i * slice_len..][..slice_len]);
            }
        }
        assert_eq!(result, expected, "indices {indices:?}");
    }

    // Inputs which are not contiguous.
    let a = device.tensor(&[1f32, 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
    let a = a.permute(&[1, 0]).unwrap();
    let indices = device.tensor(&[2, 0], &[2, 1]).unwrap();
    let updates = device.tensor(&[10f32, 20., 30., 40.], &[2, 2]).unwrap();
    let updates = updates.permute(&[1, 0]).unwrap();
    let result = eval(device, |enc| enc.scatter_nd(&a, &indices, &updates)).unwrap();
    assert_eq!(result, [20., 40., 2., 5., 10., 30.]);

    // Several threads store to the same elements.
    let n_updates = 10_000;
    let a = device.tensor(&[0f32; 4], &[4]).unwrap();
    let indices: Vec<i32> = (0..n_updates).map(|i| i % 2).collect();
    let indices = device.tensor(&indices, &[n_updates as usize, 1]).unwrap();
    let updates: Vec<f32> = (0..n_updates).map(|i| (i + 1) as f32).collect();
    let updates = device.tensor(&updates, &[n_updates as usize]).unwrap();
    let result = eval(device, |enc| enc.scatter_nd(&a, &indices, &updates)).unwrap();
    let is_update = |value: f32, remainder: f32| {
        (1.0..=n_updates as f32).contains(&value) && value % 2. == remainder
    };
    assert!(
        is_update(result[0], 1.) && is_update(result[1], 0.),
        "{result:?}"
    );
    assert_eq!(result[2..], [0.; 2]);

    // The shape of the updates doesn't match.
    let result = eval(device, |enc| enc.scatter_nd(&a, &indices, &a));
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}

#[test]
fn test_one_hot() {
    let device = device();
    let indices = device.tensor(&[0, 2, -1, 3, -4], &[5]).unwrap();
    let result = eval(device, |enc| enc.one_hot(&indices, 3, 5., -1.)).unwrap();
    let expected = [
        [5., -1., -1.],
        [-1., -1., 5.],
        [-1., -1., 5.],
        [-1., -1., -1.],
        [-1., -1., -1.],
    ];
    assert_eq!(result, expected.as_flattened());
}

#[test]
fn test_reverse_sequence() {
    let device = device();
    let (batch, seq_len, item_len) = (3, 4, 2);
    let data = values(batch * seq_len * item_len, 1);
    let lengths = [0, 3, 4];
    for transpose in [false, true] {
        let shape = if transpose {
            [seq_len, batch, item_len]
        } else {
            [batch, seq_len, item_len]
        };
        let mut a = device.tensor(&data, &shape).unwrap();
        if transpose {
            a = a.permute(&[1, 0, 2]).unwrap();
        }
        let result = eval(device, |enc| enc.reverse_sequence(&a, &lengths)).unwrap();
        let expected: Vec<f32> = (0..data.len())
            .map(|i| {
                let (item, time, element) = (i / 8, i / 2 % 4, i % 2);
                let len = lengths[item] as usize;
                let time = if time < len { len - 1 - time } else { time };
                let row = if transpose {
                    time * batch + item
                } else {
                    item * seq_len + time
                };
                data[row * item_len + element]
            })
            .collect();
        assert_eq!(result, expected, "transpose {transpose}");
    }
    let a = device.tensor(&data, &[batch, seq_len, item_len]).unwrap();
    let result = eval(device, |enc| enc.reverse_sequence(&a, &[1, 2, 5]));
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}

#[test]
fn test_cum_sum() {
    let device = device();
    // These need different numbers of steps.
    let lens = [1, 2, 16, 17, 256, 257];
    let cases = lens.into_iter().flat_map(|len| {
        [[2, 3, len], [2, len, 3], [len, 2, 3]]
            .into_iter()
            .enumerate()
            .map(move |(i, shape)| (shape, 2 - i))
    });
    for_each_parallel(cases, |(shape, dim)| {
        // Use integers so that the order of additions doesn't affect the result.
        let n_elements = shape.iter().product();
        let data: Vec<f32> = (0..n_elements).map(|i| (i * 7 % 11) as f32 - 4.).collect();
        let a = device.tensor(&data, &shape).unwrap();
        let (len, stride) = (shape[dim], shape[dim + 1..].iter().product::<usize>());

        for exclusive in [false, true] {
            for reverse in [false, true] {
                let result = eval(device, |enc| enc.cum_sum(&a, dim, exclusive, reverse)).unwrap();
                let expected: Vec<f32> = (0..n_elements)
                    .map(|i| {
                        let position = i / stride % len;
                        let start = i - position * stride;
                        (0..len)
                            .filter(|&other| {
                                let is_before = if reverse {
                                    other > position
                                } else {
                                    other < position
                                };
                                is_before || (other == position && !exclusive)
                            })
                            .map(|other| data[start + other * stride])
                            .sum()
                    })
                    .collect();
                assert_eq!(
                    result, expected,
                    "shape {shape:?} dim {dim} exclusive {exclusive} reverse {reverse}"
                );
            }
        }
    });

    // Input which is not contiguous.
    let a = device.tensor(&[1f32, 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
    let transposed = a.permute(&[1, 0]).unwrap();
    let result = eval(device, |enc| enc.cum_sum(&transposed, 0, false, false)).unwrap();
    assert_eq!(result, [1., 4., 3., 9., 6., 15.]);

    let empty = device.tensor::<f32>(&[], &[2, 0]).unwrap();
    let result = eval(device, |enc| enc.cum_sum(&empty, 1, false, false)).unwrap();
    assert_eq!(result, []);

    let result = eval(device, |enc| enc.cum_sum(&a, 2, false, false));
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}

#[test]
fn test_rotary_embedding() {
    let device = device();
    let (batch, seq_len, heads, size) = (2, 3, 4, 10);
    let data = values(batch * seq_len * heads * size, 1);
    // The heads are before the sequence in memory.
    let a = device
        .tensor(&data, &[batch, heads, seq_len, size])
        .unwrap()
        .permute(&[0, 2, 1, 3])
        .unwrap();
    // Some elements are not rotated, and the angles are the same for all batches.
    let pairs = 4;
    let angles = [2, 3].map(|seed| values(seq_len * pairs, seed));
    let [cos, sin] = [0, 1].map(|i| device.tensor(&angles[i], &[1, seq_len, pairs]).unwrap());

    for interleaved in [false, true] {
        let result = eval(device, |enc| {
            enc.rotary_embedding(&a, &cos, &sin, interleaved)
        });
        let mut expected = Vec::new();
        for i in 0..batch * seq_len * heads {
            let (item, step, head) = (i / (seq_len * heads), i / heads % seq_len, i % heads);
            let row = (item * heads + head) * seq_len + step;
            let mut row = data[row * size..][..size].to_vec();
            for pair in 0..pairs {
                let [first, second] = if interleaved {
                    [pair * 2, pair * 2 + 1]
                } else {
                    [pair, pair + pairs]
                };
                let [cos, sin] = [0, 1].map(|i| angles[i][step * pairs + pair]);
                let [x, y] = [row[first], row[second]];
                row[first] = x * cos - y * sin;
                row[second] = x * sin + y * cos;
            }
            expected.extend(row);
        }
        check_values("rotary_embedding", &result.unwrap(), &expected);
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

/// Test selecting elements using a condition that is broadcast.
#[test]
fn test_select() {
    let device = device();
    let (a_data, b_data) = (values(12, 1), values(3, 2));
    let a = device
        .tensor(&a_data, &[3, 4])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let b = device.tensor(&b_data, &[3]).unwrap();
    let cond_data = [0i32, 1, -1, 0];
    let cond = device.tensor(&cond_data, &[4, 1]).unwrap();

    let result = eval(device, |enc| enc.select(&cond, &a, &b)).unwrap();

    let mut expected = Vec::new();
    for i in 0..4 {
        for j in 0..3 {
            expected.push(if cond_data[i] != 0 {
                a_data[j * 4 + i]
            } else {
                b_data[j]
            });
        }
    }
    assert_eq!(result, expected);
}

/// Test operations which apply a sliding window to an image.
#[test]
fn test_windows() {
    let device = device();
    let (batch, channels, in_h, in_w) = (2, 3, 9, 11);
    let data = values(batch * channels * in_h * in_w, 1);
    let a = device
        .tensor(&data, &[batch, channels, in_h, in_w])
        .unwrap();
    let pixel = |image: usize, y: isize, x: isize| {
        let is_inside = (0..in_h as isize).contains(&y) && (0..in_w as isize).contains(&x);
        is_inside.then(|| data[(image * in_h + y as usize) * in_w + x as usize])
    };

    // Computes an output element, given its image's index and the indices and values
    // of the elements in the window.
    type ComputeOutput<'a> = dyn Fn(usize, &[(usize, f32)]) -> f32 + 'a;

    struct Case {
        kernel: [usize; 2],
        strides: [usize; 2],
        dilations: [usize; 2],
        pad: usize,
    }
    let cases = [
        Case {
            kernel: [1, 1],
            strides: [1, 1],
            dilations: [1, 1],
            pad: 0,
        },
        Case {
            kernel: [3, 2],
            strides: [2, 1],
            dilations: [1, 1],
            pad: 1,
        },
        Case {
            kernel: [2, 3],
            strides: [1, 2],
            dilations: [3, 2],
            pad: 2,
        },
    ];
    for case in cases {
        let Case {
            kernel,
            strides,
            dilations,
            pad,
        } = case;
        let out_size = |in_size: usize, dim: usize| {
            (in_size + 2 * pad - dilations[dim] * (kernel[dim] - 1) - 1) / strides[dim] + 1
        };
        let window = Window {
            strides,
            dilations,
            pad_start: [pad; 2],
            out_size: [out_size(in_h, 0), out_size(in_w, 1)],
        };

        // Call `compute` for each output, with the elements of the window that are
        // inside the input and their indices in the kernel.
        let expected = |images: Vec<usize>, compute: &ComputeOutput| {
            let mut result = Vec::new();
            for (out_index, image) in images.into_iter().enumerate() {
                for out_y in 0..window.out_size[0] {
                    for out_x in 0..window.out_size[1] {
                        let mut elements = Vec::new();
                        for k in 0..kernel[0] * kernel[1] {
                            let y = out_y * strides[0] + k / kernel[1] * dilations[0];
                            let x = out_x * strides[1] + k % kernel[1] * dilations[1];
                            let (y, x) = (y as isize - pad as isize, x as isize - pad as isize);
                            elements.extend(pixel(image, y, x).map(|value| (k, value)));
                        }
                        result.push(compute(out_index, &elements));
                    }
                }
            }
            result
        };

        if dilations == [1, 1] {
            let images: Vec<usize> = (0..batch * channels).collect();
            for op in PoolOp::ALL {
                let result = eval(device, |enc| enc.pool(op, &a, kernel, &window)).unwrap();
                let expected = expected(images.clone(), &|_, elements| {
                    let values = elements.iter().map(|(_, value)| *value);
                    match op {
                        PoolOp::Max => values.fold(f32::NEG_INFINITY, f32::max),
                        PoolOp::Average => values.sum::<f32>() / elements.len() as f32,
                        PoolOp::AverageWithPadding => {
                            values.sum::<f32>() / (kernel[0] * kernel[1]) as f32
                        }
                    }
                });
                check_values(&format!("{op:?} {kernel:?}"), &result, &expected);
            }
        }

        // Depthwise convolution with two outputs for each input channel.
        let out_channels = channels * 2;
        let kernel_len = kernel[0] * kernel[1];
        let weights_data = values(out_channels * kernel_len, 2);
        let weights = device
            .tensor(&weights_data, &[out_channels, 1, kernel[0], kernel[1]])
            .unwrap();
        let result = eval(device, |enc| {
            enc.conv(&a, &weights, None, channels, &window)
        })
        .unwrap();
        let images = (0..batch * out_channels).map(|i| i / 2).collect();
        let expected = expected(images, &|out_index, elements| {
            let weights = &weights_data[out_index % out_channels * kernel_len..];
            elements.iter().map(|(k, value)| weights[*k] * value).sum()
        });
        check_values(&format!("depthwise {kernel:?}"), &result, &expected);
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

/// Test attention where a mask is added to the scores by a separate operation.
#[test]
fn test_attention_mask() {
    let device = device();
    let (heads, rows, keys, depth) = (3, 40, 70, 64);
    let tensor = |shape: &[usize], seed| test_tensor(device, shape, seed);
    let q = tensor(&[heads, rows, depth], 1);
    let k = tensor(&[heads, depth, keys], 2);
    let v = tensor(&[heads, keys, depth], 3);

    // The mask has a batch dimension that the scores don't.
    for mask_shape in [
        [1, 1, rows, keys],
        [1, 1, 1, keys],
        [1, heads, 1, keys],
        [1, heads, rows, keys],
    ] {
        let mut mask_data = values(mask_shape.iter().product(), 4);
        for x in mask_data.iter_mut().step_by(7) {
            *x = f32::NEG_INFINITY;
        }
        let mask = device.tensor(&mask_data, &mask_shape).unwrap();

        // Compute the output, or the masked scores after an activation.
        let run = |combine: bool, with_softmax: bool| {
            let result = eval(device, |enc| {
                let scores = enc.matmul(&q, &k, 0.5)?;
                let batch_scores = scores.unsqueeze(0)?;
                if !combine {
                    let scores = enc.binary(BinaryOp::Add, &batch_scores, &mask)?;
                    if !with_softmax {
                        return enc.unary(UnaryOp::Sigmoid, &scores);
                    }
                    let weights = enc.softmax(&scores.squeeze(0)?, None, false)?;
                    return enc.matmul(&weights, &v, 1.);
                }

                let masked =
                    enc.binary_overwrite(BinaryOp::Add, &batch_scores, &mask, [true, false])?;
                assert!(masked.has_same_data(&scores));
                if !with_softmax {
                    return enc.unary_overwrite(UnaryOp::Sigmoid, &masked);
                }
                let weights = enc.softmax_overwrite(&masked.squeeze(0)?, None, false)?;
                assert!(weights.has_same_data(&scores));
                enc.matmul_overwrite(&weights, &v, 1.)
            });
            result.unwrap()
        };
        for with_softmax in [false, true] {
            let diff = max_diff(&run(true, with_softmax), &run(false, with_softmax));
            assert!(diff < 1e-4, "{mask_shape:?} softmax {with_softmax}: {diff}");
        }
    }
}

/// Test combining sequences of elementwise operations.
#[test]
fn test_combine_elementwise() {
    struct Case<'a> {
        name: &'a str,

        /// Function which records operations. It must use the provided functions for operations
        /// that can overwrite their inputs.
        compute: &'a dyn Fn(&mut Ops) -> Result<Tensor, GpuError>,

        /// Number of kernels that should be used.
        n_kernels: usize,
    }

    /// Records operations which can be combined if `combine` is true.
    struct Ops<'a, 'b> {
        enc: &'a mut OpEncoder<'b>,
        combine: bool,

        /// Number of operations. This is used as a label for each one, to count the kernels.
        n_ops: u32,
    }

    impl Ops<'_, '_> {
        fn next_label(&mut self) {
            self.enc.set_label(Some(self.n_ops));
            self.n_ops += 1;
        }

        fn unary(&mut self, op: UnaryOp, x: &Tensor) -> Result<Tensor, GpuError> {
            self.next_label();
            if self.combine {
                self.enc.unary_overwrite(op, x)
            } else {
                self.enc.unary(op, x)
            }
        }

        fn binary(
            &mut self,
            op: BinaryOp,
            x: &Tensor,
            y: &Tensor,
            can_overwrite: [bool; 2],
        ) -> Result<Tensor, GpuError> {
            self.next_label();
            let can_overwrite = can_overwrite.map(|overwrite| overwrite && self.combine);
            self.enc.binary_overwrite(op, x, y, can_overwrite)
        }
    }

    use BinaryOp::{Add, Div, Mul, Sub};

    let device = device();
    let x = test_tensor(device, &[2, 3, 20], 1);
    let y = test_tensor(device, &[2, 3, 20], 2);
    let transposed = test_tensor(device, &[20, 3, 2], 3)
        .permute(&[2, 1, 0])
        .unwrap();
    let channels = device.tensor(&[0.5f32, 1.5, 2.], &[1, 3, 1]).unwrap();
    let row = test_tensor(device, &[1, 1, 20], 4);
    let scalar = device.tensor(&[2f32], &[]).unwrap();
    let clip = UnaryOp::Clip {
        min: -0.5,
        max: 0.4,
    };

    let cases = [
        Case {
            name: "snake activation",
            compute: &|ops| {
                let z = ops.binary(Mul, &channels, &x, [false, false])?;
                let z = ops.unary(UnaryOp::Sin, &z)?;
                let z = ops.binary(BinaryOp::Pow, &z, &scalar, [true, false])?;
                let z = ops.binary(Div, &z, &channels, [true, false])?;
                ops.binary(Add, &x, &z, [false, true])
            },
            n_kernels: 1,
        },
        Case {
            name: "both inputs, with arguments",
            compute: &|ops| {
                let a = ops.unary(clip, &x)?;
                let b = ops.binary(Mul, &y, &transposed, [false, false])?;
                let b = ops.unary(UnaryOp::LeakyRelu { alpha: 0.1 }, &b)?;
                let c = ops.binary(Sub, &a, &b, [true, true])?;
                ops.unary(UnaryOp::Elu { alpha: 0.7 }, &c)
            },
            n_kernels: 1,
        },
        Case {
            name: "result is used twice",
            compute: &|ops| {
                let a = ops.unary(UnaryOp::Exp, &x)?;
                let b = ops.binary(Mul, &a, &y, [false, false])?;
                ops.binary(Sub, &b, &a, [true, true])
            },
            n_kernels: 2,
        },
        Case {
            name: "result is combined with itself",
            compute: &|ops| {
                let a = ops.unary(UnaryOp::Exp, &x)?;
                ops.binary(Mul, &a, &a, [true, true])
            },
            n_kernels: 2,
        },
        Case {
            name: "result is broadcast",
            compute: &|ops| {
                let a = ops.unary(UnaryOp::Exp, &row)?;
                ops.binary(Mul, &a, &x, [true, false])
            },
            n_kernels: 2,
        },
        Case {
            name: "result has fewer dimensions",
            compute: &|ops| {
                let a = ops.unary(UnaryOp::Exp, &row.squeeze(0)?)?;
                ops.binary(Mul, &a, &row, [true, false])
            },
            n_kernels: 2,
        },
        Case {
            name: "too many inputs",
            compute: &|ops| {
                let mut sum = ops.unary(UnaryOp::Exp, &x)?;
                for i in 0..7 {
                    let input = test_tensor(device, &[20], 10 + i);
                    sum = ops.binary(Add, &sum, &input, [true, false])?;
                }
                Ok(sum)
            },
            n_kernels: 2,
        },
        Case {
            name: "too many arguments",
            compute: &|ops| {
                let mut result = ops.unary(clip, &x)?;
                for _ in 0..8 {
                    result = ops.unary(clip, &result)?;
                }
                Ok(result)
            },
            n_kernels: 2,
        },
    ];

    for Case {
        name,
        compute,
        n_kernels,
    } in cases
    {
        let run = |combine| {
            let mut enc = OpEncoder::new(device, BufferPool::new()).unwrap();
            let result = compute(&mut Ops {
                enc: &mut enc,
                combine,
                n_ops: 0,
            })
            .unwrap();
            enc.finish().unwrap();
            let n_kernels = enc.take_timings().len();
            let mut data = Vec::new();
            enc.read(&result, &mut data).unwrap();
            (data, n_kernels)
        };
        let (actual, actual_kernels) = run(true);
        let (expected, _) = run(false);
        check_values(name, &actual, &expected);
        assert_eq!(actual_kernels, n_kernels, "{name}");
    }
}

/// Test adding a tensor to the output of an operation, which can be combined with it.
#[test]
fn test_addend() {
    let device = device();
    const RELU: UnaryOp = UnaryOp::LeakyRelu { alpha: 0.1 };
    let tensor = |shape: &[usize], seed| test_tensor(device, shape, seed);

    // Compare the result with separate operations. `compute` returns the inputs of the
    // addition.
    let check =
        |name: &str,
         can_overwrite: [bool; 2],
         is_combined: bool,
         compute: &dyn Fn(&mut OpEncoder) -> Result<[Tensor; 2], GpuError>| {
            let result = eval(device, |enc| {
                let [x, y] = compute(enc)?;
                let sum = enc.binary_overwrite(BinaryOp::Add, &x, &y, can_overwrite)?;
                assert_eq!(
                    sum.has_same_data(&x) || sum.has_same_data(&y),
                    is_combined,
                    "{name}"
                );
                enc.unary_overwrite(RELU, &sum)
            });
            let expected = eval(device, |enc| {
                let [x, y] = compute(enc)?;
                let sum = enc.binary(BinaryOp::Add, &x, &y)?;
                enc.unary(RELU, &sum)
            });
            let diff = max_diff(&result.unwrap(), &expected.unwrap());
            assert!(diff < 1e-4, "{name} {can_overwrite:?}: {diff}");
        };

    // Matrix multiplications. These include outputs that are not a multiple of the size of
    // tiles, that have few rows, and that are smaller than a tile.
    let sizes = [
        [40, 70, 33],
        [64, 64, 300],
        [3, 90, 40],
        [20, 5, 9],
        [3, 10, 200],
        [2, 3, 70],
    ];
    // Whether to add a bias, and whether the second input is transposed.
    let options = [(false, false), (true, false), (true, true)];
    for_each_parallel(
        pairs(&sizes, &options),
        |([rows, cols, depth], (use_bias, transpose_b))| {
            let (a, b) = (tensor(&[2, rows, depth], 1), tensor(&[depth, cols], 2));
            let b_transposed = tensor(&[cols, depth], 2).permute(&[1, 0]).unwrap();
            let (bias, other) = (tensor(&[cols], 3), tensor(&[2, rows, cols], 4));
            let bias = use_bias.then_some(&bias);
            let b = if transpose_b { &b_transposed } else { &b };
            check("matmul", [true, false], true, &|enc| {
                Ok([enc.matmul_add(&a, b, 0.5, bias)?, other.clone()])
            });
            check("matmul", [false, true], true, &|enc| {
                Ok([other.clone(), enc.matmul_add(&a, b, 0.5, bias)?])
            });
            // Both inputs of the addition are deferred.
            check("two matmuls", [true, true], true, &|enc| {
                let x = enc.matmul_add(&a, b, 0.5, bias)?;
                Ok([x, enc.matmul(&a, b, 0.1)?])
            });
            check("two matmuls", [true, false], true, &|enc| {
                let x = enc.matmul_add(&a, b, 0.5, bias)?;
                Ok([x, enc.matmul(&a, b, 0.1)?])
            });

            // Tensors with a different shape or layout can't be combined.
            let row = tensor(&[1, cols], 4);
            let transposed = tensor(&[2, cols, rows], 4).permute(&[0, 2, 1]).unwrap();
            for other in [row, transposed] {
                check("matmul with other layout", [true, false], false, &|enc| {
                    Ok([enc.matmul(&a, b, 0.5)?, other.clone()])
                });
            }
        },
    );

    // Convolutions, including one that is large enough to use Winograd's algorithm.
    let convs = [
        (3, 40, 34, 1),
        (3, 6, 9, 1),
        (5, 24, 13, 1),
        (1, 20, 9, 1),
        (3, 8, 9, 2),
    ];
    for_each_parallel(
        pairs(&convs, &[false, true]),
        |((kernel, channels, size, groups), use_bias)| {
            let x = tensor(&[2, channels, size, size + 1], 1);
            let weights = tensor(&[channels, channels / groups, kernel, kernel], 2);
            let bias = tensor(&[channels], 3);
            let window = Window {
                strides: [1, 1],
                dilations: [1, 1],
                pad_start: [kernel / 2; 2],
                out_size: [size, size + 1],
            };
            let bias = use_bias.then_some(&bias);
            check("conv", [true, false], true, &|enc| {
                Ok([enc.conv(&x, &weights, bias, groups, &window)?, x.clone()])
            });
            check("two convs", [true, true], true, &|enc| {
                let y = enc.conv(&x, &weights, bias, groups, &window)?;
                Ok([y.clone(), enc.conv(&y, &weights, bias, groups, &window)?])
            });
        },
    );
}

/// Test a matmul, softmax and matmul which can be combined.
#[test]
fn test_attention() {
    let device = device();
    #[derive(Clone, Debug)]
    struct Case {
        rows: usize,
        keys: usize,
        depth: usize,
        /// Multiplier for the scores.
        scale: f32,
        /// Shape of a bias to add to the scores.
        bias_shape: Option<[usize; 4]>,
        /// Mask all scores for one of the rows.
        mask_row: bool,
        flush_nans: bool,
        /// Use inputs with the heads dimension after the sequence.
        transposed: bool,
    }

    let default = Case {
        rows: 40,
        keys: 70,
        depth: 64,
        scale: 0.125,
        bias_shape: None,
        mask_row: false,
        flush_nans: false,
        transposed: false,
    };
    let cases = [
        default.clone(),
        Case {
            depth: 32,
            transposed: true,
            ..default
        },
        Case {
            depth: 16,
            ..default
        },
        Case {
            rows: 16,
            keys: 32,
            ..default
        },
        // Columns which don't fill a shared tile.
        Case {
            depth: 48,
            ..default
        },
        // Sizes which are too small, or not supported by all methods.
        Case { rows: 7, ..default },
        Case { keys: 9, ..default },
        Case {
            depth: 40,
            ..default
        },
        // The largest score in each row differs a lot between blocks.
        Case {
            keys: 300,
            scale: 30.,
            ..default
        },
        Case {
            bias_shape: Some([2, 3, 40, 70]),
            ..default
        },
        Case {
            bias_shape: Some([2, 1, 1, 70]),
            transposed: true,
            ..default
        },
        Case {
            bias_shape: Some([2, 1, 40, 70]),
            mask_row: true,
            flush_nans: true,
            ..default
        },
        Case {
            bias_shape: Some([1, 1, 40, 70]),
            mask_row: true,
            ..default
        },
    ];

    let (batch, heads) = (2, 3);
    for_each_parallel(cases, |case| {
        let Case {
            rows,
            keys,
            depth,
            scale,
            bias_shape,
            mask_row,
            flush_nans,
            transposed,
        } = case;
        let make_input = |len, seed| {
            let data = values(batch * heads * len * depth, seed);
            if transposed {
                let x = device.tensor(&data, &[batch, len, heads, depth]).unwrap();
                x.permute(&[0, 2, 1, 3]).unwrap()
            } else {
                device.tensor(&data, &[batch, heads, len, depth]).unwrap()
            }
        };
        let q = make_input(rows, 1);
        let k = make_input(keys, 2).permute(&[0, 1, 3, 2]).unwrap();
        let v = make_input(keys, 3);
        let bias = bias_shape.map(|shape| {
            let mut data = values(shape.iter().product(), 4);
            for (i, x) in data.iter_mut().enumerate() {
                if i % 7 == 0 || (mask_row && i / keys == 5) {
                    *x = f32::NEG_INFINITY;
                }
            }
            device.tensor(&data, &shape).unwrap()
        });

        let expected = eval(device, |enc| {
            let scores = enc.matmul(&q, &k, scale)?;
            let weights = enc.softmax(&scores, bias.as_ref(), flush_nans)?;
            enc.matmul(&weights, &v, 0.5)
        });
        let expected = expected.unwrap();
        assert_eq!(expected.iter().any(|x| x.is_nan()), mask_row && !flush_nans);
        let shared = MatMulMethod::Tiles(TileMatMul::Shared);
        for method in matmul_methods() {
            // Metal doesn't have enough shared memory for this.
            if device.kernel_format() == KernelFormat::Source(Language::Metal)
                && method == Some(shared)
            {
                continue;
            }
            let result = eval(device, |enc| {
                set_matmul_method(enc, method);
                let scores = enc.matmul(&q, &k, scale)?;
                let weights = enc.softmax_overwrite(&scores, bias.as_ref(), flush_nans)?;
                enc.matmul_overwrite(&weights, &v, 0.5)
            });
            let result = result.unwrap();
            assert_eq!(result.len(), expected.len());
            for (i, (x, y)) in result.iter().zip(&expected).enumerate() {
                assert!(
                    (x - y).abs() < 1e-4 || (x.is_nan() && y.is_nan()),
                    "{case:?} {method:?} index {i}: {x} vs {y}"
                );
            }
        }

        // Use the weights for something else after combining the first two operations.
        let weights = eval(device, |enc| {
            let scores = enc.matmul(&q, &k, scale)?;
            let weights = enc.softmax_overwrite(&scores, bias.as_ref(), true)?;
            enc.unary(UnaryOp::Neg, &weights)
        });
        let expected = eval(device, |enc| {
            let scores = enc.matmul(&q, &k, scale)?;
            let weights = enc.softmax(&scores, bias.as_ref(), true)?;
            enc.unary(UnaryOp::Neg, &weights)
        });
        assert!(max_diff(&weights.unwrap(), &expected.unwrap()) < 1e-5);
    });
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

/// Test recurrent operations.
#[test]
fn test_recurrent() {
    let device = device();
    let (seq_len, batch, input_size, hidden_size) = (6, 3, 5, 70);
    let input = values(seq_len * batch * input_size, 1);
    let x = device
        .tensor(&input, &[seq_len, batch, input_size])
        .unwrap();

    let cases = [false, true].into_iter().flat_map(|lstm| {
        [
            (Direction::Forward, &[false][..], false, false),
            (Direction::Forward, &[false], true, true),
            (Direction::Reverse, &[true], true, false),
            (Direction::Bidirectional, &[false, true], true, true),
        ]
        .map(|case| (lstm, case))
    });
    for_each_parallel(
        cases,
        |(lstm, (direction, reverse, use_bias, use_initial))| {
            let n_gates = if lstm { 4 } else { 3 };
            let n_dirs = reverse.len();
            // Weights are scaled so that gates aren't saturated.
            let param = |shape: &[usize], seed| {
                let mut data = values(shape.iter().product(), seed);
                data.iter_mut().for_each(|x| *x *= 0.1);
                let tensor = device.tensor(&data, shape).unwrap();
                (data, tensor)
            };
            let (w_data, w) = param(&[n_dirs, n_gates * hidden_size, input_size], 2);
            let (r_data, r) = param(&[n_dirs, n_gates * hidden_size, hidden_size], 3);
            let (b_data, b) = param(&[n_dirs, 2 * n_gates * hidden_size], 4);
            let (h_data, h) = param(&[n_dirs, batch, hidden_size], 5);
            let (c_data, c) = param(&[n_dirs, batch, hidden_size], 6);
            let last_cell = Mutex::new(Vec::new());
            let result = eval(device, |enc| {
                let inputs = RecurrentInputs {
                    direction,
                    input: &x,
                    weights: &w,
                    recurrent_weights: &r,
                    bias: use_bias.then_some(&b),
                    initial_hidden: use_initial.then_some(&h),
                };
                let [hidden_seq, last_hidden] = if lstm {
                    let [hidden_seq, last_hidden, cell] =
                        enc.lstm(inputs, use_initial.then_some(&c))?;
                    enc.read(&cell, &mut last_cell.lock().unwrap())?;
                    [hidden_seq, last_hidden]
                } else {
                    enc.gru(inputs)?
                };
                // Check that the last state matches the sequence.
                let last: Vec<Tensor> = reverse
                    .iter()
                    .enumerate()
                    .map(|(dir, reverse)| {
                        let step = if *reverse { 0 } else { seq_len - 1 };
                        let state = hidden_seq.slice(0, step, step + 1)?.squeeze(0)?;
                        state.slice(0, dir, dir + 1)
                    })
                    .collect::<Result<_, _>>()?;
                let last = enc.concat(&last, 0)?;
                let diff = enc.binary(BinaryOp::Sub, &last, &last_hidden)?;
                let mut diffs: Vec<f32> = Vec::new();
                enc.read(&diff, &mut diffs)?;
                assert_eq!(diffs, vec![0.; last_hidden.len()]);
                Ok(hidden_seq)
            })
            .unwrap();

            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            let sigmoid = |x: f32| 1. / (1. + (-x).exp());
            let mut expected_cell = Vec::new();
            let mut expected = vec![0.; seq_len * n_dirs * batch * hidden_size];
            for (dir, reverse) in reverse.iter().enumerate() {
                for item in 0..batch {
                    let mut state = vec![0.; hidden_size];
                    let mut cell = vec![0.; hidden_size];
                    if use_initial {
                        let start = (dir * batch + item) * hidden_size;
                        state.copy_from_slice(&h_data[start..][..hidden_size]);
                        cell.copy_from_slice(&c_data[start..][..hidden_size]);
                    }
                    for step in 0..seq_len {
                        let time = if *reverse { seq_len - 1 - step } else { step };
                        let x = &input[(time * batch + item) * input_size..][..input_size];
                        let next = (0..hidden_size).map(|i| {
                            // Compute the terms from the input and previous state.
                            let gate = |gate: usize| {
                                let row = (dir * n_gates + gate) * hidden_size + i;
                                let mut from_x = dot(x, &w_data[row * input_size..]);
                                let mut from_state = dot(&state, &r_data[row * hidden_size..]);
                                if use_bias {
                                    let row = (dir * 2 * n_gates + gate) * hidden_size + i;
                                    from_x += b_data[row];
                                    from_state += b_data[row + n_gates * hidden_size];
                                }
                                (from_x, from_state)
                            };
                            if lstm {
                                let [input, output, forget, candidate] =
                                    [0, 1, 2, 3].map(|index| {
                                        let (from_x, from_state) = gate(index);
                                        from_x + from_state
                                    });
                                let next_cell =
                                    sigmoid(forget) * cell[i] + sigmoid(input) * candidate.tanh();
                                return (sigmoid(output) * next_cell.tanh(), next_cell);
                            }
                            let update = gate(0);
                            let update = sigmoid(update.0 + update.1);
                            let reset = gate(1);
                            let reset = sigmoid(reset.0 + reset.1);
                            let candidate = gate(2);
                            let candidate = (candidate.0 + reset * candidate.1).tanh();
                            ((1. - update) * candidate + update * state[i], 0.)
                        });
                        (state, cell) = next.collect();
                        let start = ((time * n_dirs + dir) * batch + item) * hidden_size;
                        expected[start..][..hidden_size].copy_from_slice(&state);
                    }
                    expected_cell.extend(cell);
                }
            }
            assert!(max_diff(&result, &expected) < 1e-5);
            if lstm {
                assert!(max_diff(&last_cell.into_inner().unwrap(), &expected_cell) < 1e-5);
            }
        },
    );
}

/// Test finding the largest or smallest elements.
#[test]
fn test_top_k() {
    let device = device();
    let sizes = [(1, 1), (2, 1), (3, 3), (8, 5), (13, 13), (100, 7)];
    let cases = sizes
        .into_iter()
        .flat_map(|(size, k)| [false, true].map(|largest| (size, k, largest)));
    for_each_parallel(cases, |(size, k, largest)| {
        let rows = 3;
        // Round values so that some are equal. Adding zero removes negative zeros.
        let mut data = values(rows * size, 1);
        data.iter_mut().for_each(|x| *x = (*x * 4.).round() + 0.);
        // Use an input which is not contiguous.
        let transposed: Vec<f32> = (0..rows * size)
            .map(|i| data[(i % rows) * size + i / rows])
            .collect();
        let a = device.tensor(&transposed, &[size, rows]).unwrap();
        let a = a.permute(&[1, 0]).unwrap();

        let values = eval(device, |enc| Ok(enc.top_k(&a, k, largest)?[0].clone())).unwrap();
        let indices =
            eval_with_type::<i32>(device, |enc| Ok(enc.top_k(&a, k, largest)?[1].clone())).unwrap();

        let mut expected_indices = Vec::new();
        for row in data.chunks(size) {
            let mut order: Vec<usize> = (0..size).collect();
            // This is a stable sort, so equal elements are sorted by their index.
            order.sort_by(|&i, &j| {
                let order = row[i].total_cmp(&row[j]);
                if largest { order.reverse() } else { order }
            });
            expected_indices.extend(order[..k].iter().map(|i| *i as i32));
        }
        let expected: Vec<f32> = expected_indices
            .iter()
            .enumerate()
            .map(|(i, index)| data[i / k * size + *index as usize])
            .collect();
        assert_eq!(
            indices, expected_indices,
            "size {size} k {k} largest {largest}"
        );
        assert_eq!(values, expected, "size {size} k {k} largest {largest}");
    });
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

/// Test measuring the time spent on labeled operations.
#[test]
fn test_timings() {
    let device = device();
    let x = device
        .tensor(&vec![1.; 1 << 14], &[1 << 7, 1 << 7])
        .unwrap();
    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();

    // Record more operations than fit in one command buffer.
    for _ in 0..100 {
        encoder.unary(UnaryOp::Exp, &x).unwrap();
    }
    // Use the result of each operation in the next one, so that they don't run at the same
    // time as a labeled one.
    encoder.set_label(Some(5));
    let y = encoder.matmul(&x, &x, 1.).unwrap();
    encoder.set_label(Some(3));
    let y = encoder.unary(UnaryOp::Exp, &y).unwrap();
    // A combined operation has the label of the first part.
    encoder.set_label(Some(4));
    let sum = encoder.binary(BinaryOp::Add, &y, &y).unwrap();
    encoder.set_label(Some(6));
    let y = encoder.unary_overwrite(UnaryOp::Exp, &sum).unwrap();
    encoder.set_label(None);
    encoder.unary(UnaryOp::Exp, &y).unwrap();

    let total = encoder.finish().unwrap();
    let timings = encoder.take_timings();
    let labels: Vec<u32> = timings.iter().map(|(label, _)| *label).collect();
    assert_eq!(labels, [5, 3, 4]);
    assert!(timings.iter().all(|(_, time)| *time > 0.));
    assert!(timings.iter().map(|(_, time)| time).sum::<f64>() < total);
    assert!(encoder.take_timings().is_empty());
}

/// Test operations on rows and columns.
#[test]
fn test_gather_and_concat() {
    let device = device();
    let a = device.tensor(&[0f32, 1., 2., 3., 4., 5.], &[3, 2]).unwrap();
    let result = eval(device, |enc| {
        let rows = enc.gather(&a, 0, &[2, 0], &[2])?;
        let negated = enc.unary(UnaryOp::Neg, &rows)?;
        enc.concat(&[rows, negated], 1)
    });
    assert_eq!(result.unwrap(), [4., 5., -4., -5., 0., 1., 0., -1.]);

    // Joining one tensor with empty ones returns its elements.
    let empty = a.slice(0, 0, 0).unwrap();
    let result = eval(device, |enc| enc.concat(&[empty, a.clone()], 0));
    assert_eq!(result.unwrap(), [0., 1., 2., 3., 4., 5.]);

    let shape = [2, 3, 4];
    let data = values(24, 1);
    let a = device.tensor(&data, &shape).unwrap();
    for dim in 0..3 {
        let last = shape[dim] as i32 - 1;
        let indices = [last, 0, 1, last];
        let result = eval(device, |enc| {
            let result = enc.gather(&a, dim, &indices, &[2, 2])?;
            assert_eq!(result.ndim(), 4);
            Ok(result)
        });
        let outer: usize = shape[..dim].iter().product();
        let inner: usize = shape[dim + 1..].iter().product();
        let mut expected = Vec::new();
        for i in 0..outer {
            for index in indices {
                let start = (i * shape[dim] + index as usize) * inner;
                expected.extend(&data[start..start + inner]);
            }
        }
        assert_eq!(result.unwrap(), expected, "dim {dim}");
    }

    for index in [2, -1] {
        let result = eval(device, |enc| enc.gather(&a, 0, &[0, index], &[2]));
        assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
    }
}

/// Test that operations with several implementations do nothing if the output is empty.
#[test]
fn test_empty_outputs() {
    let device = device();
    let mut encoder = Encoder::new(device, BufferPool::new()).unwrap();
    let options = MatMulOptions::for_format(device.kernel_format());
    let input = encoder.tensor(&[1f32; 4], &[4]).unwrap();
    let out = encoder.alloc(&[4]).unwrap();
    let grid = Grid::Elements([4, 1, 1]);
    encoder
        .dispatch(
            &KernelCall::new(&Fill, NoInputs, &FillParams { value: 5. }),
            &out,
            grid,
        )
        .unwrap();

    for [rows, cols, batch] in [[0, 1, 1], [1, 0, 1], [1, 1, 0], [0, 0, 0]] {
        let op = MatMul {
            a: &input,
            b: &input,
            out: &out,
            bias: None,
            addend: None,
            activation: UnaryOp::Identity,
            params: MatMulParams {
                alpha: 1.,
                rows,
                cols,
                depth: 1,
                a_strides: [1, 1],
                b_strides: [cols, 1],
                batch_shape: [batch, 1, 1],
                ..Default::default()
            },
        };
        // Safety: The output is empty.
        matmul(&mut encoder, options, &op).unwrap();
    }

    for [batch, out_channels, out_h] in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
        let op = Conv {
            input: &input,
            weights: &input,
            out: &out,
            bias: None,
            addend: None,
            activation: UnaryOp::Identity,
            batch,
            groups: 1,
            params: WindowParams {
                in_channels: 1,
                out_channels,
                in_h: 2,
                in_w: 2,
                out_h,
                out_w: 1,
                kernel_h: 2,
                kernel_w: 2,
                stride_y: 1,
                stride_x: 1,
                dilation_y: 1,
                dilation_x: 1,
                pad_top: 0,
                pad_left: 0,
            },
        };
        // Safety: The output is empty.
        conv(&mut encoder, options, &op).unwrap();
    }

    let mut data: Vec<f32> = Vec::new();
    encoder.read(&out, &mut data).unwrap();
    assert_eq!(data, [5.; 4]);
}

/// Test convolutions which are not depthwise.
#[test]
fn test_conv() {
    let device = device();
    #[derive(Copy, Clone, Debug)]
    struct Case {
        in_shape: [usize; 4],
        out_channels: usize,
        kernel: [usize; 2],
        strides: [usize; 2],
        dilations: [usize; 2],
        pad: [usize; 2],
        groups: usize,
    }

    let default = Case {
        in_shape: [1, 16, 9, 9],
        out_channels: 24,
        kernel: [3, 3],
        strides: [1, 1],
        dilations: [1, 1],
        pad: [1, 1],
        groups: 1,
    };
    let cases = [
        // More than one tile of the output.
        Case {
            in_shape: [2, 16, 12, 11],
            out_channels: 40,
            ..default
        },
        // Fewer than 8 channels or positions.
        Case {
            in_shape: [2, 3, 20, 20],
            out_channels: 5,
            ..default
        },
        Case {
            in_shape: [1, 40, 2, 3],
            ..default
        },
        Case {
            in_shape: [2, 3, 15, 14],
            kernel: [7, 7],
            strides: [2, 2],
            pad: [3, 3],
            ..default
        },
        Case {
            strides: [2, 1],
            dilations: [1, 2],
            pad: [0, 2],
            ..default
        },
        // 1D convolution.
        Case {
            in_shape: [1, 16, 1, 50],
            kernel: [1, 11],
            pad: [0, 5],
            ..default
        },
        // Large output with many channels. This uses `im2col`, even if the method can compute convolutions directly.
        Case {
            in_shape: [1, 4, 1, 1200],
            out_channels: 512,
            kernel: [1, 3],
            strides: [1, 2],
            pad: [0, 1],
            ..default
        },
        // Pointwise convolutions, with and without strides.
        Case {
            in_shape: [2, 16, 7, 7],
            kernel: [1, 1],
            pad: [0, 0],
            ..default
        },
        Case {
            out_channels: 3,
            kernel: [1, 1],
            pad: [0, 0],
            ..default
        },
        Case {
            kernel: [1, 1],
            strides: [2, 2],
            pad: [0, 0],
            ..default
        },
        Case {
            in_shape: [2, 16, 9, 9],
            groups: 2,
            ..default
        },
        Case {
            in_shape: [2, 16, 9, 9],
            kernel: [1, 1],
            pad: [0, 0],
            groups: 4,
            ..default
        },
    ];

    for_each_parallel(pairs(&cases, &[false, true]), |(case, use_bias)| {
        let [batch, channels, in_h, in_w] = case.in_shape;
        let [kernel_h, kernel_w] = case.kernel;
        let out_channels = case.out_channels;
        let group_in = channels / case.groups;
        let out_size = |in_size: usize, dim: usize| {
            let extent = case.dilations[dim] * (case.kernel[dim] - 1) + 1;
            (in_size + 2 * case.pad[dim] - extent) / case.strides[dim] + 1
        };
        let window = Window {
            strides: case.strides,
            dilations: case.dilations,
            pad_start: case.pad,
            out_size: [out_size(in_h, 0), out_size(in_w, 1)],
        };

        let x_data = values(batch * channels * in_h * in_w, 1);
        let weights_shape = [out_channels, group_in, kernel_h, kernel_w];
        let weights_data = values(weights_shape.iter().product(), 2);
        let bias_data = values(out_channels, 3);
        let x = device.tensor(&x_data, &case.in_shape).unwrap();
        let weights = device.tensor(&weights_data, &weights_shape).unwrap();
        let bias = device.tensor(&bias_data, &[out_channels]).unwrap();

        let bias_data = use_bias.then_some(bias_data.as_slice());
        let expected = conv_reference(
            &x_data,
            case.in_shape,
            &weights_data,
            weights_shape,
            bias_data,
            &window,
        );
        for method in matmul_methods() {
            let result = eval(device, |enc| {
                set_matmul_method(enc, method);
                let bias = use_bias.then_some(&bias);
                enc.conv(&x, &weights, bias, case.groups, &window)
            });
            let diff = max_diff(&result.unwrap(), &expected);
            assert!(diff < 1e-4, "{case:?} {method:?} bias {use_bias}: {diff}");
        }
    });

    // The bias must have an element for each output channel.
    let x = device.tensor(&[1f32; 4], &[1, 1, 2, 2]).unwrap();
    let weights = device.tensor(&[1f32; 2], &[2, 1, 1, 1]).unwrap();
    let bias = device.tensor(&[1f32; 3], &[3]).unwrap();
    let window = Window {
        strides: [1, 1],
        dilations: [1, 1],
        pad_start: [0, 0],
        out_size: [2, 2],
    };
    let result = eval(device, |enc| {
        enc.conv(&x, &weights, Some(&bias), 1, &window)
    });
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}

/// Test depthwise convolutions with a bias and activation.
#[test]
fn test_conv_depthwise() {
    let device = device();
    let (batch, channels) = (2, 5);
    // Kernel size, stride, padding and input size.
    for [kernel, stride, pad, in_h, in_w] in [
        [1, 1, 0, 4, 8],
        [3, 1, 1, 9, 14],
        [3, 1, 0, 3, 3],
        [3, 1, 4, 2, 5],
        [5, 1, 2, 11, 10],
        [7, 1, 3, 8, 9],
        [9, 1, 4, 10, 10],
        [3, 2, 1, 9, 10],
    ] {
        let x_data = values(batch * channels * in_h * in_w, 1);
        let weights_data = values(channels * kernel * kernel, 2);
        let bias_data = values(channels, 3);
        let x = device
            .tensor(&x_data, &[batch, channels, in_h, in_w])
            .unwrap();
        let weights = device
            .tensor(&weights_data, &[channels, 1, kernel, kernel])
            .unwrap();
        let bias = device.tensor(&bias_data, &[channels]).unwrap();
        let out_size = [in_h, in_w].map(|size| (size + 2 * pad - kernel) / stride + 1);
        let window = Window {
            strides: [stride; 2],
            dilations: [1, 1],
            pad_start: [pad; 2],
            out_size,
        };

        let mut expected = conv_reference(
            &x_data,
            [batch, channels, in_h, in_w],
            &weights_data,
            [channels, 1, kernel, kernel],
            Some(&bias_data),
            &window,
        );
        for x in expected.iter_mut().filter(|x| **x < 0.) {
            *x *= 0.1;
        }
        let result = eval(device, |enc| {
            let y = enc.conv(&x, &weights, Some(&bias), channels, &window)?;
            enc.unary_overwrite(UnaryOp::LeakyRelu { alpha: 0.1 }, &y)
        });
        check_values(
            &format!("depthwise {kernel} stride {stride}"),
            &result.unwrap(),
            &expected,
        );
    }
}

/// Test transposed convolutions.
#[test]
fn test_conv_transpose() {
    let device = device();
    #[derive(Clone)]
    struct Case {
        in_shape: [usize; 4],
        out_channels: usize,
        kernel: [usize; 2],
        strides: [usize; 2],
        pad: [usize; 2],
        /// Number of rows and columns to add to the end of the output.
        extra: [usize; 2],
    }
    let cases = [
        Case {
            in_shape: [2, 3, 5, 4],
            out_channels: 4,
            kernel: [3, 2],
            strides: [2, 1],
            pad: [1, 0],
            extra: [0, 0],
        },
        // The stride is larger than the kernel, and rows at the end have no inputs.
        Case {
            in_shape: [1, 2, 3, 3],
            out_channels: 3,
            kernel: [2, 1],
            strides: [3, 2],
            pad: [0, 0],
            extra: [5, 1],
        },
        Case {
            in_shape: [2, 4, 90, 50],
            out_channels: 16,
            kernel: [3, 3],
            strides: [2, 2],
            pad: [1, 1],
            extra: [1, 1],
        },
        Case {
            in_shape: [1, 3, 80, 40],
            out_channels: 12,
            kernel: [7, 4],
            strides: [1, 4],
            pad: [2, 0],
            extra: [0, 0],
        },
    ];
    for_each_parallel(pairs(&cases, &[false, true]), |(case, use_bias)| {
        let Case {
            in_shape,
            out_channels,
            kernel,
            strides,
            pad,
            extra,
        } = case;
        let [batch, in_channels, in_h, in_w] = in_shape;
        let out_size = [0, 1].map(|dim| {
            (in_shape[dim + 2] - 1) * strides[dim] + kernel[dim] - 2 * pad[dim] + extra[dim]
        });
        let window = Window {
            strides,
            dilations: [1, 1],
            pad_start: pad,
            out_size,
        };
        let weights_shape = [in_channels, out_channels, kernel[0], kernel[1]];
        let x_data = values(in_shape.iter().product(), 1);
        let weights_data = values(weights_shape.iter().product(), 2);
        let bias_data = values(out_channels, 3);
        let x = device.tensor(&x_data, &in_shape).unwrap();
        let weights = device.tensor(&weights_data, &weights_shape).unwrap();
        let bias = device.tensor(&bias_data, &[out_channels]).unwrap();

        let out_len = out_size[0] * out_size[1];
        let mut expected = vec![0.; batch * out_channels * out_len];
        if use_bias {
            for (i, x) in expected.iter_mut().enumerate() {
                *x = bias_data[i / out_len % out_channels];
            }
        }
        for (i, value) in x_data.iter().enumerate() {
            let (in_x, in_y) = (i % in_w, i / in_w % in_h);
            let (in_c, n) = (i / (in_h * in_w) % in_channels, i / (x_data.len() / batch));
            for k in 0..out_channels * kernel[0] * kernel[1] {
                let (kx, ky) = (k % kernel[1], k / kernel[1] % kernel[0]);
                let out_c = k / (kernel[0] * kernel[1]);
                let out_y = (in_y * strides[0] + ky).wrapping_sub(pad[0]);
                let out_x = (in_x * strides[1] + kx).wrapping_sub(pad[1]);
                if out_y < out_size[0] && out_x < out_size[1] {
                    let weight = weights_data[in_c * weights_data.len() / in_channels + k];
                    let image = n * out_channels + out_c;
                    expected[image * out_len + out_y * out_size[1] + out_x] += value * weight;
                }
            }
        }
        let result = eval(device, |enc| {
            enc.conv_transpose(&x, &weights, use_bias.then_some(&bias), &window)
        });
        let name = format!("conv_transpose {in_shape:?} bias {use_bias}");
        check_values(&name, &result.unwrap(), &expected);
    });
}

/// Test convolutions with 3x3 kernels, which can use a different algorithm to other sizes.
#[test]
fn test_conv_3x3() {
    let device = device();
    #[derive(Clone)]
    struct Case {
        in_shape: [usize; 4],
        out_channels: usize,
        pad: [usize; 2],
        out_size: [usize; 2],
    }

    let cases = [
        // This is large enough that tiles are processed in several chunks.
        Case {
            in_shape: [2, 32, 53, 50],
            out_channels: 48,
            pad: [1, 1],
            out_size: [53, 50],
        },
        Case {
            in_shape: [1, 64, 60, 61],
            out_channels: 40,
            pad: [0, 0],
            out_size: [58, 59],
        },
        // The padding is larger than the kernel, and different at the end.
        Case {
            in_shape: [3, 40, 30, 31],
            out_channels: 64,
            pad: [5, 0],
            out_size: [34, 32],
        },
    ];
    let options = [
        (false, UnaryOp::Identity),
        (true, UnaryOp::Identity),
        (true, UnaryOp::LeakyRelu { alpha: 0.1 }),
    ];
    for_each_parallel(pairs(&cases, &options), |(case, (use_bias, activation))| {
        let Case {
            in_shape,
            out_channels,
            pad,
            out_size,
        } = case;
        let in_channels = in_shape[1];
        let x = device
            .tensor(&values(in_shape.iter().product(), 1), &in_shape)
            .unwrap();
        let weights_data = values(out_channels * in_channels * 9, 2);
        let weights = device
            .tensor(&weights_data, &[out_channels, in_channels, 3, 3])
            .unwrap();
        let bias = device
            .tensor(&values(out_channels, 3), &[out_channels])
            .unwrap();
        // Add a column of zeros to the kernels, so that they have a different size but
        // produce the same result.
        let wide_data: Vec<f32> = weights_data
            .chunks(3)
            .flat_map(|row| [row[0], row[1], row[2], 0.])
            .collect();
        let wide_weights = device
            .tensor(&wide_data, &[out_channels, in_channels, 3, 4])
            .unwrap();
        let window = Window {
            strides: [1, 1],
            dilations: [1, 1],
            pad_start: pad,
            out_size,
        };
        let bias = use_bias.then_some(&bias);
        let conv = |weights: &Tensor| {
            let result = eval(device, |enc| {
                let y = enc.conv(&x, weights, bias, 1, &window)?;
                enc.unary_overwrite(activation, &y)
            });
            result.unwrap()
        };
        let diff = max_diff(&conv(&weights), &conv(&wide_weights));
        assert!(diff < 1e-3, "{in_shape:?} {activation:?}: {diff}");
    });
}

/// Test operations whose inputs are empty.
#[test]
fn test_empty_inputs() {
    let device = device();
    // Fill the buffer that will be used for the output, to check that it is
    // overwritten.
    let eval = |op: &dyn Fn(&mut OpEncoder) -> Result<Tensor, GpuError>| {
        eval(device, |enc| {
            let x = enc.tensor(&[5f32], &[1])?;
            enc.pad(&x, &[(0, 1023)], 5.)?;
            op(enc)
        })
    };
    let empty = |shape: &[usize]| device.tensor::<f32>(&[], shape).unwrap();

    struct Case {
        a: Tensor,
        b: Tensor,
        out_len: usize,
    }
    let cases = [
        // The output is not empty, so it is filled with zeros.
        Case {
            a: empty(&[6, 0]),
            b: empty(&[0, 5]),
            out_len: 30,
        },
        Case {
            a: empty(&[2, 3, 0]),
            b: empty(&[0, 5]),
            out_len: 30,
        },
        Case {
            a: empty(&[2, 3, 0]),
            b: empty(&[2, 0, 5]),
            out_len: 30,
        },
        Case {
            a: empty(&[0, 6]).permute(&[1, 0]).unwrap(),
            b: empty(&[5, 0]).permute(&[1, 0]).unwrap(),
            out_len: 30,
        },
        // The output is empty.
        Case {
            a: empty(&[0, 2]),
            b: device.tensor(&[1f32; 4], &[2, 2]).unwrap(),
            out_len: 0,
        },
        Case {
            a: empty(&[0, 2, 2]),
            b: device.tensor(&[1f32; 4], &[2, 2]).unwrap(),
            out_len: 0,
        },
    ];
    for Case { a, b, out_len } in cases {
        let result = eval(&|enc| enc.matmul(&a, &b, 1.)).unwrap();
        assert_eq!(result, vec![0.; out_len], "{:?} {:?}", a.shape(), b.shape());
    }

    let x = empty(&[3, 0]);
    for op in [ReduceOp::Sum, ReduceOp::L2] {
        let result = eval(&|enc| enc.reduce(op, &x, 1)).unwrap();
        assert_eq!(result, [0.; 3]);
    }
    assert!(eval(&|enc| enc.unary(UnaryOp::Exp, &x)).unwrap().is_empty());
    assert!(
        eval(&|enc| enc.softmax(&x, None, false))
            .unwrap()
            .is_empty()
    );
    let layer_norm = eval(&|enc| enc.layer_norm(&x, 1, None, None, 1e-5, false));
    assert!(layer_norm.unwrap().is_empty());

    let window = Window {
        strides: [1, 1],
        dilations: [1, 1],
        pad_start: [0, 0],
        out_size: [2, 2],
    };
    // Without input channels, the output is filled with zeros.
    let (x, weights) = (empty(&[1, 0, 3, 3]), empty(&[2, 0, 2, 2]));
    let result = eval(&|enc| enc.conv(&x, &weights, None, 1, &window));
    assert_eq!(result.unwrap(), [0.; 8]);

    let x = empty(&[0, 1, 3, 3]);
    let weights = device.tensor(&[1f32; 4], &[1, 1, 2, 2]).unwrap();
    let result = eval(&|enc| enc.conv(&x, &weights, None, 1, &window));
    assert!(result.unwrap().is_empty());
}

/// Test sampling images at positions which are given by a grid.
#[test]
fn test_grid_sample() {
    let device = device();
    let [batch, channels, in_h, in_w] = [2, 3, 6, 9];
    let [out_h, out_w] = [7, 5];
    let x_data = values(batch * channels * in_h * in_w, 1);
    // Include coordinates that are partly or completely outside the image.
    let mut coords_data: Vec<f32> = values(batch * out_h * out_w * 2, 2)
        .into_iter()
        .map(|x| x * 1.5)
        .collect();
    let special = [-1., 1., 0., -1e30, 1e30, f32::INFINITY, f32::NEG_INFINITY];
    for (i, value) in special.into_iter().enumerate() {
        coords_data[i * 3] = value;
    }
    let x = device
        .tensor(&x_data, &[batch, channels, in_h, in_w])
        .unwrap();
    let coords = device
        .tensor(&coords_data, &[batch, out_h, out_w, 2])
        .unwrap();

    for align_corners in [false, true] {
        let result = eval(device, |enc| enc.grid_sample(&x, &coords, align_corners)).unwrap();
        let mut expected = Vec::new();
        for image in 0..batch * channels {
            let pixel = |y: f32, x: f32| {
                let is_inside = (0. ..in_h as f32).contains(&y) && (0. ..in_w as f32).contains(&x);
                let index = (image * in_h + y as usize) * in_w + x as usize;
                if is_inside { x_data[index] } else { 0. }
            };
            for i in 0..out_h * out_w {
                let coord = (image / channels * out_h * out_w + i) * 2;
                let position = |coord: f32, size: usize| {
                    let position = if align_corners {
                        (coord + 1.) / 2. * (size - 1) as f32
                    } else {
                        (coord + 1.) / 2. * size as f32 - 0.5
                    };
                    position.clamp(-10., 100.)
                };
                let x = position(coords_data[coord], in_w);
                let y = position(coords_data[coord + 1], in_h);
                let (x0, y0) = (x.floor(), y.floor());
                let (weight_x, weight_y) = (x - x0, y - y0);
                let row = |y| pixel(y, x0) * (1. - weight_x) + pixel(y, x0 + 1.) * weight_x;
                expected.push(row(y0) * (1. - weight_y) + row(y0 + 1.) * weight_y);
            }
        }
        check_values(
            &format!("align_corners {align_corners}"),
            &result,
            &expected,
        );
    }

    // The result for NaNs is not specified, but this must not read outside the input.
    let nans = device
        .tensor(&[f32::NAN; 2 * 4 * 2], &[2, 1, 4, 2])
        .unwrap();
    eval(device, |enc| enc.grid_sample(&x, &nans, false)).unwrap();

    // All pixels are outside an empty image.
    let empty = device.tensor::<f32>(&[], &[2, 1, 0, 3]).unwrap();
    let result = eval(device, |enc| enc.grid_sample(&empty, &coords, true)).unwrap();
    assert_eq!(result, vec![0.; batch * out_h * out_w]);

    let result = eval(device, |enc| enc.grid_sample(&x, &x, false));
    assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
}

#[test]
fn test_resize() {
    let device = device();
    let axis = |out_size, scale, offset| ResizeAxis {
        out_size,
        scale,
        offset,
    };
    let cases = [
        // Enlarge, with coordinates that are clamped at both ends.
        ([5, 7], [axis(10, 0.5, -0.25), axis(21, 1. / 3., -1. / 3.)]),
        // Shrink one dimension and enlarge the other.
        ([9, 4], [axis(3, 3., 1.), axis(7, 0.5, 0.)]),
        ([1, 1], [axis(3, 1., -2.), axis(2, 1., 0.)]),
        ([3, 2], [axis(0, 1., 0.), axis(2, 1., 0.)]),
    ];
    let [batch, channels] = [2, 3];
    for ([in_h, in_w], axes) in cases {
        let data = values(batch * channels * in_h * in_w, 1);
        // Transpose the input to test one that isn't contiguous.
        let x = device
            .tensor(&data, &[channels, batch, in_h, in_w])
            .and_then(|x| x.permute(&[1, 0, 2, 3]))
            .unwrap();

        // Return the indices of the elements to combine, and their weights.
        let linear = |axis: ResizeAxis, i: usize, in_size: usize| {
            let coord = (i as f32 * axis.scale + axis.offset).clamp(0., (in_size - 1) as f32);
            let start = coord as usize;
            let end = (start + 1).min(in_size - 1);
            vec![(start, 1. - coord.fract()), (end, coord.fract())]
        };
        let coeff = -0.6;
        let cubic = |axis: ResizeAxis, i: usize, in_size: usize| {
            let coord = i as f32 * axis.scale + axis.offset;
            let start = coord.floor() as i32;
            (start - 1..=start + 2)
                .map(|pos| {
                    let dist = (coord - pos as f32).abs();
                    let weight = if dist <= 1. {
                        (coeff + 2.) * dist.powi(3) - (coeff + 3.) * dist.powi(2) + 1.
                    } else {
                        coeff * (dist.powi(3) - 5. * dist.powi(2) + 8. * dist - 4.)
                    };
                    (pos.clamp(0, in_size as i32 - 1) as usize, weight)
                })
                .collect()
        };
        type Samples<'a> = &'a dyn Fn(ResizeAxis, usize, usize) -> Vec<(usize, f32)>;
        let modes: [(Interpolation, Samples); 2] = [
            (Interpolation::Linear, &linear),
            (Interpolation::Cubic { coeff }, &cubic),
        ];
        for (interpolation, samples) in modes {
            let result = eval(device, |enc| enc.resize(&x, axes, interpolation)).unwrap();
            let mut expected = Vec::new();
            for image in 0..batch * channels {
                let image = image % channels * batch + image / channels;
                for y in 0..axes[0].out_size {
                    for x in 0..axes[1].out_size {
                        let mut sum = 0.;
                        for (in_y, weight_y) in samples(axes[0], y, in_h) {
                            for (in_x, weight_x) in samples(axes[1], x, in_w) {
                                let value = data[(image * in_h + in_y) * in_w + in_x];
                                sum += value * weight_y * weight_x;
                            }
                        }
                        expected.push(sum);
                    }
                }
            }
            let name = format!("{in_h}x{in_w} {axes:?} {interpolation:?}");
            check_values(&name, &result, &expected);
        }
    }

    let x = device.tensor(&[1f32; 4], &[1, 1, 2, 2]).unwrap();
    let empty = device.tensor::<f32>(&[], &[1, 1, 0, 2]).unwrap();
    let valid = axis(2, 1., 0.);
    for (x, axes) in [
        (&x, [axis(2, f32::NAN, 0.), valid]),
        (&x, [valid, axis(2, 1., f32::INFINITY)]),
        (&empty, [valid, valid]),
    ] {
        let result = eval(device, |enc| enc.resize(x, axes, Interpolation::Linear));
        assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
    }
}

/// Test that invalid arguments for convolutions and pooling are rejected.
#[test]
fn test_invalid_windows() {
    let device = device();
    let x = device.tensor(&[1f32; 4], &[1, 1, 2, 2]).unwrap();
    let window = |strides| Window {
        strides,
        dilations: [1, 1],
        pad_start: [0, 0],
        out_size: [1, 1],
    };
    let check = |result: Result<Vec<f32>, GpuError>| {
        assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
    };
    for strides in [[0, 1], [1, 0]] {
        let window = window(strides);
        check(eval(device, |enc| enc.conv(&x, &x, None, 1, &window)));
        check(eval(device, |enc| {
            enc.conv_transpose(&x, &x, None, &window)
        }));
        check(eval(device, |enc| {
            enc.pool(PoolOp::Max, &x, [2, 2], &window)
        }));
    }
    let no_channels = device.tensor::<f32>(&[], &[1, 0, 2, 2]).unwrap();
    let no_outputs = device.tensor::<f32>(&[], &[0, 1, 1, 1]).unwrap();
    check(eval(device, |enc| {
        enc.conv(&no_channels, &no_outputs, None, 0, &window([1, 1]))
    }));
}

/// Test reading data without calling `finish` first.
#[test]
fn test_read_waits() {
    let device = device();
    let n = 512;
    let data = values(n * n, 1);
    let x = device.tensor(&data, &[n, n]).unwrap();
    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    let mut result: Vec<f32> = Vec::new();

    let mut y = x.clone();
    for _ in 0..21 {
        y = encoder.unary(UnaryOp::Neg, &y).unwrap();
    }
    encoder.read(&y, &mut result).unwrap();
    assert!(result.iter().zip(&data).all(|(y, x)| *y == -x));

    // The time spent on operations that `read` waited for is not lost.
    assert!(encoder.finish().unwrap() > 0.);
    assert_eq!(encoder.finish().unwrap(), 0.);

    // This also applies if the operations don't write to the tensor.
    encoder.unary(UnaryOp::Neg, &x).unwrap();
    encoder.read(&x, &mut Vec::<f32>::new()).unwrap();
    assert!(encoder.finish().unwrap() > 0.);
}

/// Test that the results of operations can't be accessed before they are ready.
#[test]
fn test_incomplete_operations() {
    let device = device();
    let x = device.tensor(&[1f32, 2.], &[2]).unwrap();
    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    let mut other = OpEncoder::new(device, BufferPool::new()).unwrap();
    let mut data: Vec<f32> = Vec::new();

    let y = encoder.unary(UnaryOp::Neg, &x).unwrap();
    let is_invalid = |err| matches!(err, GpuError::InvalidArgument(_));
    assert!(is_invalid(other.read(&y, &mut data).unwrap_err()));
    assert!(is_invalid(other.unary(UnaryOp::Neg, &y).unwrap_err()));

    encoder.finish().unwrap();
    encoder.read(&y, &mut data).unwrap();
    assert_eq!(data, [-1., -2.]);
    let z = other.unary(UnaryOp::Neg, &y).unwrap();
    other.finish().unwrap();
    data.clear();
    other.read(&z, &mut data).unwrap();
    assert_eq!(data, [1., 2.]);

    // Operations which may have been discarded never complete.
    let y = encoder.unary(UnaryOp::Neg, &x).unwrap();
    encoder.take_pool();
    encoder.finish().unwrap();
    assert!(is_invalid(encoder.read(&y, &mut data).unwrap_err()));
}

/// Test shapes for which the number of elements overflows.
#[test]
fn test_invalid_shapes() {
    let device = device();
    // The products wrap to 0 and 4.
    let huge = [1 << (usize::BITS / 2); 2];
    let wraps_to_4 = [(1 << (usize::BITS - 2)) + 1, 4];

    let panics = |f: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err();
    let x = device.tensor(&[1f32; 4], &[4]).unwrap();
    let scalar = device.tensor(&[1f32], &[]).unwrap();
    assert!(panics(&|| drop(device.tensor::<f32>(&[], &huge))));
    assert!(x.split_dim(0, &wraps_to_4).is_err());
    assert!(scalar.broadcast(&huge).is_err());

    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    assert!(encoder.reshape(&x, &wraps_to_4).is_err());

    // Slices without elements have an offset inside the buffer.
    let x = device.tensor(&[1f32; 6], &[2, 3]).unwrap();
    let x = x
        .slice(0, 2, 2)
        .unwrap()
        .slice(1, 3, 3)
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let x = x.unsqueeze(0).unwrap();
    let result = eval(device, |enc| enc.reduce(ReduceOp::Sum, &x, 2)).unwrap();
    assert_eq!(result, [0.]);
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

/// Test that invalid arguments are reported as errors.
#[test]
fn test_invalid_arguments() {
    let device = device();
    let x = device.tensor(&[1f32; 6], &[1, 2, 3]).unwrap();
    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    for result in [
        encoder.pad(&x, &[(1, 1)], 0.),
        encoder.concat(&[], 0),
        encoder.concat(std::slice::from_ref(&x), 3),
        encoder.reduce(ReduceOp::Sum, &x, 4),
        encoder.layer_norm(&x, 4, None, None, 1e-5, false),
    ] {
        assert!(matches!(result, Err(GpuError::InvalidArgument(_))));
    }
}

/// Test that the types of tensors are checked.
#[test]
fn test_dtypes() {
    let device = device();
    let shape = [2, 2];
    let floats = device.tensor(&[1f32, 2., 3., 4.], &shape).unwrap();
    let ints = device.tensor(&[1i32, 0, 3, 4], &shape).unwrap();
    assert_eq!(floats.dtype(), DataType::Float32);
    assert_eq!(ints.dtype(), DataType::Int32);

    let mut encoder = OpEncoder::new(device, BufferPool::new()).unwrap();
    let image = |x: &Tensor| x.unsqueeze(0).unwrap().unsqueeze(0).unwrap();
    let window = Window {
        strides: [1, 1],
        dilations: [1, 1],
        pad_start: [0, 0],
        out_size: [1, 1],
    };
    for result in [
        encoder.unary(UnaryOp::Neg, &ints),
        encoder.binary(BinaryOp::Add, &floats, &ints),
        encoder.matmul(&floats, &ints, 1.),
        encoder.conv(&image(&floats), &image(&ints), None, 1, &window),
        encoder.select(&floats, &floats, &floats),
        encoder.select(&ints, &ints, &floats),
    ] {
        assert!(matches!(result, Err(GpuError::Unsupported(_))));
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

/// Return all variants of kernels that the device supports.
#[cfg(any(feature = "test-metal", feature = "test-vulkan"))]
fn all_kernels() -> Vec<std::sync::Arc<rten_gpu::backend::CachedKernel>> {
    let options = MatMulOptions::for_format(device().kernel_format());
    kernel_variants(tile_matmuls(), options.method.attention_tiles())
}

/// Test that all variants of kernels are valid SPIR-V.
///
/// This doesn't need a GPU. It requires `spirv-val` from
/// [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools).
#[test]
#[ignore = "requires spirv-val"]
fn test_validate_spirv() {
    let small = TileMatMul::SmallShared;
    let kernels = kernel_variants(&[small], small);
    for_each_parallel(kernels, |kernel| {
        let code = kernel.to_spirv().unwrap();
        let mut validator = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let bytes: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
        let mut stdin = validator.stdin.take().unwrap();
        stdin.write_all(&bytes).unwrap();
        drop(stdin);
        let output = validator.wait_with_output().unwrap();
        let errors = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{kernel:?}: {errors}");
    });
}

/// Test that all variants of kernels compile.
///
/// This is not run for CUDA because it takes too long.
#[test]
#[cfg(any(feature = "test-metal", feature = "test-vulkan"))]
fn test_compile_kernels() {
    for_each_parallel(all_kernels(), |kernel| {
        (device().compile(&kernel)).unwrap_or_else(|err| panic!("{kernel:?}: {err}"));
    });
}
