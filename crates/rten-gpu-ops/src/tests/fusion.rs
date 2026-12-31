//! Tests for combining operations.

use rten_gpu::backend::{KernelFormat, Language};
use rten_gpu::{BufferPool, GpuError, Tensor};

use super::{
    check_values, device, eval, for_each_parallel, matmul_methods, max_diff, pairs,
    set_matmul_method, test_tensor, values,
};
use crate::algorithms::matmul::MatMulMethod;
use crate::kernels::matmul::TileMatMul;
use crate::{BinaryOp, OpEncoder, UnaryOp, Window};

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
