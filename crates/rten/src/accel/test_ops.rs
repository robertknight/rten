//! Graphs for testing that accelerators give the same results as the CPU.

use std::sync::Arc;

use rten_tensor::Tensor;
use rten_tensor::prelude::*;
use rten_tensor::test_util::expect_equal_with_tolerance;

use super::Accelerator;
use crate::graph::builder::{Expr, OutputMeta};
use crate::graph::{Dimension, Graph, NodeId};
use crate::infer_shapes::{InferShapeOptions, Shape, infer_shapes};
use crate::operator::Operator;
use crate::ops;
use crate::ops::transform_inputs::TransformInputsBuilder;
use crate::value::{DataType, Scalar, Value, ValueType};

fn float_input(name: &str, shape: &[Dimension]) -> Expr {
    Expr::value_with_info(name, ValueType::Tensor(DataType::Float), shape)
}

fn seq_dim() -> Dimension {
    Dimension::Symbolic("seq".to_string())
}

/// Set the shapes and types of values in the graph.
fn add_shapes(graph: &mut Graph) {
    let result = infer_shapes(graph, InferShapeOptions::default()).unwrap();
    for (id, shape) in result.shapes {
        if let Shape::Shape(shape) = shape {
            graph.update_value_shape(id, shape);
        }
    }
    for (id, value_type) in result.types {
        graph.update_value_type(id, value_type);
    }
}

/// Return a tensor with values in `[-1, 1]`.
fn test_tensor(shape: &[usize], seed: usize) -> Tensor {
    let len: usize = shape.iter().product();
    let data: Vec<f32> = (0..len)
        .map(|i| ((i * 7919 + seed * 104_729) % 2003) as f32 / 1001. - 1.)
        .collect();
    Tensor::from_data(shape, data)
}

/// Size of inputs' fixed dimensions. This is a multiple of 16.
const N_COLS: usize = 96;

/// Sizes of the flexible dimension to test.
const SIZES: [usize; 3] = [1, 5, 128];

/// A graph which tests one operator.
pub struct Case {
    pub name: &'static str,

    /// Graph with inputs named `x`, with shape `[seq, N_COLS]`, and/or `y`, with
    /// shape `[seq, 2, N_COLS / 2]`.
    pub graph: Graph,
}

/// Create graphs which test each supported operator.
pub fn op_cases() -> Vec<Case> {
    let half = N_COLS as i32 / 2;
    let a = float_input("x", &[seq_dim(), Dimension::Fixed(N_COLS)]);
    let b = float_input(
        "y",
        &[seq_dim(), Dimension::Fixed(2), Dimension::Fixed(N_COLS / 2)],
    );

    let ints = |values: &[i32]| Expr::constant(Tensor::from(values.to_vec()));
    let floats = |shape: &[usize]| Expr::constant(test_tensor(shape, 3));

    let mut cases = Vec::new();
    let mut add_case = |name, inputs: &[&Expr], outputs: &[Expr]| {
        let inputs: Vec<Expr> = inputs.iter().map(|input| (*input).clone()).collect();
        let mut graph = Expr::make_graph(inputs, outputs);
        add_shapes(&mut graph);
        cases.push(Case { name, graph });
    };

    macro_rules! unary_case {
        ($op:expr) => {{
            add_case(stringify!($op), &[&a], &[a.unary($op)]);
        }};
    }
    unary_case!(ops::Erf {});
    unary_case!(ops::Exp {});
    unary_case!(ops::Gelu { approximate: false });
    unary_case!(ops::Gelu { approximate: true });
    unary_case!(ops::Identity {});
    unary_case!(ops::Neg {});
    unary_case!(ops::Sigmoid {});
    unary_case!(ops::Silu {});
    unary_case!(ops::Tanh {});
    unary_case!(ops::Transpose { perm: None });
    unary_case!(ops::Softmax {
        axis: -1,
        flush_nans_to_zero: false
    });
    unary_case!(ops::LogSoftmax { axis: -1 });
    unary_case!(ops::LogSoftmax { axis: 0 });
    unary_case!(ops::ReduceMean {
        axes: Some(vec![-1]),
        keep_dims: true,
        noop_with_empty_axes: false,
    });

    add_case(
        "Sqrt",
        &[&a],
        &[(a.clone() * a.clone()).unary(ops::Sqrt {})],
    );
    unary_case!(ops::Relu {});
    add_case("Add", &[&a], &[a.clone() + floats(&[N_COLS])]);
    add_case("Sub", &[&a], &[Expr::constant(1.) - a.clone()]);
    add_case("Mul", &[&a], &[a.clone() * a.clone()]);
    add_case("Div", &[&a], &[a.clone() / Expr::constant(3.)]);

    add_case(
        "MatMul constant",
        &[&a],
        &[a.binary(ops::MatMul {}, floats(&[N_COLS, 32]))],
    );
    add_case(
        "FusedMatMul constant with alpha and bias",
        &[&a],
        &[a.apply(
            ops::FusedMatMul { alpha: Some(0.5) },
            &[floats(&[N_COLS, 32]), floats(&[32])],
            &[OutputMeta::Meta((
                DataType::Float,
                vec![seq_dim(), Dimension::Fixed(32)],
            ))],
        )],
    );
    let transposed_matmul = TransformInputsBuilder::new()
        .permute(1, Some(vec![1, 0]))
        .build(Arc::new(ops::MatMul {}));
    add_case(
        "MatMul with transposed input",
        &[&a],
        &[a.apply(
            transposed_matmul,
            std::slice::from_ref(&a),
            &[OutputMeta::Meta((
                DataType::Float,
                vec![seq_dim(), seq_dim()],
            ))],
        )],
    );

    for (name, bias) in [
        ("LayerNormalization", false),
        ("LayerNormalization with bias", true),
    ] {
        let mut params = vec![floats(&[N_COLS])];
        if bias {
            params.push(floats(&[N_COLS]));
        }
        let op = ops::LayerNormalization {
            axis: -1,
            epsilon: Some(1e-5),
        };
        add_case(name, &[&a], &[a.apply(op, &params, &[OutputMeta::NoMeta])]);
    }

    let reshape =
        |x: &Expr, shape: &[i32]| x.binary(ops::Reshape { allow_zero: false }, ints(shape));
    add_case("Reshape", &[&a], &[reshape(&a, &[-1, 2, half])]);
    add_case(
        "Unsqueeze",
        &[&a],
        &[a.binary(ops::Unsqueeze {}, ints(&[1]))],
    );
    add_case(
        "Concat",
        &[&a],
        &[a.binary(ops::Concat { axis: -1 }, a.unary(ops::Neg {}))],
    );
    add_case(
        "Slice",
        &[&a],
        &[a.apply(
            ops::Slice {},
            &[ints(&[-32]), ints(&[i32::MAX]), ints(&[1])],
            &[OutputMeta::NoMeta],
        )],
    );
    let split = a.apply(
        ops::Split {
            axis: -1,
            num_outputs: None,
        },
        &[ints(&[32, N_COLS as i32 - 32])],
        &[OutputMeta::NoMeta, OutputMeta::NoMeta],
    );
    add_case("Split", &[&a], &[split.output(0), split.output(1)]);

    let selected = b
        .unary(ops::Tanh {})
        .apply(
            ops::Slice {},
            &[ints(&[1]), ints(&[2]), ints(&[1])],
            &[OutputMeta::NoMeta],
        )
        .binary(ops::Squeeze {}, ints(&[1]))
        .apply(
            ops::Slice {},
            &[ints(&[half / 2]), ints(&[half]), ints(&[1])],
            &[OutputMeta::NoMeta],
        );
    add_case(
        "Slice, Squeeze, Slice",
        &[&a, &b],
        &[a.unary(ops::Tanh {}), selected],
    );
    add_case(
        "Gather scalar",
        &[&a, &b],
        &[
            a.unary(ops::Tanh {}),
            b.binary(ops::Gather { axis: 1 }, Expr::constant(-1)),
        ],
    );

    unary_case!(ops::Abs {});
    unary_case!(ops::Cos {});
    unary_case!(ops::Sin {});
    unary_case!(ops::Ceil {});
    unary_case!(ops::Floor {});
    unary_case!(ops::Softplus {});
    unary_case!(ops::HardSwish {});
    unary_case!(ops::LeakyRelu { alpha: 0.1 });
    unary_case!(ops::Elu { alpha: 0.5 });
    unary_case!(ops::Swish { alpha: 1.5 });
    unary_case!(ops::HardSigmoid {
        alpha: 0.2,
        beta: 0.5
    });
    unary_case!(ops::Flatten { axis: 0 });
    let positive = a.unary(ops::Exp {});
    add_case("Log", &[&a], &[positive.unary(ops::Log {})]);
    add_case("Reciprocal", &[&a], &[positive.unary(ops::Reciprocal {})]);
    add_case(
        "Clip",
        &[&a],
        &[a.apply(
            ops::Clip {},
            &[Expr::constant(-0.5), Expr::constant(0.25)],
            &[OutputMeta::NoMeta],
        )],
    );
    // The first input contains negative values.
    add_case("Pow", &[&a], &[a.binary(ops::Pow {}, Expr::constant(2.))]);
    add_case("Min", &[&a], &[a.binary(ops::Min {}, floats(&[N_COLS]))]);
    add_case("Max", &[&a], &[a.binary(ops::Max {}, floats(&[N_COLS]))]);

    macro_rules! reduce_case {
        ($op:ident) => {
            add_case(
                stringify!($op),
                &[&b],
                &[b.unary(ops::$op {
                    axes: Some(vec![1]),
                    keep_dims: false,
                    noop_with_empty_axes: false,
                })],
            )
        };
    }
    reduce_case!(ReduceSum);
    reduce_case!(ReduceMin);
    reduce_case!(ReduceL1);
    reduce_case!(ReduceProd);
    reduce_case!(ReduceSumSquare);
    reduce_case!(ReduceLogSumExp);
    reduce_case!(ReduceL2);
    reduce_case!(ReduceMax);
    add_case(
        "ReduceSum with `noop_with_empty_axes`",
        &[&b],
        &[b.binary(
            ops::ReduceSum {
                axes: None,
                keep_dims: false,
                noop_with_empty_axes: true,
            },
            ints(&[1]),
        )],
    );
    unary_case!(ops::ArgMax {
        axis: -1,
        keep_dims: false
    });
    unary_case!(ops::ArgMax {
        axis: 0,
        keep_dims: true
    });
    unary_case!(ops::ArgMin {
        axis: 0,
        keep_dims: false
    });

    add_case(
        "RMSNormalization",
        &[&a],
        &[a.binary(
            ops::RMSNormalization {
                axis: -1,
                epsilon: Some(1e-5),
            },
            floats(&[N_COLS]),
        )],
    );
    add_case(
        "InstanceNormalization",
        &[&b],
        &[b.apply(
            ops::InstanceNormalization { epsilon: None },
            &[floats(&[2]), floats(&[2])],
            &[OutputMeta::NoMeta],
        )],
    );
    for p in [1, 2] {
        let op = ops::LpNormalization { axis: 1, p };
        add_case("LpNormalization", &[&b], &[b.unary(op)]);
    }
    add_case(
        "Gemm",
        &[&a],
        &[a.apply(
            ops::Gemm {
                alpha: 0.5,
                beta: 2.,
                transpose_a: false,
                transpose_b: true,
            },
            &[floats(&[32, N_COLS]), floats(&[32])],
            &[OutputMeta::NoMeta],
        )],
    );
    add_case(
        "Einsum",
        &[&b],
        &[b.binary(
            ops::Einsum {
                equation: "shw,hkw->ksh".to_string(),
            },
            floats(&[2, 7, N_COLS / 2]),
        )],
    );
    let heads = reshape(&a, &[-1, 4, 2, half / 4]);
    for equation in [
        "...qhd,...khd->...hqk",
        "...hqd,...hkd->...hqk",
        "...kd,...kv->...vd",
    ] {
        let op = ops::Einsum {
            equation: equation.to_string(),
        };
        add_case(
            "Einsum with ellipsis",
            &[&a],
            &[heads.binary(op, heads.unary(ops::Neg {}))],
        );
    }
    for transpose_rhs in [false, true] {
        let lhs = heads.clone();
        let rhs = if transpose_rhs {
            reshape(&a, &[-1, 2, 4, half / 4])
        } else {
            reshape(&a, &[-1, 2, half / 4, 4])
        };
        let shape = vec![
            seq_dim(),
            Dimension::Fixed(4),
            Dimension::Fixed(2),
            Dimension::Fixed(4),
        ];
        add_case(
            "GroupedQueryAttentionMatMul",
            &[&a],
            &[lhs.apply(
                ops::GroupedQueryAttentionMatMul {
                    repeats: 2,
                    alpha: Some(0.5),
                    transpose_rhs,
                },
                &[rhs],
                &[OutputMeta::Meta((DataType::Float, shape))],
            )],
        );
    }

    // Convert the input to an `[N, C, H, W]` image, and to a `[1, C, W]`
    // sequence with a dynamic length.
    let image = reshape(&a, &[-1, 4, 4, half / 8]);
    let sequence = a
        .unary(ops::Transpose { perm: None })
        .binary(ops::Unsqueeze {}, ints(&[0]));

    struct ConvCase {
        kernel: [usize; 2],
        groups: usize,
        strides: [usize; 2],
        dilations: [usize; 2],
        padding: ops::Padding,
        out_channels: usize,
        bias: bool,
    }
    let default = || ConvCase {
        kernel: [3, 3],
        groups: 1,
        strides: [1, 1],
        dilations: [1, 1],
        padding: [1, 1, 1, 1].into(),
        out_channels: 40,
        bias: false,
    };
    let conv_cases = [
        default(),
        // Pointwise
        ConvCase {
            kernel: [1, 1],
            padding: [0, 0, 0, 0].into(),
            bias: true,
            ..default()
        },
        // Pointwise with stride
        ConvCase {
            kernel: [1, 1],
            strides: [2, 2],
            padding: [0, 0, 0, 0].into(),
            ..default()
        },
        ConvCase {
            strides: [2, 1],
            padding: [2, 0, 1, 3].into(),
            bias: true,
            ..default()
        },
        ConvCase {
            dilations: [1, 2],
            padding: ops::Padding::Same,
            ..default()
        },
        // Grouped
        ConvCase {
            groups: 2,
            ..default()
        },
        // Depthwise
        ConvCase {
            groups: 4,
            strides: [1, 2],
            out_channels: 8,
            bias: true,
            ..default()
        },
    ];
    for case in conv_cases {
        let [kernel_h, kernel_w] = case.kernel;
        let mut params = vec![floats(&[
            case.out_channels,
            4 / case.groups,
            kernel_h,
            kernel_w,
        ])];
        if case.bias {
            params.push(floats(&[case.out_channels]));
        }
        let op = ops::Conv {
            groups: case.groups,
            strides: case.strides.to_vec(),
            dilations: case.dilations.to_vec(),
            padding: case.padding,
        };
        let output = image.apply(op, &params, &[OutputMeta::NoMeta]);
        add_case("Conv", &[&a], &[output]);
    }
    for (groups, channels) in [(1, N_COLS), (N_COLS, 1)] {
        let op = ops::Conv {
            groups,
            strides: vec![1],
            dilations: vec![3],
            padding: [3, 3].into(),
        };
        let output = sequence.binary(op, floats(&[N_COLS, channels, 3]));
        add_case("Conv 1D", &[&a], &[output]);
    }

    let conv_transpose = |x: &Expr, kernel: &[usize], strides: &[usize], padding: &[usize]| {
        let op = ops::ConvTranspose {
            groups: 1,
            dilations: vec![1; strides.len()],
            strides: strides.to_vec(),
            padding: padding.into(),
            output_padding: None,
        };
        x.apply(
            op,
            &[floats(kernel), floats(&[kernel[1]])],
            &[OutputMeta::NoMeta],
        )
    };
    add_case(
        "ConvTranspose",
        &[&a],
        &[conv_transpose(
            &image,
            &[4, 5, 3, 4],
            &[1, 2],
            &[1, 0, 0, 1],
        )],
    );
    add_case(
        "ConvTranspose 1D",
        &[&a],
        &[conv_transpose(&sequence, &[N_COLS, 5, 8], &[4], &[2, 2])],
    );

    // Treat `y` as a sequence with a batch size of 2.
    for (direction, has_bias) in [
        (ops::Direction::Forward, false),
        (ops::Direction::Reverse, true),
        (ops::Direction::Bidirectional, true),
    ] {
        let hidden_size = 7;
        let n_dirs = direction.num_directions();
        let mut params = vec![
            floats(&[n_dirs, hidden_size * 3, N_COLS / 2]),
            floats(&[n_dirs, hidden_size * 3, hidden_size]),
        ];
        if has_bias {
            params.push(floats(&[n_dirs, hidden_size * 6]));
        }
        let op = ops::GRU {
            direction,
            hidden_size,
            linear_before_reset: true,
        };
        let output = b.apply(op, &params, &[OutputMeta::NoMeta, OutputMeta::NoMeta]);
        add_case("GRU", &[&b], &[output.output(0), output.output(1)]);

        let mut params = vec![
            floats(&[n_dirs, hidden_size * 4, N_COLS / 2]),
            floats(&[n_dirs, hidden_size * 4, hidden_size]),
        ];
        if has_bias {
            params.push(floats(&[n_dirs, hidden_size * 8]));
        }
        let op = ops::LSTM {
            direction,
            hidden_size,
        };
        let output = b.apply(op, &params, &[const { OutputMeta::NoMeta }; 3]);
        add_case("LSTM", &[&b], &[0, 1, 2].map(|i| output.output(i)));
    }

    for ceil_mode in [false, true] {
        let op = ops::MaxPool {
            kernel_size: [3, 3].into(),
            padding: [1, 1, 1, 1].into(),
            strides: [2, 2].into(),
            ceil_mode,
        };
        add_case("MaxPool", &[&a], &[image.unary(op)]);
    }
    for count_include_pad in [false, true] {
        let op = ops::AveragePool {
            kernel_size: [2, 3].into(),
            padding: [1, 1, 0, 1].into(),
            count_include_pad,
            strides: [1, 2].into(),
            ceil_mode: false,
        };
        add_case("AveragePool", &[&a], &[image.unary(op)]);
    }
    add_case(
        "GlobalAveragePool",
        &[&a],
        &[image.unary(ops::GlobalAveragePool {})],
    );

    add_case(
        "GlobalMaxPool",
        &[&a],
        &[image.unary(ops::GlobalMaxPool {})],
    );
    add_case(
        "BatchNormalization",
        &[&a],
        &[image.apply(
            ops::BatchNormalization { epsilon: 1e-5 },
            &[
                floats(&[4]),
                floats(&[4]),
                floats(&[4]),
                Expr::constant(Tensor::from(vec![0.5f32, 1., 2., 3.])),
            ],
            &[OutputMeta::NoMeta],
        )],
    );
    for mode in [
        ops::DepthToSpaceMode::DepthColumnRow,
        ops::DepthToSpaceMode::ColumnRowDepth,
    ] {
        let op = ops::DepthToSpace {
            block_size: 2,
            mode,
        };
        let image = reshape(&a, &[-1, 8, 2, half / 8]);
        add_case("DepthToSpace", &[&a], &[image.unary(op)]);

        let op = ops::SpaceToDepth {
            block_size: 2,
            mode,
        };
        let image = reshape(&a, &[-1, 2, 4, half / 4]);
        add_case("SpaceToDepth", &[&a], &[image.unary(op)]);
    }

    add_case(
        "Pad",
        &[&b],
        &[b.apply(
            ops::Pad {
                mode: ops::PadMode::Constant,
            },
            &[ints(&[0, 1, -3, 2, 0, 5]), Expr::constant(0.5)],
            &[OutputMeta::NoMeta],
        )],
    );
    for (name, mode) in [
        ("Pad with reflect mode", ops::PadMode::Reflect),
        ("Pad with edge mode", ops::PadMode::Edge),
        ("Pad with wrap mode", ops::PadMode::Wrap),
    ] {
        for padding in [[0, 0, 7, 0, 0, 4], [0, 1, -3, 0, 1, 5]] {
            add_case(name, &[&b], &[b.binary(ops::Pad { mode }, ints(&padding))]);
        }
    }
    for (axis, shape) in [(1, [6, N_COLS / 2]), (2, [2, 3 * N_COLS / 2])] {
        let [rows, cols] = shape.map(Dimension::Fixed);
        add_case(
            "RepeatInterleave",
            &[&b],
            &[b.apply(
                ops::RepeatInterleave { axis, repeats: 3 },
                &[],
                &[OutputMeta::Meta((
                    DataType::Float,
                    vec![seq_dim(), rows, cols],
                ))],
            )],
        );
    }
    add_case(
        "Expand",
        &[&b],
        &[b.binary(ops::Unsqueeze {}, ints(&[1]))
            .binary(ops::Expand {}, ints(&[3, 1, 1]))],
    );
    add_case("Tile", &[&b], &[b.binary(ops::Tile {}, ints(&[2, 1, 3]))]);
    for (start, end, step) in [
        (1, i32::MAX, 3),
        (-1, i32::MIN, -1),
        (20, 3, -4),
        (i32::MAX, -9, -2),
    ] {
        add_case(
            "Slice with steps",
            &[&a],
            &[a.apply(
                ops::Slice {},
                &[ints(&[start]), ints(&[end]), ints(&[1]), ints(&[step])],
                &[OutputMeta::NoMeta],
            )],
        );
    }
    let empty = Expr::constant(Tensor::<f32>::zeros(&[0]));
    add_case(
        "Resize with scales",
        &[&a],
        &[image.apply(
            ops::Resize {
                mode: ops::ResizeMode::Nearest,
                coord_mode: ops::CoordTransformMode::Asymmetric,
                nearest_mode: ops::NearestMode::Floor,
            },
            &[
                empty.clone(),
                Expr::constant(Tensor::from(vec![1f32, 1., 2., 1.5])),
            ],
            &[OutputMeta::NoMeta],
        )],
    );
    let no_input = empty.clone();
    add_case(
        "Resize with sizes",
        &[&b],
        &[reshape(&b, &[1, 2, -1, half]).apply(
            ops::Resize {
                mode: ops::ResizeMode::Nearest,
                coord_mode: ops::CoordTransformMode::HalfPixel,
                nearest_mode: ops::NearestMode::RoundPreferFloor,
            },
            &[empty.clone(), empty, ints(&[1, 2, 7, 11])],
            &[OutputMeta::NoMeta],
        )],
    );
    let linear = ops::ResizeMode::Linear;
    for (name, mode, coord_mode, sizes) in [
        (
            "Linear resize",
            linear,
            ops::CoordTransformMode::HalfPixel,
            [1, 2, 7, 11],
        ),
        (
            "Linear resize, PyTorch half pixel",
            linear,
            ops::CoordTransformMode::PytorchHalfPixel,
            [1, 2, 1, 11],
        ),
        (
            "Linear resize, asymmetric",
            linear,
            ops::CoordTransformMode::Asymmetric,
            [1, 2, 7, 2],
        ),
        (
            "Linear resize, align corners",
            linear,
            ops::CoordTransformMode::AlignCorners,
            [1, 2, 1, 11],
        ),
        (
            "Cubic resize",
            ops::ResizeMode::Cubic { coeff_a: -0.75 },
            ops::CoordTransformMode::HalfPixel,
            [1, 2, 7, 11],
        ),
        (
            "Cubic resize, align corners",
            ops::ResizeMode::Cubic { coeff_a: -0.5 },
            ops::CoordTransformMode::AlignCorners,
            [1, 2, 7, 2],
        ),
    ] {
        let resize = ops::Resize {
            mode,
            coord_mode,
            nearest_mode: ops::NearestMode::default(),
        };
        add_case(
            name,
            &[&b],
            &[reshape(&b, &[1, 2, -1, half]).apply(
                resize,
                &[no_input.clone(), no_input.clone(), ints(&sizes)],
                &[OutputMeta::NoMeta],
            )],
        );
    }
    // Operations which can run as one kernel. `x` is computed on the GPU and used twice.
    let x = a.unary(ops::Exp {});
    let scale = floats(&[N_COLS]);
    let snake = (x.clone() * scale.clone()).unary(ops::Sin {});
    let snake = snake.binary(ops::Pow {}, Expr::constant(Tensor::from(2f32)));
    add_case("Snake activation", &[&a], &[x + snake * scale]);
    add_case(
        "Gather last axis",
        &[&b],
        &[b.binary(
            ops::Gather { axis: 1 },
            Expr::constant(Tensor::from([[0, 1, -1], [1, 1, 0]])),
        )],
    );
    let uneven_split = a.apply(
        ops::Split {
            axis: -1,
            num_outputs: Some(5),
        },
        &[],
        &[const { OutputMeta::NoMeta }; 5],
    );
    add_case(
        "Split with uneven outputs",
        &[&a],
        &[uneven_split.output(0), uneven_split.output(4)],
    );

    // Operators on integers, which run on the CPU, combined with ones that run
    // on the GPU.
    let shape = a.unary(ops::Shape {
        start: None,
        end: None,
    });
    let seq_len = shape.binary(ops::Gather { axis: 0 }, Expr::constant(0));
    let positions = Expr::constant(0).apply(
        ops::Range {},
        &[seq_len, Expr::constant(1)],
        &[OutputMeta::NoMeta],
    );
    let is_odd = positions
        .binary(ops::Mod { fmod: false }, Expr::constant(2))
        .binary(ops::Unsqueeze {}, ints(&[1]));
    let selected = is_odd.apply(
        ops::Where {},
        &[a.unary(ops::Neg {}), a.clone()],
        &[OutputMeta::Meta((
            DataType::Float,
            vec![seq_dim(), Dimension::Fixed(N_COLS)],
        ))],
    );
    add_case("Where with computed condition", &[&a], &[selected]);

    cases.extend(other_op_cases());
    cases.extend(elementwise_op_cases());
    cases.extend(indexing_op_cases());
    cases.extend(attention_op_cases());
    #[cfg(feature = "contrib")]
    cases.extend(contrib_op_cases());
    cases
}

/// Create graphs which test operators that need inputs with other shapes.
fn other_op_cases() -> Vec<Case> {
    let mut cases = CaseList::new();
    let x = cases.x.clone();
    let vector = || constant_floats(&[N_COLS]);
    let reshape = |shape: &[i32]| {
        let shape = Expr::constant(Tensor::from(shape.to_vec()));
        x.binary(ops::Reshape { allow_zero: false }, shape)
    };
    let grid_sample = |align_corners| {
        let (image, coords) = (reshape(&[-1, 4, 4, 6]), reshape(&[-1, 3, 16, 2]));
        image.binary(ops::GridSample { align_corners }, coords)
    };
    let columns = x.unary(ops::Transpose { perm: None });
    let mean_row = x.unary(ops::ReduceMean {
        axes: Some(vec![0]),
        keep_dims: false,
        noop_with_empty_axes: false,
    });

    for (name, output) in [
        ("GridSample", grid_sample(false)),
        ("GridSample, align corners", grid_sample(true)),
        (
            "MatMul of matrix and vector",
            x.binary(ops::MatMul {}, vector()),
        ),
        (
            "MatMul of batch and vector",
            reshape(&[-1, 1, N_COLS as i32]).binary(ops::MatMul {}, vector()),
        ),
        (
            "MatMul of vector and matrix",
            vector().binary(ops::MatMul {}, columns),
        ),
        (
            "MatMul of vectors",
            mean_row.binary(ops::MatMul {}, vector()),
        ),
    ] {
        cases.add(name, &[output]);
    }
    cases.cases
}

/// Collects graphs which have the input `x`.
struct CaseList {
    x: Expr,
    cases: Vec<Case>,
}

impl CaseList {
    fn new() -> CaseList {
        CaseList {
            x: float_input("x", &[seq_dim(), Dimension::Fixed(N_COLS)]),
            cases: Vec::new(),
        }
    }

    fn add(&mut self, name: &'static str, outputs: &[Expr]) {
        let mut graph = Expr::make_graph([self.x.clone()], outputs);
        add_shapes(&mut graph);
        self.cases.push(Case { name, graph });
    }

    /// Add a graph whose outputs are the first `n_outputs` outputs of an operator.
    ///
    /// Each input must be different.
    fn add_op<Op: Operator + Send + Sync>(
        &mut self,
        name: &'static str,
        op: Op,
        inputs: &[Option<Expr>],
        n_outputs: usize,
    ) {
        self.add_op_with_outputs(name, op, inputs, &vec![true; n_outputs]);
    }

    /// Variant of [`add_op`](Self::add_op) where only some of the operator's outputs are used.
    fn add_op_with_outputs<Op: Operator + Send + Sync>(
        &mut self,
        name: &'static str,
        op: Op,
        inputs: &[Option<Expr>],
        is_used: &[bool],
    ) {
        // Create a graph which computes the inputs, then add the operator.
        let input_exprs: Vec<Expr> = inputs.iter().flatten().cloned().collect();
        let mut graph = Expr::make_graph([self.x.clone()], &input_exprs);
        let mut ids = graph.output_ids().to_vec().into_iter();
        assert_eq!(ids.len(), input_exprs.len());
        let input_ids: Vec<Option<NodeId>> = inputs
            .iter()
            .map(|input| input.as_ref().and_then(|_| ids.next()))
            .collect();
        let outputs: Vec<Option<NodeId>> = (is_used.iter())
            .map(|used| used.then(|| graph.add_value(None, None, None).unwrap()))
            .collect();
        let output_ids: Vec<NodeId> = outputs.iter().copied().flatten().collect();
        graph
            .add_op(None, Arc::new(op), &input_ids, &outputs)
            .unwrap();
        graph.set_output_ids(&output_ids);
        add_shapes(&mut graph);
        self.cases.push(Case { name, graph });
    }
}

fn constant_floats(shape: &[usize]) -> Expr {
    Expr::constant(test_tensor(shape, 3))
}

fn constant_ints(values: &[i32]) -> Expr {
    Expr::constant(Tensor::from(values.to_vec()))
}

/// Return metadata for an output with a given type, whose dimensions are not known.
fn dynamic_output(dtype: DataType, ndim: usize) -> OutputMeta {
    let dims = (0..ndim).map(|i| Dimension::Symbolic(format!("dim{i}")));
    OutputMeta::Meta((dtype, dims.collect()))
}

/// Create graphs which test operators that compute each element from the same position in the
/// inputs.
fn elementwise_op_cases() -> Vec<Case> {
    let mut cases = CaseList::new();
    let x = cases.x.clone();
    let vector = || constant_floats(&[N_COLS]);

    macro_rules! unary_cases {
        ($x:expr, $($op:ident),*) => {
            $(cases.add(stringify!($op), &[$x.unary(ops::$op {})]);)*
        };
    }
    unary_cases!(x, Asin, Acos, Atan, Atanh, Asinh, Tan, Sinh, Cosh, Softsign);
    // Avoid zeros, because the CPU returns one for them.
    unary_cases!(x.clone() + Expr::constant(1e-4), Sign);
    let scaled = x.clone() * Expr::constant(4.);
    unary_cases!(scaled, Round);
    unary_cases!(x.unary(ops::Exp {}) + Expr::constant(1.), Acosh);

    cases.add("PRelu", &[x.binary(ops::PRelu {}, vector())]);
    for fmod in [false, true] {
        let op = ops::Mod { fmod };
        cases.add("Mod", &[scaled.binary(op, Expr::constant(-0.7))]);
    }

    macro_rules! variadic_cases {
        ($($op:ident),*) => {
            $(
                // Use an input twice, to check that it isn't overwritten.
                let args = [vector(), x.clone()];
                let output = x.apply(ops::$op {}, &args, &[OutputMeta::NoMeta]);
                cases.add(stringify!($op), &[output]);
            )*
        };
    }
    variadic_cases!(Sum, Mean, Max, Min);
    cases.add("Mean of one input", &[x.unary(ops::Mean {})]);

    // Create a rounded vector that is equal to `scaled` in some places.
    let scaled = scaled.unary(ops::Round {});
    let rounded = (vector() * Expr::constant(4.)).unary(ops::Round {});
    macro_rules! compare_cases {
        ($($op:ident),*) => {
            $(
                let from_floats = scaled.binary(ops::$op {}, rounded.clone());
                let ints = |x: &Expr| x.unary(ops::Cast { to: DataType::Int32 });
                let from_ints = ints(&scaled).binary(ops::$op {}, ints(&rounded));
                cases.add(stringify!($op), &[from_floats, from_ints]);
            )*
        };
    }
    compare_cases!(Equal, Less, LessOrEqual, Greater, GreaterOrEqual);

    let zero = || Expr::constant(0.);
    let is_positive = x.binary(ops::Greater {}, zero());
    let is_small = x.binary(ops::Less {}, vector());
    macro_rules! logical_cases {
        ($($op:ident),*) => {
            $(cases.add(stringify!($op), &[is_positive.binary(ops::$op {}, is_small.clone())]);)*
        };
    }
    logical_cases!(And, Or, Xor);
    cases.add("Not", &[is_positive.unary(ops::Not {})]);

    // Create infinities.
    let inf = x.clone()
        / is_positive.unary(ops::Cast {
            to: DataType::Float,
        });
    cases.add("IsInf", &[inf.unary(ops::IsInf {})]);
    cases.add("IsNaN", &[(inf.clone() - inf).unary(ops::IsNaN {})]);

    let to_int = scaled.unary(ops::Cast {
        to: DataType::Int32,
    });
    let to_float = to_int.binary(ops::CastLike {}, x.clone());
    cases.add("Cast", &[to_int, to_float]);

    cases.cases
}

/// Create graphs which test operators that generate tensors, or select elements by position.
fn indexing_op_cases() -> Vec<Case> {
    let mut cases = CaseList::new();
    let x = cases.x.clone();
    let images = x.binary(
        ops::Reshape { allow_zero: false },
        constant_ints(&[-1, 2, 6, 8]),
    );
    let one = |dtype| [dynamic_output(dtype, 2)];

    for (upper, k) in [(false, 0), (true, 2), (true, -3)] {
        let output = images.binary(ops::Trilu { upper }, Expr::constant(k));
        cases.add("Trilu", &[output]);
    }
    let eye = x.unary(ops::EyeLike { dtype: None, k: 1 });
    cases.add("EyeLike", &[eye]);

    // Range with a limit that depends on the input.
    let limit = x.unary(ops::ReduceMax {
        axes: None,
        keep_dims: false,
        noop_with_empty_axes: false,
    });
    let range = Expr::constant(-3.).apply(
        ops::Range {},
        &[limit, Expr::constant(0.25)],
        &[dynamic_output(DataType::Float, 1)],
    );
    cases.add("Range", &[range]);

    let shape = x.unary(ops::Shape {
        start: None,
        end: None,
    });
    let constant = shape.apply(
        ops::ConstantOfShape {
            value: Scalar::Float(2.5),
        },
        &[],
        &one(DataType::Float),
    );
    cases.add("ConstantOfShape", &[constant * x.clone()]);

    let arg_max = |axis| {
        x.unary(ops::ArgMax {
            axis,
            keep_dims: true,
        })
    };
    for axis in [0, 1] {
        let output = x.binary(ops::GatherElements { axis }, arg_max(axis));
        let updates = output.unary(ops::Neg {});
        cases.add("GatherElements", &[output]);

        let args = [arg_max(axis), updates];
        let result = one(DataType::Float);
        let op = ops::ScatterElements {
            axis,
            reduction: None,
        };
        cases.add("ScatterElements", &[x.apply(op, &args, &result)]);
        let op = ops::Scatter { axis };
        cases.add("Scatter", &[x.apply(op, &args, &result)]);
    }

    let indices =
        |shape: &[usize], values: &[i32]| Expr::constant(Tensor::from_data(shape, values.to_vec()));
    let transposed = images.unary(ops::Transpose {
        perm: Some(vec![1, 2, 0, 3]),
    });
    for (batch_dims, indices) in [
        (0, indices(&[2, 2], &[1, 0, 0, -1])),
        (1, indices(&[2, 3, 1], &[5, 0, 1, -1, 2, 2])),
    ] {
        let output = transposed.apply(
            ops::GatherND { batch_dims },
            &[indices],
            &[dynamic_output(
                DataType::Float,
                5 - 2 * (1 - batch_dims) - 1,
            )],
        );
        cases.add("GatherND", &[output]);
    }

    // Replace slices and separate elements.
    let slices = transposed.apply(
        ops::GatherND { batch_dims: 0 },
        &[indices(&[2, 2], &[0, 3, 1, 1])],
        &[dynamic_output(DataType::Float, 3)],
    );
    for (indices, updates) in [
        (indices(&[2, 2], &[1, 0, 0, -1]), slices),
        (
            indices(&[1, 2, 4], &[0, 5, 0, 7, -1, 2, 0, 3]),
            constant_floats(&[1, 2]),
        ),
    ] {
        let output = transposed.apply(
            ops::ScatterND { reduction: None },
            &[indices, updates],
            &[dynamic_output(DataType::Float, 4)],
        );
        cases.add("ScatterND", &[output]);
    }

    for axis in [-1, 0] {
        let positions = x.unary(ops::ArgMax {
            axis: 1,
            keep_dims: false,
        });
        let output = positions.apply(
            ops::OneHot { axis },
            &[
                Expr::constant(N_COLS as i32),
                Expr::constant(Tensor::from(vec![-1f32, 2.])),
            ],
            &one(DataType::Float),
        );
        cases.add("OneHot", &[output]);
    }

    for (batch_axis, time_axis, lengths) in [(0, 1, &[4, 1][..]), (1, 0, &[1, 2, 0, 2, 1, 2])] {
        let op = ops::ReverseSequence {
            batch_axis,
            time_axis,
        };
        cases.add(
            "ReverseSequence",
            &[transposed.binary(op, constant_ints(lengths))],
        );
    }

    let op = ops::LayerNormalization {
        axis: -1,
        epsilon: None,
    };
    let unknown_shape = x.apply(ops::Neg {}, &[], &[dynamic_output(DataType::Float, 2)]);
    let params = [(); 2].map(|_| constant_floats(&[N_COLS]));
    cases.add(
        "LayerNormalization with unknown input shape",
        &[unknown_shape.apply(op, &params, &[OutputMeta::NoMeta])],
    );

    for (axis, exclusive, reverse) in [(-1, false, false), (0, true, false), (1, false, true)] {
        let op = ops::CumSum { exclusive, reverse };
        cases.add("CumSum", &[x.binary(op, Expr::constant(axis))]);
    }

    for (axis, largest, k) in [(None, true, 5), (Some(1), false, 3), (Some(-1), true, 8)] {
        let op = ops::TopK {
            axis,
            largest,
            sorted: true,
        };
        let output = images.apply(
            op,
            &[constant_ints(&[if axis == Some(1) { 2 } else { k }])],
            &[
                dynamic_output(DataType::Float, 4),
                dynamic_output(DataType::Int32, 4),
            ],
        );
        cases.add("TopK", &[output.output(0), output.output(1)]);
    }

    cases.cases
}

/// Create graphs which test ONNX Runtime's activation and normalization operators.
#[cfg(feature = "contrib")]
fn contrib_op_cases() -> Vec<Case> {
    let mut cases = CaseList::new();
    let x = cases.x.clone();
    let vector = || Some(constant_floats(&[N_COLS]));

    cases.add("com.microsoft.Gelu", &[x.unary(ops::GeluMicrosoft {})]);

    let op = ops::SimplifiedLayerNormalization {
        axis: -1,
        epsilon: Some(1e-5),
    };
    let inputs = [Some(x.clone()), vector()];
    cases.add_op("SimplifiedLayerNormalization", op, &inputs, 1);

    for (name, bias, is_used) in [
        ("SkipSimplifiedLayerNormalization", None, &[true][..]),
        (
            "SkipSimplifiedLayerNormalization with bias and sum",
            vector(),
            &[true, false, false, true],
        ),
    ] {
        let op = ops::SkipSimplifiedLayerNormalization { epsilon: 1e-5 };
        let skip = x.unary(ops::Exp {});
        let inputs = [Some(x.clone()), Some(skip), vector(), bias];
        cases.add_op_with_outputs(name, op, &inputs, is_used);
    }

    for (name, bias, input_bias, is_used) in [
        ("SkipLayerNormalization", None, None, &[true][..]),
        (
            "SkipLayerNormalization with biases and sum",
            vector(),
            vector(),
            &[true, false, false, true],
        ),
    ] {
        let op = ops::SkipLayerNormalization { epsilon: 1e-5 };
        let skip = x.unary(ops::Exp {});
        let inputs = [Some(x.clone()), Some(skip), vector(), bias, input_bias];
        cases.add_op_with_outputs(name, op, &inputs, is_used);
    }
    cases.cases
}

/// Create graphs which test attention operators.
fn attention_op_cases() -> Vec<Case> {
    let mut cases = CaseList::new();
    let x = cases.x.clone();
    let reshape =
        |shape: &[i32]| x.binary(ops::Reshape { allow_zero: false }, constant_ints(shape));
    let ints =
        |shape: &[usize], values: &[i32]| Expr::constant(Tensor::from_data(shape, values.to_vec()));

    // Dimensions of the inputs. Keys and values have 6 steps and 3 past ones where possible.
    let (heads, size) = (4, 12);
    let hidden_size = heads * size;
    let batch_query = |batch: i32| reshape(&[batch, -1, hidden_size as i32]);
    let query = batch_query(2);

    // Standard attention
    let key_value = |heads: usize| {
        [
            constant_floats(&[2, 6, heads * size]),
            constant_floats(&[2, 6, heads * 7]),
        ]
        .map(Some)
    };
    let past = |batch: usize, heads: usize, value_size: usize| {
        [
            constant_floats(&[batch, heads, 3, size]),
            constant_floats(&[batch, heads, 3, value_size]),
        ]
        .map(Some)
    };
    let attention = |kv_heads: usize| ops::Attention {
        is_causal: false,
        kv_num_heads: Some(kv_heads as u32),
        q_num_heads: Some(heads as u32),
        scale: None,
        softcap: 0.,
    };
    let bool_mask = |len| {
        let mask: Vec<i32> = (0..len).map(|i| (i != 1) as i32).collect();
        Some(ints(&[1, len as usize], &mask))
    };

    for (name, op, mask, past, lengths) in [
        ("Attention", attention(4), None, [None, None], None),
        (
            "Attention with groups and float mask",
            ops::Attention {
                scale: Some(0.5),
                softcap: 2.,
                ..attention(2)
            },
            Some(constant_floats(&[2, 1, 1, 9])),
            past(2, 2, 7),
            None,
        ),
        (
            "Attention with causal and bool masks",
            ops::Attention {
                is_causal: true,
                ..attention(4)
            },
            bool_mask(9),
            past(2, 4, 7),
            None,
        ),
        (
            "Attention with lengths",
            attention(4),
            None,
            [None, None],
            Some(constant_ints(&[6, 2])),
        ),
    ] {
        let [key, value] = key_value(op.kv_num_heads.unwrap() as usize);
        let [past_key, past_value] = past;
        let inputs = [
            Some(query.clone()),
            key,
            value,
            mask,
            past_key,
            past_value,
            lengths,
        ];
        cases.add_op(name, op, &inputs, 3);
    }

    // Causal attention with lengths, where the number of queries and keys match.
    let split_query = batch_query(1).apply(
        ops::Split {
            axis: -1,
            num_outputs: Some(3),
        },
        &[],
        &[const { OutputMeta::NoMeta }; 3],
    );
    let seq_len = batch_query(1).unary(ops::Shape {
        start: Some(1),
        end: Some(2),
    });
    let op = ops::Attention {
        is_causal: true,
        q_num_heads: Some(2),
        ..attention(2)
    };
    let mut inputs = [0, 1, 2].map(|i| Some(split_query.output(i))).to_vec();
    inputs.extend([None, None, None, Some(seq_len.clone())]);
    cases.add_op("Causal attention with lengths", op, &inputs, 1);

    let rotary_caches = || {
        [
            Expr::constant(test_tensor(&[300, size / 2], 4)),
            Expr::constant(test_tensor(&[300, size / 2], 5)),
        ]
        .map(Some)
    };

    #[cfg(feature = "contrib")]
    {
        let multi_head = |unidirectional| ops::MultiHeadAttention {
            mask_filter_value: -3.,
            num_heads: heads as u32,
            scale: None,
            unidirectional,
        };
        let packed = reshape(&[1, -1, heads as i32, 3, 8]);
        cases.add_op(
            "MultiHeadAttention with packed input",
            multi_head(true),
            &[Some(packed)],
            1,
        );
        cases.add_op(
            "MultiHeadAttention with one input",
            multi_head(false),
            &[Some(query.clone())],
            1,
        );
        let [key, value] = key_value(heads);
        let [past_key, past_value] = past(2, heads, 7);
        let padding_mask = [1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0];
        let inputs = [
            Some(query.clone()),
            key,
            value,
            Some(constant_floats(&[hidden_size * 2 + heads * 7])),
            Some(ints(&[2, 9], &padding_mask)),
            Some(constant_floats(&[1, heads, 1, 9])),
            past_key,
            past_value,
        ];
        cases.add_op(
            "MultiHeadAttention with masks",
            multi_head(true),
            &inputs,
            3,
        );

        let group_query = |kv_heads: usize| ops::GroupQueryAttention {
            num_heads: heads as u32,
            kv_num_heads: kv_heads as u32,
            scale: None,
            do_rotary: false,
            rotary_interleaved: false,
            local_window_size: None,
            softcap: 0.,
            smooth_softmax: false,
        };

        // Input which contains the queries, keys and values.
        let packed = reshape(&[1, -1, N_COLS as i32]);
        let len = packed.unary(ops::Shape {
            start: Some(1),
            end: Some(2),
        });
        let last_position = len.clone() + Expr::constant(-1);
        let scalar = |x: &Expr| x.binary(ops::Squeeze {}, constant_ints(&[0]));
        let [cos, sin] = rotary_caches();
        let inputs = [
            Some(packed),
            None,
            None,
            None,
            None,
            Some(last_position),
            Some(scalar(&len)),
            cos,
            sin,
        ];
        let op = ops::GroupQueryAttention {
            do_rotary: true,
            ..group_query(2)
        };
        cases.add_op("GroupQueryAttention with packed input", op, &inputs, 3);

        // Separate inputs with a past key and value.
        let query = batch_query(1);
        let split = query.apply(
            ops::Split {
                axis: -1,
                num_outputs: Some(2),
            },
            &[],
            &[OutputMeta::NoMeta, OutputMeta::NoMeta],
        );
        let last_position = seq_len.clone() + Expr::constant(2);
        let total_len = scalar(&seq_len) + Expr::constant(3);
        let [cos, sin] = rotary_caches();
        let [past_key, past_value] = past(1, 2, size);
        let inputs = [
            Some(query),
            Some(split.output(0)),
            Some(split.output(1)),
            past_key,
            past_value,
            Some(last_position),
            Some(total_len),
            cos,
            sin,
            None,
            Some(constant_floats(&[1, heads, 300, 300])),
        ];
        let op = ops::GroupQueryAttention {
            do_rotary: true,
            rotary_interleaved: true,
            local_window_size: Some(4),
            softcap: 3.,
            ..group_query(2)
        };
        cases.add_op("GroupQueryAttention with past", op, &inputs, 3);

        let [cos, sin] = rotary_caches();
        let op = ops::RotaryEmbeddingMicrosoft {
            interleaved: false,
            num_heads: None,
            rotary_embedding_dim: 0,
        };
        let inputs = [Some(batch_query(2)), Some(ints(&[1], &[40])), cos, sin];
        cases.add_op("RotaryEmbeddingMicrosoft", op, &inputs, 1);
    }

    // Input with shape `[batch, heads, seq, size]`, where only part of each head is rotated.
    let input = reshape(&[-1, 2, 3, 16]);
    for interleaved in [false, true] {
        let [cos, sin] = rotary_caches();
        let positions = input
            .unary(ops::Shape {
                start: Some(0),
                end: Some(1),
            })
            .binary(ops::Concat { axis: 0 }, constant_ints(&[3]));
        let positions = constant_ints(&[7, 0, 299]).binary(ops::Expand {}, positions);
        let op = ops::RotaryEmbedding {
            interleaved,
            num_heads: 0,
            rotary_embedding_dim: size,
        };
        let inputs = [Some(input.clone()), cos, sin, Some(positions)];
        cases.add_op("RotaryEmbedding with positions", op, &inputs, 1);
    }
    let op = ops::RotaryEmbedding {
        interleaved: false,
        num_heads: 8,
        rotary_embedding_dim: 0,
    };
    let caches = [4, 5].map(|seed| Some(Expr::constant(test_tensor(&[1, 3, 2], seed))));
    let [cos, sin] = caches;
    let inputs = [Some(reshape(&[-1, 3, 32])), cos, sin];
    cases.add_op("RotaryEmbedding", op, &inputs, 1);

    cases.cases
}

/// Create graphs which the CPU rejects when they are run, because an operator's inputs
/// or attributes are invalid.
pub fn invalid_op_cases() -> Vec<Case> {
    let x = float_input("x", &[seq_dim(), Dimension::Fixed(N_COLS)]);
    let floats = |shape: &[usize]| Expr::constant(test_tensor(shape, 3));
    let ints = |values: &[i32]| Expr::constant(Tensor::from(values.to_vec()));

    let mut cases = Vec::new();
    let mut add_case = |name, output: Expr| {
        let graph = Expr::make_graph([x.clone()], [output]);
        cases.push(Case { name, graph });
    };
    let output_shape = |ndim: usize| {
        let dims = (0..ndim).map(|i| Dimension::Symbolic(format!("dim{i}")));
        [OutputMeta::Meta((DataType::Float, dims.collect()))]
    };

    let mut add_transpose = |name, perm: &[usize]| {
        let op = ops::Transpose {
            perm: Some(perm.to_vec()),
        };
        add_case(name, x.unary(op));
    };
    add_transpose("Transpose with repeated dimension", &[0, 0]);
    add_transpose("Transpose with invalid dimension", &[0, 2]);
    add_transpose("Transpose with too few dimensions", &[0]);

    let op = ops::Pad {
        mode: ops::PadMode::Edge,
    };
    let padding = ints(&[0, -(N_COLS as i32), 0, 3]);
    add_case(
        "Pad with empty dimension",
        x.apply(op, &[padding], &output_shape(2)),
    );

    let transposed_matmul = TransformInputsBuilder::new()
        .permute(1, Some(vec![1, 1]))
        .build(Arc::new(ops::MatMul {}));
    add_case(
        "MatMul with invalid input permutation",
        x.apply(
            transposed_matmul,
            &[floats(&[N_COLS, N_COLS])],
            &output_shape(2),
        ),
    );

    let image = x.apply(
        ops::Reshape { allow_zero: false },
        &[ints(&[-1, 4, 4, N_COLS as i32 / 16])],
        &output_shape(4),
    );
    // Vectors with one element are not broadcast.
    for bias_shape in [&[][..], &[1], &[1, 8]] {
        let conv = ops::Conv {
            groups: 1,
            strides: vec![1, 1],
            dilations: vec![1, 1],
            padding: [0, 0, 0, 0].into(),
        };
        let params = [floats(&[8, 4, 1, 1]), floats(bias_shape)];
        add_case("Conv bias", image.apply(conv, &params, &output_shape(4)));

        let conv_transpose = ops::ConvTranspose {
            groups: 1,
            strides: vec![1, 1],
            dilations: vec![1, 1],
            padding: [0, 0, 0, 0].into(),
            output_padding: None,
        };
        let params = [floats(&[4, 8, 1, 1]), floats(bias_shape)];
        add_case(
            "ConvTranspose bias",
            image.apply(conv_transpose, &params, &output_shape(4)),
        );

        for (name, scale_shape, bias_shape) in [
            ("InstanceNormalization scale", bias_shape, &[4][..]),
            ("InstanceNormalization bias", &[4], bias_shape),
        ] {
            let op = ops::InstanceNormalization { epsilon: None };
            let params = [floats(scale_shape), floats(bias_shape)];
            add_case(name, image.apply(op, &params, &output_shape(4)));
        }

        add_case(
            "FusedMatMul bias",
            x.apply(
                ops::FusedMatMul { alpha: None },
                &[floats(&[N_COLS, 8]), floats(bias_shape)],
                &output_shape(2),
            ),
        );
    }

    // The bias can be broadcast to the output, but can't change its shape.
    let gemm = ops::Gemm {
        alpha: 1.,
        beta: 1.,
        transpose_a: false,
        transpose_b: false,
    };
    let params = [floats(&[N_COLS, 8]), floats(&[2, 1, 8])];
    add_case("Gemm bias", x.apply(gemm, &params, &output_shape(2)));

    cases
}

/// Check that an accelerator doesn't run an operator which the CPU rejects.
pub fn check_invalid_op_case(accelerator: Arc<dyn Accelerator>, Case { name, graph }: Case) {
    let input = test_tensor(&[5, N_COLS], 1);
    let run = || {
        let inputs = vec![(graph.input_ids()[0], input.view().into())];
        graph
            .run(inputs, graph.output_ids(), None, None)
            .map(|_| ())
    };
    assert!(run().is_err(), "{name}: CPU should fail");
    graph.set_accelerator(accelerator);
    assert!(run().is_err(), "{name}: should fail");
}

/// Run a test case and compare the results with the CPU.
///
/// `tolerance` is the maximum difference between values.
pub fn check_op_case(
    accelerator: Arc<dyn Accelerator>,
    Case { name, graph }: Case,
    tolerance: f32,
) {
    let input_names: Vec<Option<String>> = graph
        .input_ids()
        .iter()
        .map(|id| graph.get_node(*id).unwrap().name().map(|s| s.to_string()))
        .collect();
    let run = |tensors: &[Tensor]| -> Vec<Tensor<f32>> {
        let inputs = graph.input_ids().iter().copied();
        let inputs = inputs
            .zip(tensors.iter().map(|x| x.view().into()))
            .collect();
        let outputs = graph
            .run(inputs, graph.output_ids(), None, None)
            .unwrap_or_else(|err| panic!("{name}: {err}"));
        outputs
            .into_iter()
            .map(|output| match output {
                Value::Int32Tensor(output) => output.map(|x| *x as f32),
                output => output.try_into().unwrap(),
            })
            .collect()
    };

    let inputs = SIZES.map(|size| -> Vec<Tensor> {
        input_names
            .iter()
            .map(|name| match name.as_deref() {
                Some("x") => test_tensor(&[size, N_COLS], 1),
                _ => test_tensor(&[size, 2, N_COLS / 2], 2),
            })
            .collect()
    });
    let expected = inputs.each_ref().map(|tensors| run(tensors));

    graph.set_accelerator(accelerator);
    for ((size, tensors), expected) in SIZES.iter().zip(&inputs).zip(expected) {
        let outputs = run(tensors);
        assert_eq!(outputs.len(), expected.len());
        for (output, expected) in outputs.into_iter().zip(expected) {
            expect_equal_with_tolerance(&output, &expected, tolerance, 0.)
                .unwrap_or_else(|err| panic!("{name}: {err} for size {size}"));
        }
    }
}
