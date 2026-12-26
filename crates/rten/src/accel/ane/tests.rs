use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use rten_tensor::Tensor;
use rten_tensor::prelude::*;
use rten_tensor::rng::XorShiftRng;
use rten_tensor::test_util::expect_equal_with_tolerance;

use super::operators::MAX_DIM_SIZE;
use super::{
    AneExecutor, BUNDLE_DIR, WEIGHTS_FILE, Weights, is_worthwhile, supported_ops, weights_key,
};
use crate::accel::recording::MAX_PROGRAMS;
use crate::accel::support::OpSupport;
use crate::graph::builder::{Expr, OutputMeta};
use crate::graph::{Dimension, Graph};
use crate::infer_shapes::{InferShapeOptions, infer_shapes};
use crate::ops;
use crate::ops::Padding;
use crate::ops::transform_inputs::TransformInputsBuilder;
use crate::value::{DataType, Value, ValueType};

fn float_input(name: &str, ndim: usize) -> Expr {
    let shape: Vec<Dimension> = (0..ndim)
        .map(|dim| Dimension::Symbolic(format!("{name}_{dim}")))
        .collect();
    Expr::value_with_info(name, ValueType::Tensor(DataType::Float), &shape)
}

fn random(shape: &[usize], seed: u64) -> Tensor {
    let mut rng = XorShiftRng::new(seed);
    let mut tensor = Tensor::<f32>::rand(shape, &mut rng);
    tensor.apply(|x| x * 2. - 1.);
    tensor
}

fn run(graph: &Graph, inputs: &[Tensor]) -> Vec<Tensor> {
    let inputs = graph
        .input_ids()
        .iter()
        .zip(inputs)
        .map(|(id, input)| (*id, input.view().into()))
        .collect();
    graph
        .run(inputs, graph.output_ids(), None, None)
        .unwrap()
        .into_iter()
        .map(|output| Value::try_into(output).unwrap())
        .collect()
}

/// Check that a graph gives the same results on the ANE and CPU.
fn check_graph(name: &str, graph: &mut Graph, executor: &Arc<AneExecutor>, inputs: &[Tensor]) {
    check_graph_with_tolerance(name, graph, executor, inputs, 0.005);
}

/// Check that the results from the ANE and CPU differ by no more than `tolerance`, relative
/// to the largest value.
fn check_graph_with_tolerance(
    name: &str,
    graph: &mut Graph,
    executor: &Arc<AneExecutor>,
    inputs: &[Tensor],
    tolerance: f32,
) {
    graph.set_accelerator(None);
    let expected = run(graph, inputs);
    graph.set_accelerator(Some(executor.clone()));
    let actual = run(graph, inputs);
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(&expected) {
        assert_eq!(actual.shape(), expected.shape(), "{name}");
        // Rounding errors depend on the size of intermediate values, so allow small values
        // to have errors in proportion to the largest one.
        let max = expected.iter().fold(1f32, |max, x| max.max(x.abs()));
        expect_equal_with_tolerance(actual, expected, max * tolerance, 0.)
            .unwrap_or_else(|err| panic!("{name}: {err}"));
    }
}

/// Return a directory for files used by this process's tests.
///
/// The system deletes this eventually. It isn't deleted when tests finish, because it is
/// shared by all of them.
fn test_cache_dir() -> PathBuf {
    std::env::temp_dir().join(format!("rten-ane-tests-{}", std::process::id()))
}

fn new_executor(graph: &Graph) -> AneExecutor {
    AneExecutor::new(graph, supported_ops(graph), &[], &test_cache_dir()).unwrap()
}

/// Create an executor which runs all operators on the ANE.
fn executor_for_testing(name: &str, graph: &Graph) -> Arc<AneExecutor> {
    let mut executor = new_executor(graph);
    let n_ops = graph
        .iter()
        .filter(|(_, node)| node.as_operator().is_some())
        .count();
    assert_eq!(executor.ops.len(), n_ops, "{name}");
    executor.always_use_ane = true;
    Arc::new(executor)
}

/// Set the types of values, which must be known for operators to be supported.
fn set_types(graph: &mut Graph) {
    let result = infer_shapes(graph, InferShapeOptions::default()).unwrap();
    for (id, value_type) in result.types {
        graph.update_value_type(id, value_type);
    }
}

fn n_programs(executor: &AneExecutor) -> usize {
    executor.programs.programs.lock().unwrap().len()
}

#[test]
fn test_ops() {
    struct Case {
        name: &'static str,
        graph: Graph,
        inputs: Vec<Tensor>,
    }

    let constant = |shape: &[usize]| Expr::constant(random(shape, 5678));
    let ints = |values: &[i32]| Expr::constant(Tensor::from(values.to_vec()));
    let mut cases = Vec::new();
    let mut add_case = |name, inputs: &[&Expr], output: Expr, shapes: &[&[usize]]| {
        let inputs: Vec<Expr> = inputs.iter().map(|input| (*input).clone()).collect();
        cases.push(Case {
            name,
            graph: Expr::make_graph(inputs, [output]),
            inputs: shapes
                .iter()
                .enumerate()
                .map(|(i, shape)| random(shape, 1234 + i as u64))
                .collect(),
        });
    };

    macro_rules! unary_case {
        ($name:expr, $op:expr, $shape:expr) => {{
            let x = float_input("x", $shape.len());
            add_case($name, &[&x], x.unary($op), &[&$shape]);
        }};
    }
    macro_rules! binary_case {
        ($name:expr, $op:expr, $rhs:expr, $shape:expr) => {{
            let x = float_input("x", $shape.len());
            add_case($name, &[&x], x.binary($op, $rhs), &[&$shape]);
        }};
    }
    macro_rules! apply_case {
        ($name:expr, $op:expr, $params:expr, $shape:expr) => {{
            let x = float_input("x", $shape.len());
            let output = x.apply($op, &$params, &[OutputMeta::NoMeta]);
            add_case($name, &[&x], output, &[&$shape]);
        }};
    }

    unary_case!("relu", ops::Relu {}, [2, 5]);
    unary_case!("gelu", ops::Gelu { approximate: false }, [2, 5]);
    unary_case!("approx gelu", ops::Gelu { approximate: true }, [2, 5]);
    for (name, axis) in [("softmax", 1), ("softmax, last axis", -1)] {
        let op = ops::Softmax {
            axis,
            flush_nans_to_zero: false,
        };
        unary_case!(name, op, [2, 5, 7]);
    }
    for (name, axis) in [("log softmax", 1), ("log softmax, last axis", -1)] {
        unary_case!(name, ops::LogSoftmax { axis }, [2, 5, 7]);
    }
    unary_case!("transpose", ops::Transpose { perm: None }, [2, 3, 5]);
    let perm = Some(vec![1, 0, 2]);
    unary_case!("transpose with perm", ops::Transpose { perm }, [2, 3, 5]);

    binary_case!("add", ops::Add {}, constant(&[3, 1]), [2, 3, 5]);
    binary_case!("add scalar", ops::Add {}, Expr::constant(2.5), [3, 5]);
    binary_case!("sub", ops::Sub {}, constant(&[5]), [3, 5]);
    binary_case!("mul", ops::Mul {}, constant(&[2, 1, 1]), [3, 5]);
    let divisor = Expr::constant(Tensor::from([2f32, 3., -4., 5., 6.]));
    binary_case!("div", ops::Div {}, divisor, [3, 5]);

    let reshape = ops::Reshape { allow_zero: false };
    binary_case!("reshape", reshape, ints(&[0, -1, 2]), [3, 8]);

    unary_case!("neg", ops::Neg {}, [2, 5]);
    unary_case!("squeeze", ops::Squeeze {}, [1, 3, 1, 5]);
    binary_case!(
        "squeeze with axes",
        ops::Squeeze {},
        ints(&[-2]),
        [1, 3, 1, 5]
    );
    binary_case!("unsqueeze", ops::Unsqueeze {}, ints(&[-1, 0]), [3, 5]);

    apply_case!(
        "slice",
        ops::Slice {},
        [ints(&[1, -3]), ints(&[i32::MAX, -1])],
        [4, 7]
    );
    apply_case!(
        "slice with axes and steps",
        ops::Slice {},
        [ints(&[1, 0]), ints(&[7, 4]), ints(&[-1, 0]), ints(&[2, 3])],
        [4, 3, 8]
    );

    let (x, y) = (float_input("x", 3), float_input("y", 3));
    let shapes: &[&[usize]] = &[&[2, 3, 5], &[2, 4, 5]];
    let output = x.apply(
        ops::Concat { axis: -2 },
        &[y.clone(), constant(&[2, 1, 5])],
        &[OutputMeta::NoMeta],
    );
    add_case("concat", &[&x, &y], output, shapes);

    let (x, y) = (float_input("x", 4), float_input("y", 4));
    let shapes: &[&[usize]] = &[&[2, 1, 3, 5], &[1, 4, 5, 7]];
    add_case(
        "matmul",
        &[&x, &y],
        x.binary(ops::MatMul {}, y.clone()),
        shapes,
    );
    let matmul = TransformInputsBuilder::new()
        .permute(0, Some(vec![0, 2, 1, 3]))
        .permute(1, None)
        .build(Arc::new(ops::MatMul {}));
    let shapes: &[&[usize]] = &[&[2, 3, 1, 5], &[7, 5, 4, 1]];
    let output = x.binary(matmul, y.clone());
    add_case("matmul with transposed inputs", &[&x, &y], output, shapes);

    binary_case!(
        "matmul, constant rhs",
        ops::MatMul {},
        constant(&[5, 7]),
        [2, 3, 5]
    );
    binary_case!(
        "matmul, constant 3D rhs",
        ops::MatMul {},
        constant(&[2, 5, 7]),
        [2, 3, 5]
    );
    let x = float_input("x", 2);
    let output = constant(&[3, 5]).binary(ops::MatMul {}, x.clone());
    add_case("matmul, constant lhs", &[&x], output, &[&[5, 7]]);
    let matmul = TransformInputsBuilder::new()
        .permute(1, Some(vec![1, 0]))
        .build(Arc::new(ops::MatMul {}));
    binary_case!(
        "matmul, transposed constant",
        matmul,
        constant(&[7, 5]),
        [3, 5]
    );
    apply_case!(
        "fused matmul",
        ops::FusedMatMul { alpha: Some(0.5) },
        [constant(&[5, 7]), constant(&[7])],
        [2, 3, 5]
    );

    apply_case!(
        "layer norm",
        ops::LayerNormalization {
            axis: -1,
            epsilon: None
        },
        [constant(&[16]), constant(&[16])],
        [2, 3, 16]
    );
    apply_case!(
        "layer norm, two axes",
        ops::LayerNormalization {
            axis: 1,
            epsilon: Some(1e-12)
        },
        [constant(&[3, 16])],
        [2, 3, 16]
    );

    let conv = |groups, padding, strides: &[usize], dilations: &[usize]| ops::Conv {
        groups,
        padding,
        strides: strides.to_vec(),
        dilations: dilations.to_vec(),
    };
    apply_case!(
        "1D conv",
        conv(1, [1, 0].into(), &[2], &[1]),
        [constant(&[6, 4, 3]), constant(&[6])],
        [2, 4, 11]
    );
    apply_case!(
        "1D conv, dilation of 5",
        conv(1, [10, 7].into(), &[1], &[5]),
        [constant(&[6, 4, 5]), constant(&[6])],
        [2, 4, 43]
    );
    apply_case!(
        "1D grouped conv, dilation of 7",
        conv(2, Padding::Same, &[1], &[7]),
        [constant(&[6, 2, 4])],
        [1, 4, 42]
    );
    apply_case!(
        "2D conv",
        conv(1, [0, 1, 2, 3].into(), &[1, 2], &[2, 1]),
        [constant(&[6, 4, 3, 2])],
        [2, 4, 11, 9]
    );
    apply_case!(
        "2D depthwise conv, same padding",
        conv(4, Padding::Same, &[2, 2], &[1, 1]),
        [constant(&[4, 1, 3, 4]), constant(&[4])],
        [1, 4, 11, 8]
    );

    let max_pool = |kernel_size: &[usize], padding, strides: &[usize], ceil_mode| ops::MaxPool {
        kernel_size: kernel_size.into(),
        padding,
        strides: strides.into(),
        ceil_mode,
    };
    let op = max_pool(&[3], [1, 0].into(), &[2], false);
    unary_case!("1D max pool", op, [2, 4, 11]);
    let op = max_pool(&[2, 2], [0, 0, 1, 1].into(), &[2, 2], false);
    unary_case!("max pool with unused padding", op, [2, 4, 8, 6]);
    let op = max_pool(&[3, 2], [1, 0, 0, 1].into(), &[1, 2], false);
    unary_case!("max pool with uneven padding", op, [2, 4, 11, 9]);
    let op = max_pool(&[3, 3], [0, 0, 0, 0].into(), &[2, 2], true);
    unary_case!("max pool with ceil mode", op, [1, 4, 8, 7]);
    let op = max_pool(&[3, 2], Padding::Same, &[2, 2], false);
    unary_case!("max pool with same padding", op, [1, 4, 8, 7]);

    unary_case!("abs", ops::Abs {}, [2, 5]);
    unary_case!("erf", ops::Erf {}, [2, 5]);
    unary_case!("exp", ops::Exp {}, [2, 5]);
    let hard_sigmoid = ops::HardSigmoid {
        alpha: 0.7,
        beta: 0.4,
    };
    unary_case!("hard sigmoid", hard_sigmoid, [2, 5]);
    unary_case!("hard swish", ops::HardSwish {}, [2, 5]);
    unary_case!("leaky relu", ops::LeakyRelu { alpha: 0.1 }, [2, 5]);
    unary_case!("sigmoid", ops::Sigmoid {}, [2, 5]);
    unary_case!("silu", ops::Silu {}, [2, 5]);
    unary_case!("swish", ops::Swish { alpha: 1.7 }, [2, 5]);
    unary_case!("tanh", ops::Tanh {}, [2, 5]);
    binary_case!("square", ops::Pow {}, Expr::constant(2.), [2, 5]);
    let bounds = [Expr::constant(-0.3), Expr::constant(0.6)];
    apply_case!("clip", ops::Clip {}, bounds, [2, 5]);
    binary_case!("clip, min only", ops::Clip {}, Expr::constant(0.), [2, 5]);
    binary_case!("max", ops::Max {}, constant(&[5]), [3, 5]);
    binary_case!("min", ops::Min {}, constant(&[5]), [3, 5]);
    let x = float_input("x", 2);
    let output = x.unary(ops::Abs {}).unary(ops::Sqrt {});
    add_case("sqrt", &[&x], output, &[&[2, 5]]);

    macro_rules! reduce_case {
        ($name:expr, $op:ident, $axes:expr, $keep_dims:expr) => {
            let op = ops::$op {
                axes: $axes,
                keep_dims: $keep_dims,
                noop_with_empty_axes: false,
            };
            unary_case!($name, op, [2, 3, 5, 7]);
        };
    }
    reduce_case!("reduce L2", ReduceL2, Some(vec![-1]), true);
    reduce_case!("reduce max", ReduceMax, Some(vec![1]), false);
    reduce_case!("reduce mean", ReduceMean, Some(vec![-1, -2]), true);
    reduce_case!("reduce min", ReduceMin, Some(vec![0, 2]), false);
    reduce_case!("reduce sum, all axes", ReduceSum, None, true);

    let average_pool = |padding, count_include_pad| ops::AveragePool {
        kernel_size: [3, 2].as_slice().into(),
        padding,
        count_include_pad,
        strides: [2, 1].as_slice().into(),
        ceil_mode: false,
    };
    let op = average_pool([1, 0, 1, 1].into(), false);
    unary_case!("average pool", op, [2, 4, 11, 9]);
    let op = average_pool([1, 0, 1, 1].into(), true);
    unary_case!("average pool including padding", op, [2, 4, 11, 9]);
    unary_case!(
        "global average pool",
        ops::GlobalAveragePool {},
        [2, 4, 11, 9]
    );

    let conv_transpose = |groups, padding, strides: &[usize], output_padding| ops::ConvTranspose {
        groups,
        dilations: vec![1; strides.len()],
        padding,
        strides: strides.to_vec(),
        output_padding,
    };
    apply_case!(
        "1D transposed conv",
        conv_transpose(1, [1, 0].into(), &[2], None),
        [constant(&[4, 6, 5]), constant(&[6])],
        [1, 4, 11]
    );
    apply_case!(
        "2D transposed conv",
        conv_transpose(1, [0, 1, 1, 0].into(), &[3, 2], None),
        [constant(&[4, 6, 3, 4])],
        [2, 4, 5, 7]
    );
    apply_case!(
        "2D transposed conv with output padding",
        conv_transpose(1, [1, 1, 1, 1].into(), &[2, 2], Some(vec![1, 1])),
        [constant(&[4, 6, 3, 3]), constant(&[6])],
        [1, 4, 5, 7]
    );
    apply_case!(
        "2D depthwise transposed conv",
        conv_transpose(4, [0, 0, 0, 0].into(), &[2, 2], None),
        [constant(&[4, 1, 2, 2])],
        [1, 4, 5, 7]
    );

    let gemm = |transpose_a, transpose_b, alpha, beta| ops::Gemm {
        alpha,
        beta,
        transpose_a,
        transpose_b,
    };
    apply_case!(
        "gemm",
        gemm(false, true, 1., 1.),
        [constant(&[7, 5]), constant(&[7])],
        [3, 5]
    );
    apply_case!(
        "gemm with scales",
        gemm(true, false, 0.5, 2.),
        [constant(&[5, 7]), constant(&[3, 1])],
        [5, 3]
    );

    // Reshape and transpose 6D values.
    let reshape =
        |x: &Expr, shape: &[i32]| x.binary(ops::Reshape { allow_zero: false }, ints(shape));
    let x = float_input("x", 4);
    let windows = reshape(&x, &[1, 2, 3, 4, 5, 6]);
    let perm = Some(vec![0, 1, 3, 2, 4, 5]);
    let transposed = windows.unary(ops::Transpose { perm });
    let output = reshape(&transposed, &[8, 15, 6]);
    add_case("6D transpose", &[&x], output, &[&[1, 6, 20, 6]]);
    let perm = Some(vec![5, 1, 0, 3, 2, 4]);
    let output = windows.unary(ops::Transpose { perm });
    add_case("6D output", &[&x], output, &[&[1, 6, 20, 6]]);

    let (x, y) = (float_input("x", 5), float_input("y", 3));
    let shapes: &[&[usize]] = &[&[2, 3, 4, 5, 6], &[4, 7, 6]];
    let einsum = ops::Einsum {
        equation: "bnhwc,hkc->bnhwk".to_string(),
    };
    add_case("einsum", &[&x, &y], x.binary(einsum, y.clone()), shapes);

    apply_case!(
        "instance norm",
        ops::InstanceNormalization { epsilon: None },
        [constant(&[4]), constant(&[4])],
        [2, 4, 5, 7]
    );
    apply_case!(
        "1D instance norm",
        ops::InstanceNormalization {
            epsilon: Some(1e-3)
        },
        [constant(&[4]), constant(&[4])],
        [2, 4, 35]
    );

    apply_case!(
        "1D instance norm, large channels",
        ops::InstanceNormalization { epsilon: None },
        [constant(&[512]), constant(&[512])],
        [1, 512, 91]
    );

    let rms_norm = |epsilon| ops::RMSNormalization {
        axis: -1,
        epsilon: Some(epsilon),
    };
    binary_case!("RMS norm", rms_norm(1e-6), constant(&[16]), [2, 3, 16]);
    let x = float_input("x", 3);
    // These values overflow if they are squared.
    let large = x.binary(ops::Mul {}, Expr::constant(5000.));
    let output = large.binary(rms_norm(1e-6), constant(&[16]));
    add_case("RMS norm, large values", &[&x], output, &[&[2, 3, 16]]);
    let small = x.binary(ops::Mul {}, Expr::constant(0.01));
    let output = small.binary(rms_norm(1e-3), constant(&[16]));
    add_case("RMS norm, large epsilon", &[&x], output, &[&[2, 3, 16]]);

    binary_case!("expand", ops::Expand {}, ints(&[2, 1, 4, 5]), [3, 1, 5]);
    unary_case!("flatten", ops::Flatten { axis: 2 }, [2, 3, 5, 7]);

    let gather = ops::Gather { axis: 1 };
    binary_case!("gather", gather, Expr::constant(-2), [2, 5, 7]);
    let gather = ops::Gather { axis: -1 };
    binary_case!("gather range", gather, ints(&[1, 2, 3]), [2, 5, 7]);
    let gather = ops::Gather { axis: 1 };
    let indices = Expr::constant(Tensor::from([[4, 0, 1], [-1, 2, 2]]));
    binary_case!("gather, 2D indices", gather, indices, [2, 5, 7]);

    let pad = || ops::Pad {
        mode: ops::PadMode::Constant,
    };
    let pads = ints(&[0, 1, 0, 2, 0, 0, 3, 1]);
    binary_case!("pad", pad(), pads, [1, 4, 5, 7]);
    let params = [ints(&[0, 1, 1, 0]), Expr::constant(-0.5)];
    apply_case!("pad with value", pad(), params, [3, 5]);

    let nearest = ops::Resize {
        mode: ops::ResizeMode::Nearest,
        coord_mode: ops::CoordTransformMode::Asymmetric,
        nearest_mode: ops::NearestMode::Floor,
    };
    let empty = Expr::constant(Tensor::<f32>::zeros(&[0]));
    let scales = Expr::constant(Tensor::from([1f32, 1., 2., 3.]));
    apply_case!("nearest resize", nearest, [empty, scales], [1, 4, 5, 7]);

    for Case {
        name,
        mut graph,
        inputs,
    } in cases
    {
        set_types(&mut graph);
        let executor = executor_for_testing(name, &graph);
        check_graph(name, &mut graph, &executor, &inputs);
        assert_eq!(n_programs(&executor), 1, "{name} did not use ANE");
    }
}

/// Test that operators run on the CPU if a dimension is too large for the ANE.
#[test]
fn test_large_dims() {
    let size = MAX_DIM_SIZE + 1;
    let cols = Expr::constant(random(&[64, size], 1));
    let x = float_input("x", 2);
    let large = x.binary(ops::MatMul {}, cols);
    let sum = large.binary(ops::Add {}, Expr::constant(random(&[size], 2)));
    let relu = sum.unary(ops::Relu {});

    for (name, output, expected_programs) in [("matmul", sum, 1), ("relu", relu, 1)] {
        let mut graph = Expr::make_graph([x.clone()], [output]);
        set_types(&mut graph);
        let executor = executor_for_testing(name, &graph);
        check_graph(name, &mut graph, &executor, &[random(&[3, 64], 3)]);
        assert_eq!(n_programs(&executor), expected_programs, "{name}");
    }

    let x = float_input("x", 2);
    let scale = Expr::constant(random(&[2, 1], 1));
    let weights = Expr::constant(random(&[4, 8], 1));
    for (name, output, shape) in [
        ("large input", x.unary(ops::Relu {}), [2, size]),
        ("broadcast", x.binary(ops::Mul {}, scale), [2, size]),
        ("matmul rows", x.binary(ops::MatMul {}, weights), [size, 4]),
    ] {
        let mut graph = Expr::make_graph([x.clone()], [output]);
        let executor = executor_for_testing(name, &graph);
        check_graph(name, &mut graph, &executor, &[random(&shape, 3)]);
        assert_eq!(n_programs(&executor), 0, "{name}");
    }
}

#[test]
fn test_resize() {
    let x = float_input("x", 4);
    let input = random(&[2, 3, 4, 7], 1234);
    let empty = Expr::constant(Tensor::<f32>::zeros(&[0]));
    let sizes = |sizes: [i32; 4]| [empty.clone(), Expr::constant(Tensor::from(sizes))];
    let targets = [
        ("larger", sizes([2, 3, 8, 14])),
        ("much larger", sizes([2, 3, 32, 56])),
        ("larger and smaller", sizes([2, 3, 9, 5])),
        ("smaller", sizes([2, 3, 2, 7])),
        (
            "scales",
            [
                Expr::constant(Tensor::from([1f32, 1., 0.5, 2.])),
                Expr::constant(Tensor::<i32>::zeros(&[0])),
            ],
        ),
    ];
    for coord_mode in [
        ops::CoordTransformMode::HalfPixel,
        ops::CoordTransformMode::PytorchHalfPixel,
        ops::CoordTransformMode::Asymmetric,
        ops::CoordTransformMode::AlignCorners,
    ] {
        for (name, [scales, sizes]) in &targets {
            let resize = ops::Resize {
                mode: ops::ResizeMode::Linear,
                coord_mode,
                nearest_mode: ops::NearestMode::default(),
            };
            let output = x.apply(
                resize,
                &[empty.clone(), scales.clone(), sizes.clone()],
                &[OutputMeta::NoMeta],
            );
            let mut graph = Expr::make_graph([x.clone()], [output]);
            let name = format!("{name}, {coord_mode:?}");
            let executor = executor_for_testing(&name, &graph);
            // Allow a larger error than for other operators, because the ANE is less
            // accurate if the ratio between the sizes is not a power of two.
            check_graph_with_tolerance(
                &name,
                &mut graph,
                &executor,
                std::slice::from_ref(&input),
                0.01,
            );
            assert_eq!(n_programs(&executor), 1, "{name} did not use ANE");
        }
    }
}

#[test]
fn test_split() {
    let cases = [
        // The last output is smaller than the others.
        (None, Some(4), 4),
        (Some(vec![1, 4, 2]), None, 3),
    ];
    for (sizes, num_outputs, n_outputs) in cases {
        let x = float_input("x", 3);
        // Permute the input from [2, 7, 5] to [5, 2, 7].
        let op = TransformInputsBuilder::new()
            .permute(0, Some(vec![2, 0, 1]))
            .build(Arc::new(ops::Split {
                axis: -1,
                num_outputs,
            }));
        let operands: Vec<Expr> = sizes
            .into_iter()
            .map(|sizes: Vec<i32>| Expr::constant(Tensor::from(sizes)))
            .collect();
        let split = x.apply(op, &operands, &vec![OutputMeta::NoMeta; n_outputs]);
        let outputs: Vec<Expr> = (0..n_outputs).map(|i| split.output(i)).collect();
        let mut graph = Expr::make_graph([x], outputs);
        let executor = executor_for_testing("split", &graph);
        check_graph("split", &mut graph, &executor, &[random(&[2, 7, 5], 1)]);
        assert_eq!(n_programs(&executor), 1);
    }
}

/// Test that `LogSoftmax` is accurate for elements where the softmax is too small for half
/// precision.
#[test]
fn test_log_softmax_small_values() {
    let x = float_input("x", 2);
    let mut graph = Expr::make_graph([x.clone()], [x.unary(ops::LogSoftmax { axis: -1 })]);
    let executor = executor_for_testing("log softmax", &graph);
    let input = Tensor::from([[0.5, -40., 1.5, 30.], [200., 0.1, 100., 199.]]);
    check_graph("log softmax", &mut graph, &executor, &[input]);
}

/// Test softmax with masks that contain the values which models use to ignore positions.
#[test]
fn test_masked_softmax() {
    let (x, mask) = (float_input("x", 4), float_input("mask", 4));
    let op = ops::AddSoftmax {
        flush_nans_to_zero: false,
    };
    let mut graph = Expr::make_graph([x.clone(), mask.clone()], [x.binary(op, mask)]);
    let executor = executor_for_testing("masked softmax", &graph);

    let seq = 8;
    // The last two values are infinite in half precision.
    for masked in [-1e4, -65504., f32::MIN, f32::NEG_INFINITY] {
        let mask = |shape: &[usize], is_masked: &dyn Fn(usize, usize) -> bool| {
            let data: Vec<f32> = (0..shape.iter().product())
                .map(|i| {
                    if is_masked(i / seq, i % seq) {
                        masked
                    } else {
                        0.
                    }
                })
                .collect();
            Tensor::from_data(shape, data)
        };
        let padding = mask(&[1, 1, 1, seq], &|_, col| col >= 5);
        let causal = mask(&[1, 1, seq, seq], &|row, col| col > row);
        for scale in [1., 30.] {
            let mut x = random(&[2, 4, seq, seq], 1234);
            x.apply(|x| x * scale);
            for mask in [&padding, &causal] {
                let name = format!("mask {masked}, scale {scale}");
                check_graph(&name, &mut graph, &executor, &[x.clone(), mask.clone()]);
            }
        }

        // If all positions are masked, the result is finite even if it is NaN on the CPU.
        let all = mask(&[1, 1, 1, seq], &|_, _| true);
        let output = run(&graph, &[random(&[1, 1, seq, seq], 1), all]).remove(0);
        assert!(output.iter().all(|x| x.is_finite()));
    }
}

/// Test a graph where the CPU runs an operator between those that run on the ANE.
#[test]
fn test_mixed_graph() {
    let x = float_input("x", 2);
    let weights = |seed| Expr::constant(random(&[256, 256], seed));
    let a = x.binary(ops::MatMul {}, weights(1)).unary(ops::Relu {});
    // This operator is not supported on the ANE.
    let b = a.unary(ops::Identity {});
    // `a` is used by two programs.
    let c = b
        .binary(ops::MatMul {}, weights(2))
        .binary(ops::Add {}, a.clone());
    let d = c.unary(ops::Relu {});
    let mut graph = Expr::make_graph([x], [d, c, b]);

    set_types(&mut graph);

    let executor = Arc::new(new_executor(&graph));
    check_graph("mixed", &mut graph, &executor, &[random(&[3, 256], 3)]);
    assert_eq!(n_programs(&executor), 2);
}

/// Test that programs start with light operators which compute the input of a heavy one,
/// unless the CPU also needs their outputs.
#[test]
fn test_start_with_light_operators() {
    let x = float_input("x", 2);
    let weights = Expr::constant(random(&[256, 256], 1));
    let scaled = x.binary(ops::Mul {}, Expr::constant(0.5));
    let light = scaled.unary(ops::Relu {});
    let heavy = light.binary(ops::MatMul {}, weights);
    // This operator is not supported on the ANE.
    let on_cpu = light.unary(ops::Identity {});

    for (name, outputs, expected_heavy) in [
        ("only used by ANE", vec![heavy.clone()], 3),
        ("used by CPU", vec![heavy, on_cpu], 1),
    ] {
        let mut graph = Expr::make_graph([x.clone()], outputs);
        set_types(&mut graph);
        let ops = supported_ops(&graph);
        assert_eq!(ops.len(), 3, "{name}");
        let n_heavy = ops.values().filter(|op| **op == OpSupport::Heavy).count();
        assert_eq!(n_heavy, expected_heavy, "{name}");

        let executor = Arc::new(new_executor(&graph));
        check_graph(name, &mut graph, &executor, &[random(&[3, 256], 3)]);
        assert_eq!(n_programs(&executor), 1, "{name}");
    }
}

/// Test that programs are only reused if the shapes and values used to compile them are the
/// same.
#[test]
fn test_reuse_programs() {
    let x = float_input("x", 2);
    let shape = Expr::value_with_info(
        "shape",
        ValueType::Tensor(DataType::Int32),
        &[Dimension::Fixed(2)],
    );
    let output = x.binary(ops::Reshape { allow_zero: false }, shape.clone());
    let mut graph = Expr::make_graph([x, shape], [output]);
    let executor = executor_for_testing("reshape", &graph);
    graph.set_accelerator(Some(executor.clone()));

    let check = |in_shape: [usize; 2], out_shape: [i32; 2], expected_programs| {
        let x = random(&in_shape, 1234);
        let inputs = vec![
            (graph.input_ids()[0], x.view().into()),
            (graph.input_ids()[1], Tensor::from(out_shape).into()),
        ];
        let mut outputs = graph.run(inputs, graph.output_ids(), None, None).unwrap();
        let output: Tensor = outputs.remove(0).try_into().unwrap();
        assert_eq!(output.shape(), out_shape.map(|size| size as usize));
        for (actual, expected) in output.iter().zip(x.iter()) {
            assert!((actual - expected).abs() < 1e-3);
        }
        assert_eq!(n_programs(&executor), expected_programs);
    };

    check([4, 6], [3, 8], 1);
    check([4, 6], [3, 8], 1);
    // Change a value which is used to compile the program.
    check([4, 6], [2, 12], 2);
    // Change the shape of the input.
    check([6, 4], [2, 12], 3);
    check([4, 6], [3, 8], 3);

    // The least recently used programs are removed.
    for i in 1..=MAX_PROGRAMS {
        check([i, 10], [10, i as i32], (3 + i).min(MAX_PROGRAMS));
    }
}

/// Test that a graph which is split into many programs doesn't compile them every time that
/// it is run.
#[test]
fn test_many_programs() {
    let x = float_input("x", 2);
    let mut output = x.clone();
    let n_layers = 20;
    for seed in 0..n_layers {
        let weights = Expr::constant(random(&[256, 256], seed));
        // The second operator runs on the CPU.
        output = output
            .binary(ops::MatMul {}, weights)
            .unary(ops::Identity {});
    }
    let mut graph = Expr::make_graph([x], [output]);
    set_types(&mut graph);
    let executor = Arc::new(new_executor(&graph));
    graph.set_accelerator(Some(executor.clone()));

    let input = random(&[1, 256], 1);
    // Identify programs by the addresses of their inputs.
    let program_ids = || -> Vec<*mut u16> {
        let mut programs = executor.programs.programs.lock().unwrap();
        programs
            .iter_mut()
            .map(|p| p.program.input_mut(0).as_mut_ptr())
            .collect()
    };
    run(&graph, std::slice::from_ref(&input));
    let first_run = program_ids();
    assert_eq!(first_run.len(), n_layers as usize);
    run(&graph, &[input]);
    assert_eq!(program_ids(), first_run);
}

#[test]
fn test_concurrent_runs() {
    let x = float_input("x", 2);
    let output = x.binary(ops::MatMul {}, Expr::constant(random(&[256, 256], 1)));
    let mut graph = Expr::make_graph([x], [output]);
    let inputs: Vec<Tensor> = (0..4).map(|seed| random(&[8, 256], seed + 10)).collect();
    let expected: Vec<Tensor> = inputs
        .iter()
        .map(|input| run(&graph, std::slice::from_ref(input)).remove(0))
        .collect();
    let executor = new_executor(&graph);
    graph.set_accelerator(Some(Arc::new(executor)));

    std::thread::scope(|scope| {
        for (input, expected) in inputs.iter().zip(&expected) {
            let graph = &graph;
            scope.spawn(move || {
                for _ in 0..10 {
                    let output = run(graph, std::slice::from_ref(input)).remove(0);
                    expect_equal_with_tolerance(&output, expected, 0.02, 0.01).unwrap();
                }
            });
        }
    });
}

/// Test loading programs which were compiled by an earlier executor.
#[test]
fn test_cached_files() {
    let x = float_input("x", 2);
    let output = x.binary(ops::MatMul {}, Expr::constant(random(&[256, 256], 100)));
    let mut graph = Expr::make_graph([x], [output]);
    let input = random(&[8, 256], 1);

    let mut check = || {
        let executor = Arc::new(new_executor(&graph));
        check_graph(
            "cached files",
            &mut graph,
            &executor,
            std::slice::from_ref(&input),
        );
        assert_eq!(n_programs(&executor), 1);
        executor.dir.clone()
    };
    let dir = check();
    let modified = || fs::metadata(dir.join(WEIGHTS_FILE)).unwrap().modified();
    let created = modified().unwrap();
    assert_eq!(check(), dir);
    assert_eq!(modified().unwrap(), created);

    // Replace the files in the cached bundle with ones that aren't valid.
    fn corrupt_files(dir: &Path) -> usize {
        let entries = fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().path());
        entries
            .map(|path| {
                if path.is_dir() {
                    corrupt_files(&path)
                } else {
                    fs::write(&path, "invalid").unwrap();
                    1
                }
            })
            .sum()
    }
    let program_dir = fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.is_dir())
        .unwrap();
    assert!(corrupt_files(&program_dir.join(BUNDLE_DIR)) > 0);
    assert_eq!(check(), dir);
}

/// Test that the directory for a set of weights changes if the weights could be different.
#[test]
fn test_weights_key() {
    let graph = |shape: &[usize], seed| {
        let x = float_input("x", 2);
        let output = x.binary(ops::MatMul {}, Expr::constant(random(shape, seed)));
        Expr::make_graph([x], [output])
    };
    let key = |graph: &Graph, files: &[PathBuf]| {
        let op_nodes = graph.iter().filter_map(|(_, node)| node.as_operator());
        weights_key(&Weights::new(graph, op_nodes), files).unwrap()
    };
    let graph_a = graph(&[4, 6], 1);
    let graph_b = graph(&[4, 6], 2);

    // If there are no files, the key depends on the values.
    assert_eq!(key(&graph_a, &[]), key(&graph_a, &[]));
    assert_ne!(key(&graph_a, &[]), key(&graph_b, &[]));

    let dir = test_cache_dir().join("model_files");
    fs::create_dir_all(&dir).unwrap();
    let files = ["model.onnx", "model.onnx.data"].map(|name| dir.join(name));
    for path in &files {
        fs::write(path, "abc").unwrap();
    }
    let original = key(&graph_a, &files);
    assert_eq!(key(&graph_a, &files), original);
    assert_ne!(key(&graph_a, &files[..1]), original);
    // Use a different layout for the weights.
    assert_ne!(key(&graph(&[6, 4], 1), &files), original);

    // Change the modification time and size of the data file.
    let data_file = fs::File::options().write(true).open(&files[1]).unwrap();
    let modified = data_file.metadata().unwrap().modified().unwrap();
    data_file
        .set_modified(modified + Duration::from_secs(1))
        .unwrap();
    assert_ne!(key(&graph_a, &files), original);
    data_file.set_len(2).unwrap();
    data_file.set_modified(modified).unwrap();
    assert_ne!(key(&graph_a, &files), original);
    data_file.set_len(3).unwrap();
    data_file.set_modified(modified).unwrap();
    assert_eq!(key(&graph_a, &files), original);

    // If a file is missing, use the values.
    let missing = [dir.join("missing.onnx")];
    assert_eq!(key(&graph_a, &missing), key(&graph_a, &[]));
}

#[test]
fn test_is_worthwhile() {
    let weights = |shape: &[usize], value| Expr::constant(Tensor::full(shape, value));
    let cases = [
        (weights(&[256, 256], 1.), true),
        (weights(&[256, 4], 1.), false),
        // Too large for half precision
        (weights(&[256, 256], 1e5), false),
    ];
    for (weights, expected) in cases {
        let x = float_input("x", 2);
        let output = x.binary(ops::MatMul {}, weights);
        let graph = Expr::make_graph([x], [output]);
        assert_eq!(is_worthwhile(&supported_ops(&graph)), expected);
    }
}
