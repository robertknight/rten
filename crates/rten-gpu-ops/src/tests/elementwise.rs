//! Tests for operations on each element, or on pairs of elements.

use rten_gpu::{DataType, GpuError};

use super::{device, eval, eval_with_type, for_each_parallel, pairs, values};
use crate::{BinaryOp, CompareOp, LogicalOp, UnaryOp};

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

/// Test selecting elements when none of the dimensions can be merged.
#[test]
fn test_select_many_dims() {
    let device = device();
    let shape = [2, 3, 2, 3, 2, 3];
    let len: usize = shape.iter().product();
    let (a_data, b_data) = (values(len, 1), values(len, 2));
    let a = device.tensor(&a_data, &shape).unwrap();
    // Reverse the order of the dimensions.
    let b_shape = [3, 2, 3, 2, 3, 2];
    let b = device.tensor(&b_data, &b_shape).unwrap();
    let b = b.permute(&[5, 4, 3, 2, 1, 0]).unwrap();
    // The condition is broadcast in every second dimension.
    let cond_data = [1i32, 0, 0, 1, 0, 1, 1, 1];
    let cond = device.tensor(&cond_data, &[2, 1, 2, 1, 2, 1]).unwrap();

    let result = eval(device, |enc| enc.select(&cond, &a, &b)).unwrap();

    let expected: Vec<f32> = (0..len)
        .map(|i| {
            let mut position = [0; 6];
            let mut rest = i;
            for dim in (0..6).rev() {
                position[dim] = rest % shape[dim];
                rest /= shape[dim];
            }
            let [u, v, w, z, y, x] = position;
            if cond_data[u * 4 + w * 2 + y] != 0 {
                a_data[i]
            } else {
                b_data[((((x * 2 + y) * 3 + z) * 2 + w) * 3 + v) * 2 + u]
            }
        })
        .collect();
    assert_eq!(result, expected);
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
