//! Inputs, parameters and math functions for kernels which are still written using
//! [`rten_gpu_kernel`]. The functions are copies of those in [`math`](super::math).

// Coefficients are written as they are in their sources.
#![allow(clippy::excessive_precision)]

use rten_gpu_kernel::{Param, Recorder, Uniform, Varying, inputs, params};

use crate::options::{N_ARGS, UnaryOp};
use crate::shape::MAX_DIMS;

inputs! {
    /// Input of kernels which have one.
    pub(crate) struct UnaryInputs<T> {
        pub a: T,
    }

    /// Inputs of kernels which combine pairs of elements.
    pub(crate) struct BinaryInputs<T> {
        pub a: T,
        pub b: T,
    }
}

params! {
    /// Shapes and strides are innermost first. Shapes are padded at the end with ones.
    pub(crate) struct BinaryParams {
        pub shape: [u32; MAX_DIMS],
        pub out_strides: [u32; MAX_DIMS],
        pub a_strides: [u32; MAX_DIMS],
        pub b_strides: [u32; MAX_DIMS],
    }
}

type Floats<'r> = Varying<'r, f32>;

/// Return a unary operation with arguments that are loaded from a kernel's parameters.
pub(super) fn load_args<'r>(
    r: &'r Recorder,
    op: UnaryOp<()>,
    args: [Param<f32>; N_ARGS],
) -> UnaryOp<Uniform<'r, f32>> {
    op.with_args(args.map(|arg| r.param(arg)))
}

/// Apply an operation to each element of `x`.
pub(super) fn apply_unary<'r>(op: UnaryOp<Uniform<'r, f32>>, x: Floats<'r>) -> Floats<'r> {
    use std::f32::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, FRAC_PI_2, LN_2, PI};

    match op {
        UnaryOp::Identity => x,
        UnaryOp::Erf => erf(x),
        UnaryOp::Exp => x.exp(),
        UnaryOp::Gelu => x * 0.5 * (1.0 + erf(x * FRAC_1_SQRT_2)),
        UnaryOp::ApproxGelu => {
            let y = FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * (x + 0.044715 * x * x * x);
            0.5 * x * (1.0 + y.tanh())
        }
        UnaryOp::Neg => -x,
        UnaryOp::Relu => x.max(0.0),
        UnaryOp::Sigmoid => sigmoid(x),
        UnaryOp::Silu => x / (1.0 + (-x).exp()),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Abs => x.abs(),
        UnaryOp::Cos => sin_cos(x, 1.0),
        UnaryOp::Sin => sin_cos(x, 0.0),
        UnaryOp::Log => x.ln(),
        UnaryOp::Reciprocal => 1.0 / x,
        UnaryOp::Ceil => x.ceil(),
        UnaryOp::Floor => x.floor(),
        // This avoids overflow for large inputs.
        UnaryOp::Softplus => x.max(0.0) + (1.0 + (-x.abs()).exp()).ln(),
        UnaryOp::HardSwish => x * (x / 6.0 + 0.5).max(0.0).min(1.0),
        UnaryOp::Acos => {
            let (value, is_near_one) = asin_reduced(x.abs());
            // Outside this range, `value` is the angle from the closest end of the output's range.
            let from_end = x.lt(0.0).select(PI - value, value);
            is_near_one.select(from_end, FRAC_PI_2 - with_sign(value, x))
        }
        UnaryOp::Acosh => {
            let y = x - 1.0;
            let result = ln_1p(y + (y * (x + 1.0)).sqrt());
            // Avoid overflow for large inputs.
            x.gt(1e9).select(x.ln() + LN_2, result)
        }
        UnaryOp::Asin => {
            let (value, is_near_one) = asin_reduced(x.abs());
            with_sign(is_near_one.select(FRAC_PI_2 - value, value), x)
        }
        UnaryOp::Asinh => {
            let y = x.abs();
            let square = y * y;
            let result = ln_1p(y + square / (1.0 + (1.0 + square).sqrt()));
            // Avoid overflow for large inputs.
            with_sign(y.gt(1e9).select(y.ln() + LN_2, result), x)
        }
        UnaryOp::Atan => atan(x),
        UnaryOp::Atanh => {
            let y = x.abs();
            with_sign(0.5 * ln_1p(2.0 * y / (1.0 - y)), x)
        }
        UnaryOp::Cosh => {
            let y = half_exp(x.abs());
            y + 0.25 / y
        }
        UnaryOp::Round => x.round(),
        UnaryOp::Sign => x.gt(0.0).select(1.0, x.lt(0.0).select(-1.0, x)),
        UnaryOp::Sinh => {
            let y = half_exp(x.abs());
            let large = with_sign(y - 0.25 / y, x);
            // Use a series for small inputs, where the exponentials cancel.
            let square = x * x;
            let sum = square.mul_add(2.03721912945e-4, 8.33028376239e-3);
            let coeffs = [1.66667160211e-1];
            let small = polynomial(square, sum, &coeffs);
            let small = (small * square).mul_add(x, x);
            x.abs().lt(1.0).select(small, large)
        }
        UnaryOp::Softsign => x / (1.0 + x.abs()),
        UnaryOp::Tan => sin_cos(x, 0.0) / sin_cos(x, 1.0),
        UnaryOp::LeakyRelu { alpha } => x.lt(0.0).select(x * alpha, x),
        UnaryOp::Clip { min, max } => x.max(min).min(max),
        UnaryOp::HardSigmoid { alpha, beta } => (x * alpha + beta).max(0.0).min(1.0),
        UnaryOp::Elu { alpha } => x.lt(0.0).select(alpha * (x.exp() - 1.0), x),
        UnaryOp::Swish { alpha } => x / (1.0 + (-alpha * x).exp()),
    }
}

pub(super) fn sigmoid(x: Floats) -> Floats {
    1.0 / (1.0 + (-x).exp())
}

/// Negate `x` where `sign` is negative.
fn with_sign<'r>(x: Floats<'r>, sign: Floats<'r>) -> Floats<'r> {
    sign.lt(0.0).select(-x, x)
}

/// Compute `exp(x) / 2`. This avoids overflow if the result is finite.
fn half_exp(x: Floats) -> Floats {
    (x - std::f32::consts::LN_2).exp()
}

/// Compute `ln(1 + x)`, for `x >= 0`.
fn ln_1p(x: Floats) -> Floats {
    let sum = 1.0 + x;
    // Correct for the rounding of the sum, which matters if `x` is small.
    let rounded = sum - 1.0;
    let result = rounded.eq(0.0).select(x, sum.ln() * (x / rounded));
    // The correction is not needed for large values, and is NaN for infinity.
    sum.eq(x).select(sum.ln(), result)
}

/// Compute `asin(x)` if `x <= 0.5`, or `acos(x)` otherwise. `x` must not be negative.
///
/// Also returns which was computed. This is true for `acos`. Coefficients are from the Cephes
/// library.
fn asin_reduced(x: Floats) -> (Floats, Varying<bool>) {
    let is_near_one = x.gt(0.5);
    let half_angle_square = 0.5 * (1.0 - x);
    let square = is_near_one.select(half_angle_square, x * x);
    let y = is_near_one.select(half_angle_square.sqrt(), x);
    let sum = square.mul_add(4.2163199048e-2, 2.4181311049e-2);
    let sum = polynomial(
        square,
        sum,
        &[4.5470025998e-2, 7.4953002686e-2, 1.6666752422e-1],
    );
    let result = (sum * square).mul_add(y, y);
    (is_near_one.select(result + result, result), is_near_one)
}

/// Compute the arctangent. Coefficients are from the Cephes library.
fn atan(x: Floats) -> Floats {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

    // Reduce the range using identities for the tangents of sums of angles.
    let x_abs = x.abs();
    let is_large = x_abs.gt(2.414213562373095);
    let is_medium = x_abs.gt(0.4142135623730950);
    let medium = (x_abs - 1.0) / (x_abs + 1.0);
    let y = is_large.select(-1.0 / x_abs, is_medium.select(medium, x_abs));
    let offset = is_large.select(FRAC_PI_2, is_medium.select::<f32>(FRAC_PI_4, 0.0));

    let square = y * y;
    let sum = square.mul_add(8.05374449538e-2, -1.38776856032e-1);
    let sum = polynomial(square, sum, &[1.99777106478e-1, -3.33329491539e-1]);
    with_sign(offset + (sum * square).mul_add(y, y), x)
}

/// Evaluate a polynomial, given its coefficients from the highest power to the lowest.
fn polynomial<'r>(x: Floats<'r>, first: Floats<'r>, rest: &[f32]) -> Floats<'r> {
    rest.iter().fold(first, |sum, coeff| sum.mul_add(x, *coeff))
}

/// Compute the error function.
///
/// Based on <https://stackoverflow.com/a/35148199>. Error is less than 1 ULP.
fn erf(x: Floats) -> Floats {
    let x_abs = x.abs();
    let square = x * x;

    let high = x_abs.mul_add(-1.72853470e-5, 3.83197126e-4);
    let low = x_abs.mul_add(-3.88396438e-3, 2.42546219e-2);
    let y = high.mul_add(square, low);
    let y = polynomial(x_abs, y, &[-1.06777877e-1, -6.34846687e-1, -1.28717512e-1]);
    let y = 1.0 - y.mul_add(x_abs, -x_abs).exp();
    let large = x.lt(0.0).select(-y, y);

    let y = square.mul_add(-5.96761703e-4, 4.99119423e-3);
    let coeffs = [-2.67681349e-2, 1.12819925e-1, -3.76125336e-1, 1.28379166e-1];
    let small = polynomial(square, y, &coeffs).mul_add(x, x);

    x_abs.gt(0.927734375).select(large, small)
}

/// Compute `sin(x + quadrant * pi / 2)`.
///
/// This is used instead of built-in functions so that the error is the same for all GPUs. It must
/// be small for rotary position embeddings.
fn sin_cos(x: Floats, quadrant: f32) -> Floats {
    // Subtract a multiple of `pi / 2`. This is split into parts with few enough bits that the
    // larger products are exact for `|x| < 8192`, even if `mul_add` rounds the product.
    let n = (x * std::f32::consts::FRAC_2_PI).round();
    let r = n.mul_add(-1.5703125, x);
    let r = n.mul_add(-4.837512969970703125e-4, r);
    let r = n.mul_add(-7.54978995489188216e-8, r);
    let square = r * r;

    let sin = square.mul_add(2.86567956e-6, -1.98559923e-4);
    let sin = polynomial(square, sin, &[8.33338592e-3, -1.66666672e-1]);
    let sin = sin.mul_add(square * r, r);

    let cos = square.mul_add(2.44677067e-5, -1.38877297e-3);
    let cos = polynomial(square, cos, &[4.16666567e-2, -0.5, 1.0]);

    let sum = n + quadrant;
    let quadrant = sum - 4.0 * (sum * 0.25).floor();
    let is_even = (quadrant * 0.5).floor().eq(quadrant * 0.5);
    let value = is_even.select(sin, cos);
    quadrant.lt(2.0).select(value, -value)
}
