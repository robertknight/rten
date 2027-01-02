//! Math functions for kernels which are written using [`rten_gpu_kernel_ng`].
//!
//! Values which are used several times are assigned to variables, as expressions are otherwise written
//! in the generated code each time they are used.

// Coefficients are written as they are in their sources.
#![allow(clippy::excessive_precision)]

use std::f32::consts::{FRAC_1_SQRT_2, FRAC_2_PI, FRAC_2_SQRT_PI, FRAC_PI_2, FRAC_PI_4, LN_2, PI};

use rten_gpu_kernel_ng::{Builder, Expr};

use crate::options::{BinaryOp, UnaryOp};

type Float<'k> = Expr<'k, f32>;

/// Apply an operation to two values, which must be variables.
pub(super) fn apply_binary<'k>(
    k: Builder<'k>,
    op: BinaryOp,
    x: Float<'k>,
    y: Float<'k>,
) -> Float<'k> {
    match op {
        BinaryOp::Add => x + y,
        BinaryOp::Sub => x - y,
        BinaryOp::Mul => x * y,
        BinaryOp::Div => x / y,
        BinaryOp::Pow => power(k, x, y),
        BinaryOp::Min => x.min(y),
        BinaryOp::Max => x.max(y),
        BinaryOp::Mod => {
            let rem = k.let_unique("rem", remainder(k, x, y));
            let has_other_sign = (rem * y).less_than(0.0);
            has_other_sign.select(rem + y, rem)
        }
        BinaryOp::Fmod => remainder(k, x, y),
        BinaryOp::PRelu => x.less_than(0.0).select(x * y, x),
    }
}

/// Apply an operation to `x`, which must be a variable.
pub(super) fn apply_unary<'k>(k: Builder<'k>, op: UnaryOp<Float<'k>>, x: Float<'k>) -> Float<'k> {
    match op {
        UnaryOp::Identity => x,
        UnaryOp::Erf => erf(k, x),
        UnaryOp::Exp => x.exp(),
        UnaryOp::Gelu => {
            let scaled = k.let_unique("scaled", x * FRAC_1_SQRT_2);
            x * 0.5 * (1.0 + erf(k, scaled))
        }
        UnaryOp::ApproxGelu => {
            let y = FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * (x + 0.044715 * x * x * x);
            0.5 * x * (1.0 + y.tanh())
        }
        UnaryOp::Neg => -x,
        UnaryOp::Relu => x.max(0.0),
        UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        UnaryOp::Silu => x / (1.0 + (-x).exp()),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Abs => x.abs(),
        UnaryOp::Cos => sin_cos(k, x, 1.0),
        UnaryOp::Sin => sin_cos(k, x, 0.0),
        UnaryOp::Log => x.ln(),
        UnaryOp::Reciprocal => 1.0 / x,
        UnaryOp::Ceil => x.ceil(),
        UnaryOp::Floor => x.floor(),
        // This avoids overflow for large inputs.
        UnaryOp::Softplus => x.max(0.0) + (1.0 + (-x.abs()).exp()).ln(),
        UnaryOp::HardSwish => x * (x / 6.0 + 0.5).max(0.0).min(1.0),
        UnaryOp::Acos => {
            let (value, is_near_one) = asin_reduced(k, x.abs());
            // Outside this range, `value` is the angle from the closest end of the output's range.
            let from_end = x.less_than(0.0).select(PI - value, value);
            is_near_one.select(from_end, FRAC_PI_2 - with_sign(value, x))
        }
        UnaryOp::Acosh => {
            let y = k.let_unique("y", x - 1.0);
            let result = ln_1p(k, y + (y * (x + 1.0)).sqrt());
            // Avoid overflow for large inputs.
            x.greater_than(1e9).select(x.ln() + LN_2, result)
        }
        UnaryOp::Asin => {
            let (value, is_near_one) = asin_reduced(k, x.abs());
            let result = is_near_one.select(FRAC_PI_2 - value, value);
            with_sign(k.let_unique("result", result), x)
        }
        UnaryOp::Asinh => {
            let y = k.let_unique("y", x.abs());
            let square = k.let_unique("square", y * y);
            let result = ln_1p(k, y + square / (1.0 + (1.0 + square).sqrt()));
            // Avoid overflow for large inputs.
            let result = y.greater_than(1e9).select(y.ln() + LN_2, result);
            with_sign(k.let_unique("result", result), x)
        }
        UnaryOp::Atan => atan(k, x),
        UnaryOp::Atanh => {
            let y = k.let_unique("y", x.abs());
            let result = 0.5 * ln_1p(k, 2.0 * y / (1.0 - y));
            with_sign(k.let_unique("result", result), x)
        }
        UnaryOp::Cosh => {
            let y = k.let_unique("y", half_exp(x.abs()));
            y + 0.25 / y
        }
        UnaryOp::Round => x.round(),
        UnaryOp::Sign => (x.greater_than(0.0)).select(1.0, x.less_than(0.0).select(-1.0, x)),
        UnaryOp::Sinh => {
            let y = k.let_unique("y", half_exp(x.abs()));
            let large = with_sign(k.let_unique("large", y - 0.25 / y), x);
            // Use a series for small inputs, where the exponentials cancel.
            let square = k.let_unique("square", x * x);
            let sum = square.mul_add(2.03721912945e-4, 8.33028376239e-3);
            let small = polynomial(square, sum, &[1.66667160211e-1]);
            let small = (small * square).mul_add(x, x);
            x.abs().less_than(1.0).select(small, large)
        }
        UnaryOp::Softsign => x / (1.0 + x.abs()),
        UnaryOp::Tan => {
            let sin = sin_cos(k, x, 0.0);
            sin / sin_cos(k, x, 1.0)
        }
        UnaryOp::LeakyRelu { alpha } => x.less_than(0.0).select(x * alpha, x),
        UnaryOp::Clip { min, max } => x.max(min).min(max),
        UnaryOp::HardSigmoid { alpha, beta } => (x * alpha + beta).max(0.0).min(1.0),
        UnaryOp::Elu { alpha } => x.less_than(0.0).select(alpha * (x.exp() - 1.0), x),
        UnaryOp::Swish { alpha } => x / (1.0 + (-alpha * x).exp()),
    }
}

/// Compute `x` to the power `y`. The built-in function doesn't support negative bases.
fn power<'k>(k: Builder<'k>, x: Float<'k>, y: Float<'k>) -> Float<'k> {
    // If `y` is not an integer, there is no result for negative bases.
    let is_integer = y.floor().equals(y);
    let half_y = k.let_unique("half_y", y * 0.5);
    let is_even = half_y.floor().equals(half_y);
    let value = k.let_unique("value", is_integer.select(x.abs(), x).pow(y));
    let is_negative = x.less_than(0.0).and(is_integer);
    let value = is_negative.select(is_even.select(value, -value), value);
    // Use exact results for common exponents.
    let value = y.equals(2.0).select(x * x, value);
    y.equals(0.0).select(1.0, value)
}

/// Compute the remainder of `x / y`, with the same sign as `x`.
fn remainder<'k>(k: Builder<'k>, x: Float<'k>, y: Float<'k>) -> Float<'k> {
    let x_abs = k.let_unique("x_abs", x.abs());
    let y_abs = k.let_unique("y_abs", y.abs());
    let quotient = (x_abs / y_abs).floor();
    let rem = k.let_unique("rem", (-quotient).mul_add(y_abs, x_abs));
    // Rounding in the division can make the quotient one too large, or too small on devices where
    // division isn't correctly rounded.
    let rem = k.let_unique("rem", rem.less_than(0.0).select(rem + y_abs, rem));
    let rem = k.let_unique("rem", rem.less_than(y_abs).select(rem, rem - y_abs));
    with_sign(rem, x)
}

/// Negate `x` where `sign` is negative.
fn with_sign<'k>(x: Float<'k>, sign: Float<'k>) -> Float<'k> {
    sign.less_than(0.0).select(-x, x)
}

/// Compute `exp(x) / 2`. This avoids overflow if the result is finite.
fn half_exp(x: Float) -> Float {
    (x - LN_2).exp()
}

/// Compute `ln(1 + x)`, for `x >= 0`.
fn ln_1p<'k>(k: Builder<'k>, x: Float<'k>) -> Float<'k> {
    let x = k.let_unique("x", x);
    let sum = k.let_unique("sum", 1.0 + x);
    // Correct for the rounding of the sum, which matters if `x` is small.
    let rounded = k.let_unique("rounded", sum - 1.0);
    let log = k.let_unique("log_sum", sum.ln());
    let result = rounded.equals(0.0).select(x, log * (x / rounded));
    // The correction is not needed for large values, and is NaN for infinity.
    sum.equals(x).select(log, result)
}

/// Compute `asin(x)` if `x <= 0.5`, or `acos(x)` otherwise. `x` must not be negative.
///
/// Also returns which was computed. This is true for `acos`. Coefficients are from the Cephes
/// library.
fn asin_reduced<'k>(k: Builder<'k>, x: Float<'k>) -> (Float<'k>, Expr<'k, bool>) {
    let x = k.let_unique("x", x);
    let is_near_one = x.greater_than(0.5);
    let half_angle_square = k.let_unique("half_angle_square", 0.5 * (1.0 - x));
    let square = k.let_unique("square", is_near_one.select(half_angle_square, x * x));
    let y = k.let_unique("y", is_near_one.select(half_angle_square.sqrt(), x));
    let sum = square.mul_add(4.2163199048e-2, 2.4181311049e-2);
    let coeffs = [4.5470025998e-2, 7.4953002686e-2, 1.6666752422e-1];
    let sum = polynomial(square, sum, &coeffs);
    let result = k.let_unique("result", (sum * square).mul_add(y, y));
    let value = k.let_unique("value", is_near_one.select(result + result, result));
    (value, is_near_one)
}

/// Compute the arctangent. Coefficients are from the Cephes library.
fn atan<'k>(k: Builder<'k>, x: Float<'k>) -> Float<'k> {
    // Reduce the range using identities for the tangents of sums of angles.
    let x_abs = k.let_unique("x_abs", x.abs());
    let is_large = x_abs.greater_than(2.414213562373095);
    let is_medium = x_abs.greater_than(0.4142135623730950);
    let medium = (x_abs - 1.0) / (x_abs + 1.0);
    let y = is_large.select(-1.0 / x_abs, is_medium.select(medium, x_abs));
    let y = k.let_unique("y", y);
    let offset = is_large.select(FRAC_PI_2, is_medium.select(FRAC_PI_4, 0.0));

    let square = k.let_unique("square", y * y);
    let sum = square.mul_add(8.05374449538e-2, -1.38776856032e-1);
    let sum = polynomial(square, sum, &[1.99777106478e-1, -3.33329491539e-1]);
    let result = offset + (sum * square).mul_add(y, y);
    with_sign(k.let_unique("result", result), x)
}

/// Evaluate a polynomial, given its coefficients from the highest power to the lowest.
fn polynomial<'k>(x: Float<'k>, first: Float<'k>, rest: &[f32]) -> Float<'k> {
    rest.iter().fold(first, |sum, coeff| sum.mul_add(x, *coeff))
}

/// Compute the error function of a variable.
///
/// Based on <https://stackoverflow.com/a/35148199>. Error is less than 1 ULP.
fn erf<'k>(k: Builder<'k>, x: Float<'k>) -> Float<'k> {
    let x_abs = k.let_unique("x_abs", x.abs());
    let square = k.let_unique("square", x * x);

    let high = x_abs.mul_add(-1.72853470e-5, 3.83197126e-4);
    let low = x_abs.mul_add(-3.88396438e-3, 2.42546219e-2);
    let y = high.mul_add(square, low);
    let y = polynomial(x_abs, y, &[-1.06777877e-1, -6.34846687e-1, -1.28717512e-1]);
    let y = k.let_unique("y", 1.0 - y.mul_add(x_abs, -x_abs).exp());
    let large = x.less_than(0.0).select(-y, y);

    let y = square.mul_add(-5.96761703e-4, 4.99119423e-3);
    let coeffs = [-2.67681349e-2, 1.12819925e-1, -3.76125336e-1, 1.28379166e-1];
    let small = polynomial(square, y, &coeffs).mul_add(x, x);

    x_abs.greater_than(0.927734375).select(large, small)
}

/// Compute `sin(x + quadrant * pi / 2)`.
///
/// This is used instead of built-in functions so that the error is the same for all GPUs. It must
/// be small for rotary position embeddings.
fn sin_cos<'k>(k: Builder<'k>, x: Float<'k>, quadrant: f32) -> Float<'k> {
    // Subtract a multiple of `pi / 2`. This is split into parts with few enough bits that the
    // larger products are exact for `|x| < 8192`, even if `mul_add` rounds the product.
    let n = k.let_unique("n", (x * FRAC_2_PI).round());
    let r = n.mul_add(-1.5703125, x);
    let r = n.mul_add(-4.837512969970703125e-4, r);
    let r = k.let_unique("r", n.mul_add(-7.54978995489188216e-8, r));
    let square = k.let_unique("square", r * r);

    let sin = square.mul_add(2.86567956e-6, -1.98559923e-4);
    let sin = polynomial(square, sin, &[8.33338592e-3, -1.66666672e-1]);
    let sin = sin.mul_add(square * r, r);

    let cos = square.mul_add(2.44677067e-5, -1.38877297e-3);
    let cos = polynomial(square, cos, &[4.16666567e-2, -0.5, 1.0]);

    let sum = k.let_unique("sum", n + quadrant);
    let quadrant = k.let_unique("quadrant", sum - 4.0 * (sum * 0.25).floor());
    let half_quadrant = k.let_unique("half_quadrant", quadrant * 0.5);
    let is_even = half_quadrant.floor().equals(half_quadrant);
    let value = k.let_unique("value", is_even.select(sin, cos));
    quadrant.less_than(2.0).select(value, -value)
}
