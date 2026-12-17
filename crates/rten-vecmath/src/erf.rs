//! Error function ("erf") and closely related operations.

#![allow(clippy::excessive_precision)]

use std::f32::consts::SQRT_2;

use rten_simd::ops::{BitOps, FloatOps, NumOps};
use rten_simd::{Isa, SimdUnaryOp};

use crate::exp::{ReducedRangeExp, Sigmoid};

/// Vectorized error function (erf).
///
/// The implementation uses an approximation from Abramowitz and Stegun,
/// see <https://en.wikipedia.org/wiki/Error_function#Approximation_with_elementary_functions>.
///
/// This has a maximum absolute error of 6.631017e-7 when comparing to
/// `libm::erff` as a source of truth.
#[derive(Default)]
pub struct Erf {}

impl SimdUnaryOp<f32> for Erf {
    #[inline(always)]
    fn eval<I: Isa>(&self, isa: I, x: I::F32) -> I::F32 {
        let ops = isa.f32();

        let neg_mask = ops.lt(x, ops.zero());

        let x = ops.abs(x);

        let p = ops.splat(0.3275911);

        // Coefficients for polynomial approximation.
        let a0 = ops.splat(0.254829592);
        let a1 = ops.splat(-0.284496736);
        let a2 = ops.splat(1.421413741);
        let a3 = ops.splat(-1.453152027);
        let a4 = ops.splat(1.061405429);

        // t = 1. / (1. + p * x);
        let t = ops.reciprocal(ops.mul_add(x, p, ops.one()));
        let at = ops.poly_eval(t, &[a0, a1, a2, a3, a4]);

        // exp_mx2 = e^(-x^2). `-(x^2)` is always <= 0, so we can use
        // reduced-range exp.
        let x_m2 = ops.neg(ops.mul(x, x));
        let exp_mx2 = ReducedRangeExp::apply(isa, x_m2);

        // y = 1. - at * exp_mx2;
        let y = ops.sub(ops.one(), ops.mul(at, exp_mx2));

        // Approximation is valid only for x >= 0. For negative values approximation
        // can be computed as -erf(-x).
        ops.select(ops.neg(y), y, neg_mask)
    }
}

const SQRT_2_RCP: f32 = 1.0 / SQRT_2;

/// Computes the [GELU](https://onnx.ai/onnx/operators/onnx__Gelu.html)
/// function.
pub struct Gelu {}

impl SimdUnaryOp<f32> for Gelu {
    #[inline(always)]
    fn eval<I: Isa>(&self, isa: I, x: I::F32) -> I::F32 {
        let ops = isa.f32();

        let half_x = ops.mul(x, ops.splat(0.5));
        let sqrt_2_rcp = ops.splat(SQRT_2_RCP);
        let y = ops.mul(x, sqrt_2_rcp);
        let y = ops.add(Erf::apply(isa, y), ops.splat(1.0));
        ops.mul(half_x, y)
    }
}

// sqrt(2 / pi)
const SQRT_2_PI: f32 = 0.7978845608028654;

/// Approximate Gelu function.
///
/// See <https://onnx.ai/onnx/operators/onnx__Gelu.html>.
pub struct ApproxGelu {}

impl SimdUnaryOp<f32> for ApproxGelu {
    #[inline(always)]
    fn eval<I: Isa>(&self, isa: I, x: I::F32) -> I::F32 {
        let ops = isa.f32();

        // 0.5 * x * (1 + tanh(y)), where y = sqrt(2/pi) * (x + 0.044715 * x^3).
        //
        // Compute this using the identity `0.5 * (1 + tanh(y)) = sigmoid(2y)`,
        // which is cheaper than evaluating tanh.
        let x_cubed = ops.mul(ops.mul(x, x), x);
        let y = ops.mul_add(x_cubed, ops.splat(0.044715), x);
        let two_y = ops.mul(y, ops.splat(2. * SQRT_2_PI));
        ops.mul(x, Sigmoid::apply(isa, two_y))
    }
}

#[cfg(test)]
mod tests {
    use rten_simd::SimdUnaryOp;

    use super::{ApproxGelu, Erf, Gelu};
    use crate::testing::{AllF32s, Tolerance, UnaryOpTester, arange, benchmark_op};

    fn reference_gelu(x: f32) -> f32 {
        0.5 * x * (1. + libm::erff(x / (2.0f32).sqrt()))
    }

    fn reference_approx_gelu(x: f32) -> f32 {
        let x_cubed = x * x * x;
        let approx_erf = ((2.0f32 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x_cubed)).tanh();
        0.5 * x * (1. + approx_erf)
    }

    // Maximum difference between our erf function and `libm::erf` found
    // through an exhaustive test.
    //
    // We use a max-difference test rather than comparing ULPs because the ULP
    // difference is large when the input is near zero, but the absolute
    // difference is still small enough to be acceptable for the practical uses
    // this library is most concerned with.
    const MAX_EXPECTED_DIFF: f32 = 6.631017e-7;

    #[test]
    fn test_erf() {
        let test = UnaryOpTester {
            reference: libm::erff,
            simd: Erf {},
            // This range is sufficient to cover the regions where the function
            // is not saturated and where it is saturated at +/- 1.
            range: arange(-6., 6., 0.001),
            tolerance: Tolerance::Absolute(MAX_EXPECTED_DIFF),
        };
        test.run();
    }

    #[test]
    #[ignore] // Ignored by default due to long runtime
    fn test_erf_exhaustive() {
        let test = UnaryOpTester {
            reference: libm::erff,
            simd: Erf {},
            range: AllF32s::new(),
            tolerance: Tolerance::Absolute(MAX_EXPECTED_DIFF),
        };
        test.run_with_progress();
    }

    #[test]
    fn test_gelu() {
        let test = UnaryOpTester {
            reference: reference_gelu,
            simd: Gelu {},
            range: arange(-6., 6., 0.001),
            tolerance: Tolerance::Absolute(MAX_EXPECTED_DIFF),
        };
        test.run();
    }

    #[test]
    fn test_approx_gelu() {
        let test = UnaryOpTester {
            reference: reference_approx_gelu,
            simd: ApproxGelu {},
            range: arange(-6., 6., 0.001),
            tolerance: Tolerance::Absolute(5e-7),
        };
        test.run();
    }

    #[test]
    #[ignore]
    fn bench_approx_gelu() {
        benchmark_op(
            -6.,
            6.,
            |xs, ys| {
                xs.iter()
                    .zip(ys.iter_mut())
                    .for_each(|(x, y)| *y = reference_approx_gelu(*x))
            },
            |xs, ys| {
                ApproxGelu {}.map(xs, ys);
            },
        );
    }

    #[test]
    #[ignore]
    fn bench_erf() {
        benchmark_op(
            -0.5,
            0.5,
            |xs, ys| {
                xs.iter()
                    .zip(ys.iter_mut())
                    .for_each(|(x, y)| *y = libm::erff(*x))
            },
            |xs, ys| {
                Erf {}.map(xs, ys);
            },
        );
    }
}
