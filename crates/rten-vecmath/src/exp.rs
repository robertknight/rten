//! Vectorized version of the exponential and closely related functions.

#![allow(clippy::excessive_precision)]

use rten_simd::ops::{BitOps, FloatOps, IntOps, NumOps};
use rten_simd::{Isa, Simd, SimdUnaryOp};

use crate::log::ln_1p_finite;

const INV_LOG2: f32 = std::f32::consts::LOG2_E; // aka. 1 / ln2
const ROUNDING_MAGIC: f32 = 12582912.; // 0x3 << 22

// `log(2)` split into large and small parts for Cody-Waite range reduction.
const LOG2_HI: f32 = -6.93145752e-1;
const LOG2_LO: f32 = -1.42860677e-6;

// Coefficients of the polynomial used to approximate `exp(r)` in
// `[-ln2/2, ln2/2]`.
//
// These come from Norbert Juffa's `my_expf` (see link below). They are
// a minimax approximation, generated using the Remez algorithm and then
// fine-tuned by a brute-force search over the f32 coefficients which minimized
// the error of the complete function, including the reconstruction step.
//
// The first two coefficients are exactly 1, so the polynomial is evaluated as
// `1 + r + r^2 * q(r)` where `q` uses the remaining coefficients.
const EXP_POLY_2: f32 = 4.99999851e-1; // 0x1.fffff6p-2
const EXP_POLY_3: f32 = 1.66664720e-1; // 0x1.555450p-3
const EXP_POLY_4: f32 = 4.16695364e-2; // 0x1.555b5ap-5
const EXP_POLY_5: f32 = 8.37312452e-3; // 0x1.125edcp-7
const EXP_POLY_6: f32 = 1.37805939e-3; // 0x1.694000p-10

/// Vectorized exponential function.
///
/// This has a maximum error of 1 ULP compared to `f32::exp` in the Rust standard
/// library.
#[derive(Default)]
pub struct Exp {}

// Implementation based on work by Norbert Juffa in
// https://forums.developer.nvidia.com/t/a-more-accurate-performance-competitive-implementation-of-expf/47528.
//
// See also
// https://justinwillmert.com/articles/2020/numerically-computing-the-exponential-function-with-polynomial-approximations/.
//
// Method outline:
//
//  1. Use the identity `exp(a + b) = exp(a) * exp(b)` to reduce the range for
//     which a polynomial approximation needs to be valid:
//
//     ```text
//        exp(x) = exp(ln2 * k) * exp(r);
//               = 2**k * exp(r)
//     ```
//
//     Such that `k` is an integer and `|r| <= 1/2 ln 2`.
//
//     ```text
//             k = rintf(x / ln2)
//             r = x - k * ln 2
//     ```
//
//  2. Compute `exp(r)` using a polynomial approximation.
//
//  3. Compute result as `exp(x) = exp(r) * 2**k`. The reconstruction is split
//     into multiple steps to extend the domain.
impl SimdUnaryOp<f32> for Exp {
    #[inline(always)]
    fn eval<I: Isa>(&self, isa: I, x: I::F32) -> I::F32 {
        let ops = isa.f32();
        let int_ops = isa.i32();

        // Clamp inputs to `[-EXP_CLAMP, EXP_CLAMP]`. At the lower bound the
        // result underflows to zero and at the upper bound it overflows to
        // infinity.
        //
        // `x` is the second operand so that NaN inputs propagate.
        let x = ops.max(ops.splat(-EXP_CLAMP), x);
        let x = ops.min(ops.splat(EXP_CLAMP), x);

        // Compute `k = round(x / ln2), r = x - k * ln2`.
        //
        // After adding `ROUNDING_MAGIC`, the low mantissa bits of `j_magic`
        // hold `k`.
        let rounding_magic = ops.splat(ROUNDING_MAGIC);
        let j_magic = ops.mul_add(x, ops.splat(INV_LOG2), rounding_magic);
        let j = ops.sub(j_magic, rounding_magic);
        let r = ops.mul_add(j, ops.splat(LOG2_HI), x);
        let r = ops.mul_add(j, ops.splat(LOG2_LO), r);

        // Shift `k` into the exponent field. The bits of `ROUNDING_MAGIC` are
        // shifted out.
        let j_bits: I::I32 = j_magic.reinterpret_cast();
        let k_exp = int_ops.shift_left::<23>(j_bits);

        // Approximate `exp(r) = 1 + r + r^2 * q(r)` on interval
        // [-ln2 / 2, +ln2 / 2].
        let mut q = ops.splat(EXP_POLY_6);
        q = ops.mul_add(q, r, ops.splat(EXP_POLY_5));
        q = ops.mul_add(q, r, ops.splat(EXP_POLY_4));
        q = ops.mul_add(q, r, ops.splat(EXP_POLY_3));
        q = ops.mul_add(q, r, ops.splat(EXP_POLY_2));
        let s = ops.mul_add(ops.mul(r, r), q, r);

        // Reconstruct `exp(x) = 2**k * (1 + s)`.
        //
        // `2**k` is split into two factors so that each is a normal number
        // for the full range of `k`:
        //
        //   When k > 0:  exp2(127) * exp2(k - 127)
        //   When k <= 0: exp2(-123) * exp2(k + 123)
        //
        // Where 127 is the exponent bias for f32.
        let x7f = int_ops.splat(0x7f000000);
        #[allow(overflowing_literals)]
        let x83 = int_ops.splat(0x83000000);
        let ia = int_ops.select(int_ops.zero(), x83, int_ops.gt(k_exp, int_ops.zero()));
        let scale_a: I::F32 = int_ops.add(ia, x7f).reinterpret_cast();
        let scale_b: I::F32 = int_ops.sub(k_exp, ia).reinterpret_cast();
        ops.mul(ops.mul_add(s, scale_a, scale_a), scale_b)
    }
}

/// Lower bound that [`ReducedRangeExp`] clamps inputs to.
///
/// This is chosen such that `round(x / ln2) = -127`, which makes the result
/// zero (see `ReducedRangeExp::eval`). Inputs below `-126.5 * ln2` also round
/// to this value of `k`, so they return zero too.
const EXP_LOWER_CLAMP: f32 = -127. * std::f32::consts::LN_2; // ~-88.03

/// Magnitude that [`Exp`] clamps inputs to.
///
/// `exp(-104)` rounds to zero and `exp(104)` overflows to infinity.
const EXP_CLAMP: f32 = 104.;

/// `ROUNDING_MAGIC` plus the f32 exponent bias. See `ReducedRangeExp::eval`.
const ROUNDING_MAGIC_BIASED: f32 = ROUNDING_MAGIC + 127.;

/// A simplified and faster version of [`Exp`] with a reduced domain and range.
///
/// 1. The input value must be <= 0
/// 2. The lower cutoff for which `exp(x)` returns 0 is higher (~-87.68 instead of ~-104).
#[derive(Default)]
pub struct ReducedRangeExp {}

impl SimdUnaryOp<f32> for ReducedRangeExp {
    #[inline(always)]
    fn eval<I: Isa>(&self, isa: I, x: I::F32) -> I::F32 {
        let ops = isa.f32();
        let int_ops = isa.i32();

        // Clamp inputs so that `k = round(x / ln2) >= -127`. At `k = -127` the
        // scale factor `2**k` computed below has a biased exponent of zero and
        // is 0.0, so the result is zero.
        //
        // `x` is the second operand so that NaN inputs propagate.
        let x = ops.max(ops.splat(EXP_LOWER_CLAMP), x);

        // Compute `k = round(x / ln2), r = x - k * ln2`.
        //
        // Since x <= 0, also k <= 0. After adding `ROUNDING_MAGIC_BIASED`, the
        // low mantissa bits of `j_magic` hold `k + 127` (the biased exponent
        // of `2**k`).
        let rounding_magic = ops.splat(ROUNDING_MAGIC_BIASED);
        let j_magic = ops.mul_add(x, ops.splat(INV_LOG2), rounding_magic);
        let j = ops.sub(j_magic, rounding_magic);
        let r = ops.mul_add(j, ops.splat(LOG2_HI), x);
        let r = ops.mul_add(j, ops.splat(LOG2_LO), r);

        // Shift `k + 127` into the exponent field to get `2**k`. The bits of
        // `ROUNDING_MAGIC` are shifted out.
        let j_bits: I::I32 = j_magic.reinterpret_cast();
        let scale: I::F32 = int_ops.shift_left::<23>(j_bits).reinterpret_cast();

        // Approximate `exp(r) = 1 + r + r^2 * q(r)` on interval
        // [-ln2 / 2, +ln2 / 2].
        let mut q = ops.splat(EXP_POLY_6);
        q = ops.mul_add(q, r, ops.splat(EXP_POLY_5));
        q = ops.mul_add(q, r, ops.splat(EXP_POLY_4));
        q = ops.mul_add(q, r, ops.splat(EXP_POLY_3));
        q = ops.mul_add(q, r, ops.splat(EXP_POLY_2));
        let s = ops.mul_add(ops.mul(r, r), q, r);

        // Reconstruct `exp(x) = 2**k * (1 + s)`.
        ops.mul_add(s, scale, scale)
    }
}

/// Computes the [sigmoid function][sigmoid], aka. the standard logistic function, `1. /
/// (1. + (-x).exp())`.
///
/// This has a maximum error of 4 ULPs compared to a reference implementation
/// using `1. / (1. + (-x).exp())`. Results that would be subnormal may be
/// flushed to zero.
///
/// [sigmoid]: https://en.wikipedia.org/wiki/Logistic_function#Mathematical_properties
#[derive(Default)]
pub struct Sigmoid {}

impl SimdUnaryOp<f32> for Sigmoid {
    #[inline(always)]
    fn eval<I: Isa>(&self, isa: I, x: I::F32) -> I::F32 {
        let ops = isa.f32();

        // Evaluate the sigmoid via `e = exp(-|x|)` so the exponent is never
        // positive and the cheaper reduced-range exp can be used:
        //
        //   sigmoid(x) = 1 / (1 + e)  when x >= 0
        //   sigmoid(x) = e / (1 + e)  when x < 0
        let e = ReducedRangeExp::apply(isa, ops.neg(ops.abs(x)));
        let numer = ops.select(ops.one(), e, ops.ge(x, ops.zero()));
        ops.div(numer, ops.add(ops.one(), e))
    }
}

/// Vectorized Sigmoid Linear Unit (SiLU) function.
///
/// This computes `x * sigmoid(x)` for all lanes in `x`.
pub struct Silu {}

impl SimdUnaryOp<f32> for Silu {
    #[inline(always)]
    fn eval<I: Isa>(&self, isa: I, x: I::F32) -> I::F32 {
        let ops = isa.f32();
        ops.mul(x, Sigmoid::apply(isa, x))
    }
}

/// Vectorized Swish function.
///
/// This computes `x * sigmoid(alpha * x)` for each element.
pub struct Swish {
    pub alpha: f32,
}

impl SimdUnaryOp<f32> for Swish {
    #[inline(always)]
    fn eval<I: Isa>(&self, isa: I, x: I::F32) -> I::F32 {
        let ops = isa.f32();

        let alpha = ops.splat(self.alpha);
        ops.mul(x, Sigmoid::apply(isa, ops.mul(x, alpha)))
    }
}

/// Computes the Exponential Linear Unit function.
///
/// Computes `if x >= 0 { x } else { alpha * (exp(x) - 1) }`.
pub struct Elu {
    pub alpha: f32,
}

impl SimdUnaryOp<f32> for Elu {
    #[inline(always)]
    fn eval<I: Isa>(&self, isa: I, x: I::F32) -> I::F32 {
        // The ONNX spec and the original paper [1] define Elu in slightly
        // different, but equivalent ways:
        //
        // Original: `f(x) = x if x > 0 else alpha * (exp(x) - 1)`
        // ONNX: `f(x) = x if x >= 0 else alpha * (exp(x) - 1)`
        //
        // [1] https://arxiv.org/pdf/1511.07289

        let ops = isa.f32();
        let x_pos = ops.ge(x, ops.zero());
        let x_exp = ops.mul(
            ops.splat(self.alpha),
            ops.sub(Exp::apply(isa, x), ops.splat(1.)),
        );
        ops.select(x, x_exp, x_pos)
    }
}

/// Computes the softplus function, `ln(1 + exp(x))`.
///
/// This has a maximum error of 3 ULPs compared to a reference implementation
/// using `x.max(0.) + (-x.abs()).exp().ln_1p()`.
pub struct Softplus {}

impl SimdUnaryOp<f32> for Softplus {
    #[inline(always)]
    fn eval<I: Isa>(&self, isa: I, x: I::F32) -> I::F32 {
        let ops = isa.f32();

        // Evaluating `ln(1 + exp(x))` directly overflows for `x` above ~88.
        // Instead use the equivalent `max(x, 0) + ln(1 + exp(-|x|))`, where the
        // argument of the logarithm is always in `(0, 1]`.
        let exp_neg_abs_x = Exp::apply(isa, ops.neg(ops.abs(x)));
        ops.add(ops.max(x, ops.zero()), ln_1p_finite(isa, exp_neg_abs_x))
    }
}

#[cfg(test)]
mod tests {
    use rten_simd::SimdUnaryOp;

    use super::ReducedRangeExp;
    use crate::testing::{AllF32s, Tolerance, UnaryOpTester, arange, benchmark_op};
    use crate::{Elu, Exp, Sigmoid, Silu, Softplus, Swish};

    // Maximum error of `Exp` compared to Rust standard library implementation.
    const MAX_EXP_ERROR_ULPS: f32 = 1.0;

    // Maximum error of `Sigmoid` compared to reference implementation below.
    const MAX_SIGMOID_ERROR_ULPS: f32 = 4.0;

    // Maximum error of `Softplus` compared to reference implementation below.
    const MAX_SOFTPLUS_ERROR_ULPS: f32 = 3.0;

    fn reference_elu(x: f32, alpha: f32) -> f32 {
        if x >= 0. { x } else { alpha * (x.exp() - 1.) }
    }

    fn reference_sigmoid(x: f32) -> f32 {
        1. / (1. + (-x).exp())
    }

    fn reference_silu(x: f32) -> f32 {
        x * reference_sigmoid(x)
    }

    fn reference_softplus(x: f32) -> f32 {
        x.max(0.) + (-x.abs()).exp().ln_1p()
    }

    fn reference_swish(x: f32, alpha: f32) -> f32 {
        x * reference_sigmoid(alpha * x)
    }

    #[test]
    fn test_exp_basic() {
        // A few simple test cases, including "typical" +/-ve inputs with
        // |x| above/below ln2, zero and values below/above min/max cutoffs.
        let cases = [-2.0f32, -1., -0.5, 0.1, 0., 0.1, 0.5, 1., 2., -105., 105.];

        let exp_op = Exp {};
        for case in cases {
            let expected = case.exp();
            let actual = exp_op.scalar_eval(case);
            let diff = (expected - actual).abs();

            if actual.is_infinite() || expected.is_infinite() {
                assert_eq!(actual, expected);
            } else {
                // The expected precision is less than 1 ULP, so the diff should
                // be exactly zero.
                assert_eq!(diff, 0.);
            };
        }
    }

    #[test]
    fn test_exp() {
        let test = UnaryOpTester {
            reference: f32::exp,
            simd: Exp {},
            range: arange(-6., 6., 0.001),
            tolerance: Tolerance::Ulp(MAX_EXP_ERROR_ULPS),
        };
        test.run();
    }

    #[test]
    fn test_exp_special_values() {
        let op = Exp {};
        assert_eq!(op.scalar_eval(0.), 1.);
        assert_eq!(op.scalar_eval(-104.), 0.);
        assert_eq!(op.scalar_eval(f32::NEG_INFINITY), 0.);
        assert_eq!(op.scalar_eval(104.), f32::INFINITY);
        assert_eq!(op.scalar_eval(f32::INFINITY), f32::INFINITY);
        assert!(op.scalar_eval(f32::NAN).is_nan());
    }

    #[test]
    fn test_reduced_range_exp() {
        let test = UnaryOpTester {
            reference: f32::exp,
            simd: ReducedRangeExp {},
            // Start just above the point where the output becomes zero.
            range: arange(-126.5 * std::f32::consts::LN_2 + 0.01, 0., 0.015),
            tolerance: Tolerance::Ulp(MAX_EXP_ERROR_ULPS),
        };
        test.run();
    }

    #[test]
    fn test_reduced_range_exp_special_values() {
        let op = ReducedRangeExp {};
        assert_eq!(op.scalar_eval(0.), 1.);
        assert_eq!(op.scalar_eval(-100.), 0.);
        assert_eq!(op.scalar_eval(f32::NEG_INFINITY), 0.);
        assert!(op.scalar_eval(f32::NAN).is_nan());
    }

    #[test]
    fn test_elu() {
        let alpha = 0.5;
        let test = UnaryOpTester {
            reference: |x| reference_elu(x, alpha),
            simd: Elu { alpha },
            range: [-2., -1., 0., 1., 2.].into_iter(),
            tolerance: Tolerance::Ulp(1.0),
        };
        test.run();
    }

    #[test]
    #[ignore] // Ignored by default due to long runtime
    fn test_exp_exhaustive() {
        let test = UnaryOpTester {
            reference: f32::exp,
            simd: Exp {},
            range: AllF32s::new(),
            tolerance: Tolerance::Ulp(MAX_EXP_ERROR_ULPS),
        };
        test.run_with_progress();
    }

    #[test]
    fn test_sigmoid() {
        let test = UnaryOpTester {
            reference: reference_sigmoid,
            simd: Sigmoid {},
            range: arange(-6., 6., 0.001),
            tolerance: Tolerance::Ulp(MAX_SIGMOID_ERROR_ULPS),
        };
        test.run();
    }

    #[test]
    fn test_sigmoid_subnormal_results() {
        // Inputs for which the result is subnormal or close to it. These
        // results may be flushed to zero.
        let test = UnaryOpTester {
            reference: reference_sigmoid,
            simd: Sigmoid {},
            range: arange(-89., -87., 0.0001),
            tolerance: Tolerance::Absolute(f32::MIN_POSITIVE),
        };
        test.run();
    }

    #[test]
    #[ignore] // Ignored by default due to long runtime
    fn test_sigmoid_exhaustive() {
        // Skip inputs with subnormal results, which may be flushed to zero.
        // These are covered by `test_sigmoid_subnormal_results`.
        let test = UnaryOpTester {
            reference: reference_sigmoid,
            simd: Sigmoid {},
            range: AllF32s::new().filter(|&x| {
                let y = reference_sigmoid(x);
                y == 0. || y >= f32::MIN_POSITIVE
            }),
            tolerance: Tolerance::Ulp(MAX_SIGMOID_ERROR_ULPS),
        };
        test.run_with_progress();
    }

    #[test]
    fn test_silu() {
        let test = UnaryOpTester {
            reference: reference_silu,
            simd: Silu {},
            range: arange(-6., 6., 0.001),
            tolerance: Tolerance::Ulp(MAX_SIGMOID_ERROR_ULPS),
        };
        test.run();
    }

    #[test]
    fn test_softplus() {
        let test = UnaryOpTester {
            reference: reference_softplus,
            simd: Softplus {},
            range: arange(-100., 100., 0.001),
            tolerance: Tolerance::Ulp(MAX_SOFTPLUS_ERROR_ULPS),
        };
        test.run();
    }

    #[test]
    #[ignore] // Ignored by default due to long runtime
    fn test_softplus_exhaustive() {
        let test = UnaryOpTester {
            reference: reference_softplus,
            simd: Softplus {},
            range: AllF32s::new(),
            tolerance: Tolerance::Ulp(MAX_SOFTPLUS_ERROR_ULPS),
        };
        test.run_with_progress();
    }

    #[test]
    fn test_softplus_special_values() {
        // `softplus(x)` saturates to `x` for large `x` and zero for very
        // negative `x`.
        let cases = [
            (f32::INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, 0.),
            (1000., 1000.),
            (-1000., 0.),
        ];
        let op = Softplus {};
        for (x, expected) in cases {
            assert_eq!(op.scalar_eval(x), expected, "mismatch for x = {x}");
        }
        assert!(op.scalar_eval(f32::NAN).is_nan());
    }

    #[test]
    fn test_swish() {
        let alpha = 1.7;
        let test = UnaryOpTester {
            reference: |x| reference_swish(x, alpha),
            simd: Swish { alpha },
            range: arange(-6., 6., 0.001),
            tolerance: Tolerance::Ulp(MAX_SIGMOID_ERROR_ULPS),
        };
        test.run();
    }

    #[test]
    #[ignore]
    fn bench_elu() {
        let alpha = 0.5;
        benchmark_op(
            -0.5,
            0.5,
            |xs, ys| {
                xs.iter()
                    .zip(ys.iter_mut())
                    .for_each(|(x, y)| *y = reference_elu(*x, alpha))
            },
            |xs, ys| {
                Elu { alpha }.map(xs, ys);
            },
        );
    }

    #[test]
    #[ignore]
    fn bench_exp() {
        benchmark_op(
            -0.5,
            0.5,
            |xs, ys| xs.iter().zip(ys.iter_mut()).for_each(|(x, y)| *y = x.exp()),
            |xs, ys| {
                Exp {}.map(xs, ys);
            },
        );
    }

    #[test]
    #[ignore]
    fn bench_softplus() {
        benchmark_op(
            -0.5,
            0.5,
            |xs, ys| {
                xs.iter()
                    .zip(ys.iter_mut())
                    .for_each(|(x, y)| *y = reference_softplus(*x))
            },
            |xs, ys| {
                Softplus {}.map(xs, ys);
            },
        );
    }

    #[test]
    #[ignore]
    fn bench_sigmoid() {
        benchmark_op(
            -0.5,
            0.5,
            |xs, ys| {
                xs.iter()
                    .zip(ys.iter_mut())
                    .for_each(|(x, y)| *y = reference_sigmoid(*x))
            },
            |xs, ys| {
                Sigmoid {}.map(xs, ys);
            },
        );
    }

    #[test]
    #[ignore]
    fn bench_silu() {
        benchmark_op(
            -6.,
            6.,
            |xs, ys| {
                xs.iter()
                    .zip(ys.iter_mut())
                    .for_each(|(x, y)| *y = reference_silu(*x))
            },
            |xs, ys| {
                Silu {}.map(xs, ys);
            },
        );
    }

    #[test]
    #[ignore]
    fn bench_swish() {
        let alpha = 1.7;
        benchmark_op(
            -6.,
            6.,
            |xs, ys| {
                xs.iter()
                    .zip(ys.iter_mut())
                    .for_each(|(x, y)| *y = reference_swish(*x, alpha))
            },
            |xs, ys| {
                Swish { alpha }.map(xs, ys);
            },
        );
    }
}
