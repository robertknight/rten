//! Operations that compute each element independently.

// Coefficients are written as they are in their sources.
#![allow(clippy::excessive_precision)]

use rten_gpu_kernel::grid::IndexedInput;
use rten_gpu_kernel::{
    Fields, Input, KernelBuilder, KernelTemplate, NoInputs, Param, Recorder, Size, Slots, Stored,
    Uniform, Varying, inputs, params,
};

use crate::fusion::expression::{MAX_ARGS, MAX_INPUTS, Operand, Step};
use crate::options::{BinaryOp, N_ARGS, UnaryOp};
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

    /// Inputs of [`Elementwise`].
    pub(crate) struct ElementwiseInputs<T> {
        pub a: Option<T>,
        pub b: Option<T>,
        pub c: Option<T>,
        pub d: Option<T>,
        pub e: Option<T>,
    }

    /// Inputs of [`Select`].
    pub(crate) struct SelectInputs<T> {
        pub cond: T,
        pub a: T,
        pub b: T,
    }

    /// Inputs of [`BatchNorm`].
    pub(crate) struct BatchNormInputs<T> {
        pub a: T,
        pub scale: T,
        pub bias: T,
        pub mean: T,
        pub variance: T,
    }

    /// Inputs of [`Gather`] and [`GatherElements`](super::positions::GatherElements).
    pub(crate) struct GatherInputs<T> {
        pub a: T,
        pub indices: T,
    }
}

params! {
    /// Shapes and strides are innermost first. Shapes are padded at the end with ones.
    pub(crate) struct ElementwiseParams {
        pub shape: [u32; MAX_DIMS],
        pub out_strides: [u32; MAX_DIMS],
        pub input_strides: [[u32; MAX_DIMS]; MAX_INPUTS],

        /// Arguments of the steps which have any, in order.
        pub args: [f32; MAX_ARGS],
    }

    /// Shapes and strides are described by [`ElementwiseParams`].
    pub(crate) struct BinaryParams {
        pub shape: [u32; MAX_DIMS],
        pub out_strides: [u32; MAX_DIMS],
        pub a_strides: [u32; MAX_DIMS],
        pub b_strides: [u32; MAX_DIMS],
    }

    /// Shapes and strides are described by [`ElementwiseParams`].
    pub(crate) struct SelectParams {
        pub shape: [u32; MAX_DIMS],
        pub cond_strides: [u32; MAX_DIMS],
        pub a_strides: [u32; MAX_DIMS],
        pub b_strides: [u32; MAX_DIMS],
        pub out_strides: [u32; MAX_DIMS],
    }

    pub(crate) struct FillParams {
        pub value: f32,
    }

    pub(crate) struct BatchNormParams {
        pub channels: u32,

        /// Number of elements in each channel.
        pub channel_len: u32,
        pub epsilon: f32,
    }

    pub(crate) struct GatherParams {
        /// Number of elements in each entry that is selected.
        pub entry_len: u32,
        pub n_indices: u32,

        /// Size of the indexed dimension.
        pub axis_size: u32,
    }
}

type Floats<'r> = Varying<'r, f32>;

/// Apply a sequence of operations to each group of corresponding elements in the inputs.
///
/// The result is the value of the last step.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Elementwise {
    pub n_inputs: usize,
    pub steps: Vec<Step<()>>,
}

impl KernelTemplate for Elementwise {
    const NAME: &'static str = "elementwise";
    type Inputs = ElementwiseInputs;
    type Params = ElementwiseParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let grid = k.grid(p.shape);
        let slots = [inputs.a, inputs.b, inputs.c, inputs.d, inputs.e];
        let inputs: Vec<Input<f32>> = std::iter::zip(slots, p.input_strides)
            .take(self.n_inputs)
            .map(|(slot, strides)| grid.input(slot, strides))
            .collect();
        let out = grid.output(p.out_strides);
        let mut args = p.args.into_iter();
        let steps: Vec<Step<Uniform<f32>>> = (self.steps.iter())
            .map(|step| step.map(|()| r.param(args.next().unwrap())))
            .collect();
        out.store(|c| {
            let inputs: Vec<Floats> = inputs.iter().map(|input| input.load(c)).collect();
            let mut results: Vec<Floats> = Vec::new();
            for step in steps {
                let value = |operand| match operand {
                    Operand::Input(index) => inputs[index],
                    Operand::Step(index) => results[index],
                };
                let result = match step {
                    Step::Unary(op, x) => apply_unary(op, value(x)),
                    Step::Binary(op, x, y) => apply_binary(op, value(x), value(y)),
                };
                results.push(result);
            }
            *results.last().unwrap()
        })
    }
}

/// Copy elements from `a` where `cond` is not zero, and `b` otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Select;

impl KernelTemplate for Select {
    const NAME: &'static str = "select";
    type Inputs = SelectInputs;
    type Params = SelectParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let grid = k.grid(p.shape);
        let cond: Input<i32> = grid.input(inputs.cond, p.cond_strides);
        let a = grid.input(inputs.a, p.a_strides);
        let b = grid.input(inputs.b, p.b_strides);
        let out = grid.output::<f32>(p.out_strides);
        out.store(|c| {
            let is_zero = cond.load(c).eq(0);
            is_zero.select(b.load(c), a.load(c))
        })
    }
}

/// Set each element to the same value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Fill;

impl KernelTemplate for Fill {
    const NAME: &'static str = "fill";
    type Inputs = NoInputs;
    type Params = FillParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        _: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let grid = k.grid([Size::LAUNCH, 1.into(), 1.into()]);
        let out = grid.output([1, 0, 0]);
        let value = r.param(p.value);
        out.store(|_| value)
    }
}

/// Normalize each channel of an `[N, C, ...]` tensor, given its mean and variance.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BatchNorm;

impl KernelTemplate for BatchNorm {
    const NAME: &'static str = "batch_norm";
    type Inputs = BatchNormInputs;
    type Params = BatchNormParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let (channels, channel_len) = (p.channels, p.channel_len);
        let grid = k.grid([channel_len.into(), channels.into(), Size::LAUNCH]);
        let strides = [1.into(), channel_len.into(), channel_len * channels];
        let a = grid.input(inputs.a, strides);
        // These have one element for each channel.
        let [scale, bias, mean, variance] =
            [inputs.scale, inputs.bias, inputs.mean, inputs.variance]
                .map(|slot| grid.input(slot, [0, 1, 0]));
        let out = grid.output(strides);
        let epsilon = r.param(p.epsilon);
        out.store(|c| {
            let multiplier = scale.load(c) / (variance.load(c) + epsilon).sqrt();
            (a.load(c) - mean.load(c)) * multiplier + bias.load(c)
        })
    }
}

/// Select entries from the middle dimension of a 3D tensor.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Gather;

impl KernelTemplate for Gather {
    const NAME: &'static str = "gather";
    type Inputs = GatherInputs;
    type Params = GatherParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let [entry_len, n_indices, axis_size] = [p.entry_len, p.n_indices, p.axis_size];
        let grid = k.grid([entry_len.into(), n_indices.into(), Size::LAUNCH]);
        let [element, _, outer] = grid.coords();
        let a: IndexedInput<f32, 1> = grid.indexed_input(
            inputs.a,
            &[(element, 1.into()), (outer, entry_len * axis_size)],
            [[axis_size.into(), entry_len.into()]],
        );
        let indices: Input<i32> = grid.input(inputs.indices, [0, 1, 0]);
        let out = grid.output([1.into(), entry_len.into(), entry_len * n_indices]);
        out.store(|c| a.load_clamped([indices.load(c).to_u32()]))
    }
}

/// Return a unary operation with arguments that are loaded from a kernel's parameters.
pub(super) fn load_args<'r>(
    r: &'r Recorder,
    op: UnaryOp<()>,
    args: [Param<f32>; N_ARGS],
) -> UnaryOp<Uniform<'r, f32>> {
    op.with_args(args.map(|arg| r.param(arg)))
}

fn apply_binary<'r>(op: BinaryOp, x: Floats<'r>, y: Floats<'r>) -> Floats<'r> {
    match op {
        BinaryOp::Add => x + y,
        BinaryOp::Sub => x - y,
        BinaryOp::Mul => x * y,
        BinaryOp::Div => x / y,
        BinaryOp::Pow => power(x, y),
        BinaryOp::Min => x.min(y),
        BinaryOp::Max => x.max(y),
        BinaryOp::Mod => {
            let rem = remainder(x, y);
            let has_other_sign = (rem * y).lt(0.0);
            has_other_sign.select(rem + y, rem)
        }
        BinaryOp::Fmod => remainder(x, y),
        BinaryOp::PRelu => x.lt(0.0).select(x * y, x),
    }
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

/// Compute `x` to the power `y`. The built-in function doesn't support negative bases.
fn power<'r>(x: Floats<'r>, y: Floats<'r>) -> Floats<'r> {
    // If `y` is not an integer, there is no result for negative bases.
    let is_integer = y.floor().eq(y);
    let half = y * 0.5;
    let is_even = half.floor().eq(half);
    let value = is_integer.select(x.abs(), x).pow(y);
    let value = (x.lt(0.0) & is_integer).select(is_even.select(value, -value), value);
    // Use exact results for common exponents.
    let value = y.eq(2.0).select(x * x, value);
    y.eq(0.0).select(1.0, value)
}

/// Compute the remainder of `x / y`, with the same sign as `x`.
fn remainder<'r>(x: Floats<'r>, y: Floats<'r>) -> Floats<'r> {
    let (x_abs, y_abs) = (x.abs(), y.abs());
    let quotient = (x_abs / y_abs).floor();
    let rem = (-quotient).mul_add(y_abs, x_abs);
    // Rounding in the division can make the quotient one too large, or too small on devices where
    // division isn't correctly rounded.
    let rem = rem.lt(0.0).select(rem + y_abs, rem);
    let rem = rem.lt(y_abs).select(rem, rem - y_abs);
    with_sign(rem, x)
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

#[cfg(test)]
mod tests {
    use rten_gpu_kernel::Kernel;
    use rten_gpu_kernel::args::Params;
    use rten_gpu_kernel::backend::LaunchGrid;
    use rten_gpu_kernel::interpreter::Buffers;

    use super::{Elementwise, ElementwiseInputs, ElementwiseParams};
    use crate::fusion::expression::{MAX_ARGS, MAX_INPUTS, Operand, Step};
    use crate::options::{BinaryOp, UnaryOp};
    use crate::shape::MAX_DIMS;

    const NO_STRIDES: [u32; MAX_DIMS] = [0; MAX_DIMS];

    fn inputs<'a>(a: &'a [f32], b: &'a [f32]) -> ElementwiseInputs<&'a [f32]> {
        ElementwiseInputs {
            a: Some(a),
            b: Some(b),
            c: None,
            d: None,
            e: None,
        }
    }

    #[test]
    fn test_binary_strides() {
        // `a` is transposed and `b` is broadcast.
        let a = [1., 2., 3., 4., 5., 6.];
        let b = [10., 20.];
        let params = ElementwiseParams {
            shape: [3, 2, 1, 1, 1, 1],
            input_strides: [
                [2, 1, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
                NO_STRIDES,
                NO_STRIDES,
                NO_STRIDES,
            ],
            out_strides: [1, 3, 0, 0, 0, 0],
            args: [0.; MAX_ARGS],
        };
        let op = Elementwise {
            n_inputs: 2,
            steps: vec![
                Step::Binary(BinaryOp::Sub, Operand::Input(0), Operand::Input(1)),
                Step::Unary(UnaryOp::Neg, Operand::Step(0)),
            ],
        };
        let kernel = Kernel::from_template(&op);
        let mut result = [0.; 6];
        let mut buffers = Buffers::new(&kernel, inputs(&a, &b), &mut result);
        kernel
            .run(
                params.as_bytes(),
                &mut buffers,
                LaunchGrid::Elements([3, 2, 1]),
                4,
            )
            .unwrap();
        assert_eq!(result, [9., 7., 5., 18., 16., 14.]);
    }

    #[test]
    fn test_pow() {
        let nan = f32::NAN;
        let cases = [
            (3., 2., 9.),
            (-3., 2., 9.),
            (-2., 3., -8.),
            (-2., 4., 16.),
            (-2., -1., -0.5),
            (-2., 0.5, nan),
            (4., 0.5, 2.),
            (0., 0., 1.),
        ];
        let a = cases.map(|(x, _, _)| x);
        let b = cases.map(|(_, y, _)| y);
        let strides = [1, 0, 0, 0, 0, 0];
        let params = ElementwiseParams {
            shape: [8, 1, 1, 1, 1, 1],
            input_strides: [strides; MAX_INPUTS],
            out_strides: strides,
            args: [0.; MAX_ARGS],
        };
        let op = Elementwise {
            n_inputs: 2,
            steps: vec![Step::Binary(
                BinaryOp::Pow,
                Operand::Input(0),
                Operand::Input(1),
            )],
        };
        let kernel = Kernel::from_template(&op);
        let mut result = [0.; 8];
        let mut buffers = Buffers::new(&kernel, inputs(&a, &b), &mut result);
        kernel
            .run(
                params.as_bytes(),
                &mut buffers,
                LaunchGrid::Elements([8, 1, 1]),
                4,
            )
            .unwrap();
        for ((x, y, expected), actual) in cases.into_iter().zip(result) {
            let is_equal = (actual - expected).abs() < 1e-5 || expected.is_nan() && actual.is_nan();
            assert!(is_equal, "{x} ** {y} = {actual}");
        }
    }
}
