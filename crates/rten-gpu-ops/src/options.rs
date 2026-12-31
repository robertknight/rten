//! Types which choose the operation to run, or are part of its arguments.

use rten_gpu::Tensor;

/// Number of arguments that are passed to kernels for unary operations.
pub const N_ARGS: usize = 2;

/// Elementwise operations with one input.
///
/// Some operations have arguments, such as the limits for [`Clip`](Self::Clip). `T` is the type of
/// these:
///
/// - `UnaryOp<f32>` is an operation with known arguments, such as "clip to between 0 and 6".
/// - `UnaryOp<()>` is an operation without its arguments, such as "clip". A kernel is compiled for
///   each of these, and gets the arguments as parameters when it runs. This way the same kernel can
///   be used for all limits.
/// - `UnaryOp<Uniform<f32>>` is used in the code of kernels, where the arguments are variables that
///   contain the values of those parameters.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp<T = f32> {
    Identity,
    Erf,
    Exp,
    Gelu,
    /// Gelu using the "tanh" approximation.
    ApproxGelu,
    Neg,
    Relu,
    Sigmoid,
    Silu,
    Sqrt,
    Tanh,
    Abs,
    Cos,
    Sin,
    Log,
    Reciprocal,
    Ceil,
    Floor,
    Softplus,
    HardSwish,
    Acos,
    Acosh,
    Asin,
    Asinh,
    Atan,
    Atanh,
    Cosh,
    /// Round to the nearest integer. Ties are rounded to an even one.
    Round,
    Sign,
    Sinh,
    Softsign,
    Tan,
    LeakyRelu {
        alpha: T,
    },
    Clip {
        min: T,
        max: T,
    },
    HardSigmoid {
        alpha: T,
        beta: T,
    },
    Elu {
        alpha: T,
    },
    Swish {
        alpha: T,
    },
}

impl UnaryOp {
    /// All operations, with example values for arguments.
    #[cfg(test)]
    pub(crate) const ALL: [UnaryOp; 37] = [
        Self::Identity,
        Self::Erf,
        Self::Exp,
        Self::Gelu,
        Self::ApproxGelu,
        Self::Neg,
        Self::Relu,
        Self::Sigmoid,
        Self::Silu,
        Self::Sqrt,
        Self::Tanh,
        Self::Abs,
        Self::Cos,
        Self::Sin,
        Self::Log,
        Self::Reciprocal,
        Self::Ceil,
        Self::Floor,
        Self::Softplus,
        Self::HardSwish,
        Self::Acos,
        Self::Acosh,
        Self::Asin,
        Self::Asinh,
        Self::Atan,
        Self::Atanh,
        Self::Cosh,
        Self::Round,
        Self::Sign,
        Self::Sinh,
        Self::Softsign,
        Self::Tan,
        Self::LeakyRelu { alpha: 0.1 },
        Self::Clip { min: -0.5, max: 2. },
        Self::HardSigmoid {
            alpha: 0.2,
            beta: 0.5,
        },
        Self::Elu { alpha: 0.5 },
        Self::Swish { alpha: 1.5 },
    ];

    /// Return the operation's arguments, padded with zeros.
    pub fn args(self) -> [f32; N_ARGS] {
        let mut args = [0.; N_ARGS];
        let mut slots = args.iter_mut();
        self.map(|arg| *slots.next().unwrap() = arg);
        args
    }

    /// Return the operation without its arguments, for choosing which kernel to use.
    pub(crate) fn without_args(self) -> UnaryOp<()> {
        self.map(|_| ())
    }
}

impl UnaryOp<()> {
    /// Return the operation with arguments in the order returned by [`UnaryOp::args`].
    pub(crate) fn with_args<T>(self, args: [T; N_ARGS]) -> UnaryOp<T> {
        let mut args = args.into_iter();
        self.map(|()| args.next().unwrap())
    }
}

impl<T> UnaryOp<T> {
    /// Replace each argument with the result of a function.
    pub(crate) fn map<U>(self, mut f: impl FnMut(T) -> U) -> UnaryOp<U> {
        match self {
            Self::Identity => UnaryOp::Identity,
            Self::Erf => UnaryOp::Erf,
            Self::Exp => UnaryOp::Exp,
            Self::Gelu => UnaryOp::Gelu,
            Self::ApproxGelu => UnaryOp::ApproxGelu,
            Self::Neg => UnaryOp::Neg,
            Self::Relu => UnaryOp::Relu,
            Self::Sigmoid => UnaryOp::Sigmoid,
            Self::Silu => UnaryOp::Silu,
            Self::Sqrt => UnaryOp::Sqrt,
            Self::Tanh => UnaryOp::Tanh,
            Self::Abs => UnaryOp::Abs,
            Self::Cos => UnaryOp::Cos,
            Self::Sin => UnaryOp::Sin,
            Self::Log => UnaryOp::Log,
            Self::Reciprocal => UnaryOp::Reciprocal,
            Self::Ceil => UnaryOp::Ceil,
            Self::Floor => UnaryOp::Floor,
            Self::Softplus => UnaryOp::Softplus,
            Self::HardSwish => UnaryOp::HardSwish,
            Self::Acos => UnaryOp::Acos,
            Self::Acosh => UnaryOp::Acosh,
            Self::Asin => UnaryOp::Asin,
            Self::Asinh => UnaryOp::Asinh,
            Self::Atan => UnaryOp::Atan,
            Self::Atanh => UnaryOp::Atanh,
            Self::Cosh => UnaryOp::Cosh,
            Self::Round => UnaryOp::Round,
            Self::Sign => UnaryOp::Sign,
            Self::Sinh => UnaryOp::Sinh,
            Self::Softsign => UnaryOp::Softsign,
            Self::Tan => UnaryOp::Tan,
            Self::LeakyRelu { alpha } => UnaryOp::LeakyRelu { alpha: f(alpha) },
            Self::Clip { min, max } => UnaryOp::Clip {
                min: f(min),
                max: f(max),
            },
            Self::HardSigmoid { alpha, beta } => UnaryOp::HardSigmoid {
                alpha: f(alpha),
                beta: f(beta),
            },
            Self::Elu { alpha } => UnaryOp::Elu { alpha: f(alpha) },
            Self::Swish { alpha } => UnaryOp::Swish { alpha: f(alpha) },
        }
    }
}

/// Elementwise operations with two inputs.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Min,
    Max,

    /// Remainder of dividing the first input by the second, which has the sign of the second.
    ///
    /// This is not accurate if the quotient is too large for a float to represent each integer.
    Mod,

    /// Like [`BinaryOp::Mod`], but the result has the sign of the first input.
    Fmod,

    /// Multiply the first input by the second where it is negative.
    PRelu,
}

impl BinaryOp {
    #[cfg(test)]
    pub(crate) const ALL: [BinaryOp; 10] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Div,
        Self::Pow,
        Self::Min,
        Self::Max,
        Self::Mod,
        Self::Fmod,
        Self::PRelu,
    ];
}

/// Comparisons between pairs of elements.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CompareOp {
    Equal,
    Less,
    LessOrEqual,
}

impl CompareOp {
    #[cfg(test)]
    pub(crate) const ALL: [CompareOp; 3] = [Self::Equal, Self::Less, Self::LessOrEqual];
}

/// Operations on pairs of integers which represent booleans.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum LogicalOp {
    And,
    Or,
    Xor,
}

impl LogicalOp {
    #[cfg(test)]
    pub(crate) const ALL: [LogicalOp; 3] = [Self::And, Self::Or, Self::Xor];
}

/// Operations which reduce a sequence of elements to one.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Mean,
    Sum,
    /// Square root of the sum of squares.
    L2,
    Max,
    Min,
    Product,
    /// Sum of absolute values.
    L1,
    SumSquare,
    /// Logarithm of the sum.
    LogSum,
    /// Logarithm of the sum of exponentials.
    LogSumExp,
}

impl ReduceOp {
    #[cfg(test)]
    pub(crate) const ALL: [ReduceOp; 10] = [
        Self::Mean,
        Self::Sum,
        Self::L2,
        Self::Max,
        Self::Min,
        Self::Product,
        Self::L1,
        Self::SumSquare,
        Self::LogSum,
        Self::LogSumExp,
    ];
}

/// Operations applied to each position of a sliding window.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PoolOp {
    Max,
    /// Mean of the elements in the window that are inside the input.
    Average,
    /// Mean of all the elements in the window, including padding.
    AverageWithPadding,
}

impl PoolOp {
    #[cfg(test)]
    pub(crate) const ALL: [PoolOp; 3] = [Self::Max, Self::Average, Self::AverageWithPadding];
}

/// How a sliding window is moved over the last two dimensions of an input.
///
/// Values for each dimension are in the order `[y, x]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Window {
    /// Distance between positions of the window. Operations fail if this is zero.
    pub strides: [usize; 2],
    pub dilations: [usize; 2],

    /// Padding before the start of each dimension.
    pub pad_start: [usize; 2],

    /// Size of the output.
    pub out_size: [usize; 2],
}

/// How one dimension of an input is resized.
///
/// Element `i` of the output is sampled from coordinate `i * scale + offset` of the
/// input. The elements at the edges of the input are used for coordinates outside it.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResizeAxis {
    pub out_size: usize,
    pub scale: f32,
    pub offset: f32,
}

/// How [`OpEncoder::resize`](crate::OpEncoder::resize) computes values between elements of the input.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Interpolation {
    Linear,
    Cubic {
        /// Coefficient which controls the shape of the curve. This is usually -0.75 or -0.5.
        coeff: f32,
    },
}

/// Order in which a recurrent operation processes a sequence.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Direction {
    Forward,
    Reverse,
    Bidirectional,
}

/// Inputs which are the same for all recurrent operations.
#[derive(Copy, Clone)]
pub struct RecurrentInputs<'a> {
    pub direction: Direction,

    /// Tensor with shape `[T, N, I]`, where `T` is the sequence length and `N` is the batch size.
    pub input: &'a Tensor,

    /// Tensor with shape `[D, G * H, I]`, where `D` is the number of directions, `G` is the number
    /// of gates and `H` is the hidden size.
    pub weights: &'a Tensor,

    /// Tensor with shape `[D, G * H, H]`.
    pub recurrent_weights: &'a Tensor,

    /// Tensor with shape `[D, 2 * G * H]`. This contains the biases for the input, followed by the
    /// recurrent ones.
    pub bias: Option<&'a Tensor>,

    /// Tensor with shape `[D, N, H]`. This is zero by default.
    pub initial_hidden: Option<&'a Tensor>,
}

#[cfg(test)]
mod tests {
    use super::UnaryOp;

    #[test]
    fn test_unary_op_args() {
        for op in UnaryOp::ALL {
            assert_eq!(op.without_args().with_args(op.args()), op);
        }

        let clip = UnaryOp::Clip { min: 1., max: 2. };
        assert_eq!(clip.args(), [1., 2.]);
    }
}
