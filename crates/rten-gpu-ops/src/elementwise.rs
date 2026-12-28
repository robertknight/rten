//! Definitions of elementwise operations, which are shared by all backends.

use std::hash::{Hash, Hasher};
use std::mem::discriminant;

/// Number of arguments that are passed to kernels for unary operations.
pub const N_ARGS: usize = 2;

/// Elementwise operations with one input.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum UnaryOp {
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
        alpha: f32,
    },
    Clip {
        min: f32,
        max: f32,
    },
    HardSigmoid {
        alpha: f32,
        beta: f32,
    },
    Elu {
        alpha: f32,
    },
    Swish {
        alpha: f32,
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
        match self {
            Self::LeakyRelu { alpha } | Self::Elu { alpha } | Self::Swish { alpha } => [alpha, 0.],
            Self::Clip { min, max } => [min, max],
            Self::HardSigmoid { alpha, beta } => [alpha, beta],
            _ => [0.; N_ARGS],
        }
    }
}

/// A [`UnaryOp`] in a kernel, which gets the arguments from its parameters.
///
/// Two of these are equal if they only differ in their arguments, so that a kernel is not
/// compiled for each value.
#[derive(Copy, Clone, Debug)]
pub(crate) struct UnaryFn(pub UnaryOp);

impl PartialEq for UnaryFn {
    fn eq(&self, other: &UnaryFn) -> bool {
        discriminant(&self.0) == discriminant(&other.0)
    }
}

impl Eq for UnaryFn {}

impl Hash for UnaryFn {
    fn hash<H: Hasher>(&self, state: &mut H) {
        discriminant(&self.0).hash(state);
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

#[cfg(test)]
mod tests {
    use super::{UnaryFn, UnaryOp};

    #[test]
    fn test_unary_fn() {
        let clip = |max| UnaryFn(UnaryOp::Clip { min: 0., max });
        assert_eq!(clip(1.), clip(2.));
        assert_ne!(clip(1.), UnaryFn(UnaryOp::Relu));
    }
}
