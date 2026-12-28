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
    ///
    /// The position is used to identify operations in kernels.
    pub(crate) const ALL: [UnaryOp; 25] = [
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
        Self::LeakyRelu { alpha: 0.1 },
        Self::Clip { min: -0.5, max: 2. },
        Self::HardSigmoid {
            alpha: 0.2,
            beta: 0.5,
        },
        Self::Elu { alpha: 0.5 },
        Self::Swish { alpha: 1.5 },
    ];

    /// Return the value that identifies this operation in kernels.
    ///
    /// The code for [`Identity`](Self::Identity) is zero.
    pub fn code(self) -> i32 {
        Self::ALL
            .iter()
            .position(|op| discriminant(op) == discriminant(&self))
            .expect("operation should be in `ALL`") as i32
    }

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

/// Return definitions of constants for each [`UnaryOp`], such as `UNARY_RELU`, for use by
/// kernels that a backend implements itself.
pub fn unary_op_constants() -> String {
    let mut result = String::new();
    for op in UnaryOp::ALL {
        // Convert a value such as `LeakyRelu { alpha: 1. }` to `LEAKY_RELU`.
        let mut name = "UNARY".to_string();
        for c in (format!("{op:?}").chars()).take_while(|c| c.is_alphanumeric()) {
            if c.is_uppercase() {
                name.push('_');
            }
            name.push(c.to_ascii_uppercase());
        }
        result += &format!("#define {name} {}\n", op.code());
    }
    result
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
}

impl BinaryOp {
    #[cfg(all(test, feature = "test-gpu"))]
    pub(crate) const ALL: [BinaryOp; 7] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Div,
        Self::Pow,
        Self::Min,
        Self::Max,
    ];
}

#[cfg(test)]
mod tests {
    use super::{UnaryFn, UnaryOp, unary_op_constants};

    #[test]
    fn test_unary_fn() {
        let clip = |max| UnaryFn(UnaryOp::Clip { min: 0., max });
        assert_eq!(clip(1.), clip(2.));
        assert_ne!(clip(1.), UnaryFn(UnaryOp::Relu));
    }

    #[test]
    fn test_unary_op_constants() {
        let source = unary_op_constants();
        assert!(source.starts_with("#define UNARY_IDENTITY 0\n"));
        assert!(source.contains("#define UNARY_LEAKY_RELU "));
    }
}
