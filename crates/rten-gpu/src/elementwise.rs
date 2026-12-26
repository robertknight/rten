//! Definitions of elementwise operations, which are shared by all backends.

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

/// Elementwise operations with two inputs.
#[derive(Copy, Clone, Debug, PartialEq)]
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
    #[cfg(feature = "testing")]
    pub(crate) const ALL: [BinaryOp; 7] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Div,
        Self::Pow,
        Self::Min,
        Self::Max,
    ];

    /// Return the value that identifies this operation in kernels.
    pub(crate) fn code(self) -> i32 {
        self as i32
    }
}
