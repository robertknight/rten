//! Values that kernels compute, and operations on them.

use std::marker::PhantomData;
use std::ops::{Add, BitAnd, Div, Mul, Neg, Rem, Sub};

use crate::element::{Element, Number, Ordered};
use crate::ir::{BinaryOp, Op, UnaryOp, ValueId};
use crate::recorder::Recorder;

/// A value which is the same for all threads in a workgroup.
pub struct Scalar<'r, T> {
    pub(crate) recorder: &'r Recorder,
    pub(crate) id: ValueId,
    pub(crate) element: PhantomData<T>,
}

/// A value which is different for each lane.
pub struct Tile<'r, T> {
    pub(crate) recorder: &'r Recorder,
    pub(crate) id: ValueId,
    pub(crate) element: PhantomData<T>,
}

/// Values which can be used as a [`Tile`]. Scalars and constants are copied to every lane.
pub trait IntoTile<'r, T> {
    #[doc(hidden)]
    fn into_tile(self, recorder: &'r Recorder) -> Tile<'r, T>;
}

impl<'r, T> IntoTile<'r, T> for Tile<'r, T> {
    fn into_tile(self, _recorder: &'r Recorder) -> Tile<'r, T> {
        self
    }
}

impl<'r, T> IntoTile<'r, T> for Scalar<'r, T> {
    fn into_tile(self, recorder: &'r Recorder) -> Tile<'r, T> {
        Tile {
            recorder,
            id: self.id,
            element: PhantomData,
        }
    }
}

impl<'r, T: Element> IntoTile<'r, T> for T {
    fn into_tile(self, recorder: &'r Recorder) -> Tile<'r, T> {
        recorder.constant(self).into_tile(recorder)
    }
}

macro_rules! impl_value {
    ($type:ident, $create:ident) => {
        impl<T> Copy for $type<'_, T> {}

        impl<T> Clone for $type<'_, T> {
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<'r, T> $type<'r, T> {
            fn unary(self, op: UnaryOp) -> Self {
                self.recorder.$create(Op::Unary(op, self.id))
            }

            pub(crate) fn binary<U>(self, op: BinaryOp, other: Self) -> $type<'r, U> {
                self.recorder.$create(Op::Binary(op, self.id, other.id))
            }
        }

        impl Neg for $type<'_, f32> {
            type Output = Self;

            fn neg(self) -> Self {
                self.unary(UnaryOp::Neg)
            }
        }

        impl<'r> $type<'r, u32> {
            /// Convert this to the nearest float.
            pub fn to_f32(self) -> $type<'r, f32> {
                self.recorder.$create(Op::Unary(UnaryOp::ToFloat, self.id))
            }

            /// Convert this to a signed integer. Values which are too large wrap.
            pub fn to_i32(self) -> $type<'r, i32> {
                self.recorder.$create(Op::Unary(UnaryOp::ToInt, self.id))
            }
        }

        impl $type<'_, f32> {
            pub fn abs(self) -> Self {
                self.unary(UnaryOp::Abs)
            }

            pub fn ceil(self) -> Self {
                self.unary(UnaryOp::Ceil)
            }

            pub fn exp(self) -> Self {
                self.unary(UnaryOp::Exp)
            }

            pub fn floor(self) -> Self {
                self.unary(UnaryOp::Floor)
            }

            /// Return the natural logarithm.
            pub fn ln(self) -> Self {
                self.unary(UnaryOp::Log)
            }

            /// Round to the nearest integer. Ties are rounded to an even one.
            pub fn round(self) -> Self {
                self.unary(UnaryOp::Round)
            }

            pub fn sqrt(self) -> Self {
                self.unary(UnaryOp::Sqrt)
            }
        }
    };
}
impl_value!(Scalar, scalar);
impl_value!(Tile, tile);

macro_rules! impl_operator {
    ($trait:ident, $method:ident, $op:ident) => {
        impl<'r, T: Number> $trait for Scalar<'r, T> {
            type Output = Scalar<'r, T>;

            fn $method(self, other: Self) -> Scalar<'r, T> {
                self.binary(BinaryOp::$op, other)
            }
        }

        impl<'r, T: Number> $trait<Tile<'r, T>> for Scalar<'r, T> {
            type Output = Tile<'r, T>;

            fn $method(self, other: Tile<'r, T>) -> Tile<'r, T> {
                self.into_tile(self.recorder).binary(BinaryOp::$op, other)
            }
        }

        impl<'r, T: Number, U: IntoTile<'r, T>> $trait<U> for Tile<'r, T> {
            type Output = Tile<'r, T>;

            fn $method(self, other: U) -> Tile<'r, T> {
                self.binary(BinaryOp::$op, other.into_tile(self.recorder))
            }
        }

        impl_operator!($trait, $method, f32, Scalar);
        impl_operator!($trait, $method, f32, Tile);
        impl_operator!($trait, $method, u32, Scalar);
        impl_operator!($trait, $method, u32, Tile);
    };

    // Implement an operator where the first operand is a constant.
    ($trait:ident, $method:ident, $element:ty, $type:ident) => {
        impl<'r> $trait<$type<'r, $element>> for $element {
            type Output = $type<'r, $element>;

            fn $method(self, other: $type<'r, $element>) -> $type<'r, $element> {
                other.recorder.constant(self).$method(other)
            }
        }
    };
}
impl_operator!(Add, add, Add);
impl_operator!(Sub, sub, Sub);
impl_operator!(Mul, mul, Mul);
impl_operator!(Div, div, Div);

// Remainders of floats are not supported, because backends define them differently.
impl<'r> Rem for Scalar<'r, u32> {
    type Output = Scalar<'r, u32>;

    fn rem(self, other: Self) -> Scalar<'r, u32> {
        self.binary(BinaryOp::Rem, other)
    }
}

impl<'r, T: IntoTile<'r, u32>> Rem<T> for Tile<'r, u32> {
    type Output = Tile<'r, u32>;

    fn rem(self, other: T) -> Tile<'r, u32> {
        self.binary(BinaryOp::Rem, other.into_tile(self.recorder))
    }
}

impl Tile<'_, u32> {
    /// Return the value if it is known when recording the kernel.
    pub(crate) fn as_constant(self) -> Option<u32> {
        self.recorder.constant_value(self.id)
    }
}

impl<'r> Tile<'r, u32> {
    /// Return the smaller of two values.
    pub fn min(self, other: impl IntoTile<'r, u32>) -> Self {
        let other = other.into_tile(self.recorder);
        self.binary::<bool>(BinaryOp::Less, other)
            .select(self, other)
    }
}

impl<'r> Tile<'r, i32> {
    /// Convert this to an unsigned integer. Negative values wrap.
    pub fn to_u32(self) -> Tile<'r, u32> {
        self.recorder.tile(Op::Unary(UnaryOp::ToUint, self.id))
    }

    /// Convert this to the nearest float.
    pub fn to_f32(self) -> Tile<'r, f32> {
        self.recorder.tile(Op::Unary(UnaryOp::ToFloat, self.id))
    }
}

impl<'r, T: Ordered> Tile<'r, T> {
    pub fn gt(self, other: impl IntoTile<'r, T>) -> Tile<'r, bool> {
        self.binary(BinaryOp::Greater, other.into_tile(self.recorder))
    }

    pub fn lt(self, other: impl IntoTile<'r, T>) -> Tile<'r, bool> {
        self.binary(BinaryOp::Less, other.into_tile(self.recorder))
    }

    pub fn eq(self, other: impl IntoTile<'r, T>) -> Tile<'r, bool> {
        self.binary(BinaryOp::Equal, other.into_tile(self.recorder))
    }
}

impl<'r> Tile<'r, f32> {
    /// Return the smaller of two values. The result is not specified if either is NaN.
    pub fn min(self, other: impl IntoTile<'r, f32>) -> Self {
        self.binary(BinaryOp::Min, other.into_tile(self.recorder))
    }

    /// Return the larger of two values. The result is not specified if either is NaN.
    pub fn max(self, other: impl IntoTile<'r, f32>) -> Self {
        self.binary(BinaryOp::Max, other.into_tile(self.recorder))
    }

    pub fn tanh(self) -> Self {
        // Some GPUs return NaN for large inputs to the built-in function. The result is one long
        // before this limit.
        self.max(-20.0).min(20.0).unary(UnaryOp::Tanh)
    }

    /// Compute this to the power `exponent`. The result is not specified if this is negative.
    pub fn pow(self, exponent: impl IntoTile<'r, f32>) -> Self {
        self.binary(BinaryOp::Pow, exponent.into_tile(self.recorder))
    }

    /// Compute `self * y + z` with a single rounding.
    pub fn mul_add(self, y: impl IntoTile<'r, f32>, z: impl IntoTile<'r, f32>) -> Self {
        let (y, z) = (y.into_tile(self.recorder), z.into_tile(self.recorder));
        self.recorder.tile(Op::MulAdd(self.id, y.id, z.id))
    }

    /// Round towards zero and convert to an integer.
    ///
    /// Negative values wrap, as if they were converted to a signed integer first. The result
    /// is not specified if this is NaN or doesn't fit in a signed integer.
    pub fn to_u32(self) -> Tile<'r, u32> {
        self.recorder.tile(Op::Unary(UnaryOp::ToUint, self.id))
    }

    /// Round towards zero and convert to a signed integer.
    ///
    /// The result is not specified if this is NaN or doesn't fit in a signed integer.
    pub fn to_i32(self) -> Tile<'r, i32> {
        self.to_u32().to_i32()
    }
}

impl<'r> Tile<'r, bool> {
    /// Return elements of `if_true` where this is true, and `if_false` otherwise.
    pub fn select<T>(
        self,
        if_true: impl IntoTile<'r, T>,
        if_false: impl IntoTile<'r, T>,
    ) -> Tile<'r, T> {
        self.recorder.tile(Op::Select {
            condition: self.id,
            if_true: if_true.into_tile(self.recorder).id,
            if_false: if_false.into_tile(self.recorder).id,
        })
    }
}

impl BitAnd for Tile<'_, bool> {
    type Output = Self;

    fn bitand(self, other: Self) -> Self {
        self.binary(BinaryOp::And, other)
    }
}

impl<'r, T: Element> Scalar<'r, T> {
    /// Return whether this is greater than `other`.
    pub fn gt(self, other: T) -> Scalar<'r, bool> {
        self.binary(BinaryOp::Greater, self.recorder.constant(other))
    }
}

impl<'r, T> Scalar<'r, T> {
    /// Copy this to every lane of a tile.
    pub fn to_tile(self) -> Tile<'r, T> {
        self.into_tile(self.recorder)
    }
}

impl<'r> Scalar<'r, bool> {
    /// Return `if_true` if this is true, or `if_false` otherwise.
    pub fn select<T: Element>(self, if_true: Scalar<'r, T>, if_false: T) -> Scalar<'r, T> {
        let if_false = self.recorder.constant(if_false);
        self.recorder.scalar(Op::Select {
            condition: self.id,
            if_true: if_true.id,
            if_false: if_false.id,
        })
    }
}
