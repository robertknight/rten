//! Values that kernels compute, and operations on them.

use std::marker::PhantomData;
use std::ops::{Add, BitAnd, Div, Mul, Neg, Rem, Sub};

use crate::element::{Element, Number, Ordered};
use crate::ir::{BinaryOp, Op, UnaryOp, ValueId};
use crate::recorder::Recorder;

/// A value which is the same for all threads in a workgroup.
pub struct Uniform<'r, T> {
    pub(crate) recorder: &'r Recorder,
    pub(crate) id: ValueId,
    pub(crate) element: PhantomData<T>,
}

/// A value which can be different for each thread in a workgroup.
pub struct Varying<'r, T> {
    pub(crate) recorder: &'r Recorder,
    pub(crate) id: ValueId,
    pub(crate) element: PhantomData<T>,
}

/// Values which can be used as a [`Varying`]. [`Uniform`] values and constants are the same in
/// every thread.
pub trait IntoVarying<'r, T> {
    #[doc(hidden)]
    fn into_varying(self, recorder: &'r Recorder) -> Varying<'r, T>;
}

impl<'r, T> IntoVarying<'r, T> for Varying<'r, T> {
    fn into_varying(self, _recorder: &'r Recorder) -> Varying<'r, T> {
        self
    }
}

impl<'r, T> IntoVarying<'r, T> for Uniform<'r, T> {
    fn into_varying(self, recorder: &'r Recorder) -> Varying<'r, T> {
        Varying {
            recorder,
            id: self.id,
            element: PhantomData,
        }
    }
}

impl<'r, T: Element> IntoVarying<'r, T> for T {
    fn into_varying(self, recorder: &'r Recorder) -> Varying<'r, T> {
        recorder.constant(self).into_varying(recorder)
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
impl_value!(Uniform, uniform);
impl_value!(Varying, varying);

macro_rules! impl_operator {
    ($trait:ident, $method:ident, $op:ident) => {
        impl<'r, T: Number> $trait for Uniform<'r, T> {
            type Output = Uniform<'r, T>;

            fn $method(self, other: Self) -> Uniform<'r, T> {
                self.binary(BinaryOp::$op, other)
            }
        }

        impl<'r, T: Number> $trait<Varying<'r, T>> for Uniform<'r, T> {
            type Output = Varying<'r, T>;

            fn $method(self, other: Varying<'r, T>) -> Varying<'r, T> {
                self.into_varying(self.recorder)
                    .binary(BinaryOp::$op, other)
            }
        }

        impl<'r, T: Number, U: IntoVarying<'r, T>> $trait<U> for Varying<'r, T> {
            type Output = Varying<'r, T>;

            fn $method(self, other: U) -> Varying<'r, T> {
                self.binary(BinaryOp::$op, other.into_varying(self.recorder))
            }
        }

        impl_operator!($trait, $method, f32, Uniform);
        impl_operator!($trait, $method, f32, Varying);
        impl_operator!($trait, $method, u32, Uniform);
        impl_operator!($trait, $method, u32, Varying);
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
impl<'r> Rem for Uniform<'r, u32> {
    type Output = Uniform<'r, u32>;

    fn rem(self, other: Self) -> Uniform<'r, u32> {
        self.binary(BinaryOp::Rem, other)
    }
}

impl<'r, T: IntoVarying<'r, u32>> Rem<T> for Varying<'r, u32> {
    type Output = Varying<'r, u32>;

    fn rem(self, other: T) -> Varying<'r, u32> {
        self.binary(BinaryOp::Rem, other.into_varying(self.recorder))
    }
}

impl Varying<'_, u32> {
    /// Return the value if it is known when recording the kernel.
    pub(crate) fn as_constant(self) -> Option<u32> {
        self.recorder.constant_value(self.id)
    }
}

impl<'r> Varying<'r, u32> {
    /// Return the smaller of two values.
    pub fn min(self, other: impl IntoVarying<'r, u32>) -> Self {
        let other = other.into_varying(self.recorder);
        self.binary::<bool>(BinaryOp::Less, other)
            .select(self, other)
    }
}

impl<'r> Varying<'r, i32> {
    /// Convert this to an unsigned integer. Negative values wrap.
    pub fn to_u32(self) -> Varying<'r, u32> {
        self.recorder.varying(Op::Unary(UnaryOp::ToUint, self.id))
    }

    /// Convert this to the nearest float.
    pub fn to_f32(self) -> Varying<'r, f32> {
        self.recorder.varying(Op::Unary(UnaryOp::ToFloat, self.id))
    }
}

impl<'r, T: Ordered> Varying<'r, T> {
    pub fn gt(self, other: impl IntoVarying<'r, T>) -> Varying<'r, bool> {
        self.binary(BinaryOp::Greater, other.into_varying(self.recorder))
    }

    pub fn lt(self, other: impl IntoVarying<'r, T>) -> Varying<'r, bool> {
        self.binary(BinaryOp::Less, other.into_varying(self.recorder))
    }

    pub fn eq(self, other: impl IntoVarying<'r, T>) -> Varying<'r, bool> {
        self.binary(BinaryOp::Equal, other.into_varying(self.recorder))
    }
}

impl<'r> Varying<'r, f32> {
    /// Return the smaller of two values. The result is not specified if either is NaN.
    pub fn min(self, other: impl IntoVarying<'r, f32>) -> Self {
        self.binary(BinaryOp::Min, other.into_varying(self.recorder))
    }

    /// Return the larger of two values. The result is not specified if either is NaN.
    pub fn max(self, other: impl IntoVarying<'r, f32>) -> Self {
        self.binary(BinaryOp::Max, other.into_varying(self.recorder))
    }

    pub fn tanh(self) -> Self {
        // Some GPUs return NaN for large inputs to the built-in function. The result is one long
        // before this limit.
        self.max(-20.0).min(20.0).unary(UnaryOp::Tanh)
    }

    /// Compute this to the power `exponent`. The result is not specified if this is negative.
    pub fn pow(self, exponent: impl IntoVarying<'r, f32>) -> Self {
        self.binary(BinaryOp::Pow, exponent.into_varying(self.recorder))
    }

    /// Compute `self * y + z` with a single rounding.
    pub fn mul_add(self, y: impl IntoVarying<'r, f32>, z: impl IntoVarying<'r, f32>) -> Self {
        let (y, z) = (y.into_varying(self.recorder), z.into_varying(self.recorder));
        self.recorder.varying(Op::MulAdd(self.id, y.id, z.id))
    }

    /// Round towards zero and convert to an integer.
    ///
    /// Negative values wrap, as if they were converted to a signed integer first. The result
    /// is not specified if this is NaN or doesn't fit in a signed integer.
    pub fn to_u32(self) -> Varying<'r, u32> {
        self.recorder.varying(Op::Unary(UnaryOp::ToUint, self.id))
    }

    /// Round towards zero and convert to a signed integer.
    ///
    /// The result is not specified if this is NaN or doesn't fit in a signed integer.
    pub fn to_i32(self) -> Varying<'r, i32> {
        self.to_u32().to_i32()
    }
}

impl<'r> Varying<'r, bool> {
    /// Return elements of `if_true` where this is true, and `if_false` otherwise.
    pub fn select<T>(
        self,
        if_true: impl IntoVarying<'r, T>,
        if_false: impl IntoVarying<'r, T>,
    ) -> Varying<'r, T> {
        self.recorder.varying(Op::Select {
            condition: self.id,
            if_true: if_true.into_varying(self.recorder).id,
            if_false: if_false.into_varying(self.recorder).id,
        })
    }
}

impl BitAnd for Varying<'_, bool> {
    type Output = Self;

    fn bitand(self, other: Self) -> Self {
        self.binary(BinaryOp::And, other)
    }
}

impl<'r, T: Element> Uniform<'r, T> {
    /// Return whether this is greater than `other`.
    pub fn gt(self, other: T) -> Uniform<'r, bool> {
        self.binary(BinaryOp::Greater, self.recorder.constant(other))
    }
}

impl<'r, T> Uniform<'r, T> {
    /// Convert this to a [`Varying`] which has the same value in every thread.
    pub fn to_varying(self) -> Varying<'r, T> {
        self.into_varying(self.recorder)
    }
}

impl<'r> Uniform<'r, bool> {
    /// Return `if_true` if this is true, or `if_false` otherwise.
    pub fn select<T: Element>(self, if_true: Uniform<'r, T>, if_false: T) -> Uniform<'r, T> {
        let if_false = self.recorder.constant(if_false);
        self.recorder.uniform(Op::Select {
            condition: self.id,
            if_true: if_true.id,
            if_false: if_false.id,
        })
    }
}
