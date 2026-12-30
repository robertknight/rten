//! Types of elements that kernels can use.

use crate::args::params::Param;
use crate::ir::{ElementType, Literal, Op};

pub use crate::value::IntoVarying;

/// Types of elements that kernels can use.
pub trait Element: Copy {
    /// The type of buffers that contain these elements, if supported.
    #[doc(hidden)]
    #[allow(private_interfaces)]
    const BUFFER: Option<ElementType> = None;

    #[doc(hidden)]
    #[allow(private_interfaces)]
    fn literal(self) -> Literal;
}

macro_rules! impl_element {
    ($type:ty, $variant:ident $(, $buffer:ident)?) => {
        impl Element for $type {
            $(
                #[allow(private_interfaces)]
                const BUFFER: Option<ElementType> = Some(ElementType::$buffer);
            )?

            #[allow(private_interfaces)]
            fn literal(self) -> Literal {
                Literal::$variant(self)
            }
        }
    };
}
impl_element!(f32, F32, F32);
impl_element!(i32, I32, I32);
impl_element!(u32, U32);
impl_element!(bool, Bool);

/// Types that support arithmetic.
pub trait Number: Element {}

impl Number for f32 {}
impl Number for u32 {}

/// Types of values that a [`Param`] can contain.
pub trait ParamValue: Element {
    /// Return the operation which reads a parameter.
    #[doc(hidden)]
    #[allow(private_interfaces)]
    fn read(param: Param<Self>) -> Op;
}

impl ParamValue for f32 {
    #[allow(private_interfaces)]
    fn read(param: Param<f32>) -> Op {
        Op::FloatParam(param)
    }
}

impl ParamValue for u32 {
    #[allow(private_interfaces)]
    fn read(param: Param<u32>) -> Op {
        Op::Size(Box::new(param.into()))
    }
}

/// Types of values which have an order.
pub trait Ordered: Element {}

impl Ordered for f32 {}
impl Ordered for i32 {}
impl Ordered for u32 {}
