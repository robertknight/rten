//! Elementwise operations where the inputs or outputs are integers, using kernels which are written
//! using [`rten_gpu_kernel_ng`].

use rten_gpu::DataType;
use rten_gpu_kernel_ng::args::InputSlot;
use rten_gpu_kernel_ng::{Builder, Element, Expr, Fields, KernelTemplate, Slots, inputs, params};

use super::dims::{element_index, tensor_position};
use crate::options::{CompareOp, LogicalOp};
use crate::shape::MAX_DIMS;

inputs! {
    /// Input of [`Convert`].
    pub(crate) struct ConvertInputs<T> {
        pub a: T,
    }

    /// Inputs of kernels which combine pairs of elements.
    pub(crate) struct BinaryInputs<T> {
        pub a: T,
        pub b: T,
    }
}

params! {
    /// Shapes and strides are innermost first. Shapes are padded at the end with ones.
    pub(crate) struct ConvertParams {
        pub shape: [u32; MAX_DIMS],
        pub out_strides: [u32; MAX_DIMS],
        pub a_strides: [u32; MAX_DIMS],
    }

    /// Shapes and strides are described by [`ConvertParams`].
    pub(crate) struct BinaryParams {
        pub shape: [u32; MAX_DIMS],
        pub out_strides: [u32; MAX_DIMS],
        pub a_strides: [u32; MAX_DIMS],
        pub b_strides: [u32; MAX_DIMS],
    }
}

/// Convert each element, or copy it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Convert {
    /// Copy integers.
    CopyInts,

    /// Convert floats to integers, rounding towards zero.
    FloatToInt,
    IntToFloat,

    /// Return whether floats are NaN, as an integer.
    IsNan,

    /// Return whether floats are infinite, as an integer.
    IsInf,

    /// Return whether integers are zero, as an integer.
    IsZero,
}

impl Convert {
    /// Return the type of elements in the result.
    pub fn output_type(self) -> DataType {
        match self {
            Self::IntToFloat => DataType::Float32,
            Self::CopyInts | Self::FloatToInt | Self::IsNan | Self::IsInf | Self::IsZero => {
                DataType::Int32
            }
        }
    }

    #[cfg(test)]
    pub const ALL: [Convert; 6] = [
        Self::CopyInts,
        Self::FloatToInt,
        Self::IntToFloat,
        Self::IsNan,
        Self::IsInf,
        Self::IsZero,
    ];
}

impl KernelTemplate for Convert {
    const NAME: &'static str = "convert";
    type Inputs = ConvertInputs;
    type Params = ConvertParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<ConvertInputs>,
        p: Fields<'k, ConvertParams>,
    ) {
        let position = tensor_position(k, p.shape);
        let index = element_index(position, p.a_strides);
        let out_index = element_index(position, p.out_strides);
        let load_int = || load::<i32>(k, inputs.a, "a_value", index);
        let load_float = || load::<f32>(k, inputs.a, "a_value", index);
        let store_int = |value| k.output::<i32>().store(out_index, value);
        match self {
            Convert::CopyInts => store_int(load_int()),
            Convert::FloatToInt => store_int(load_float().to_i32()),
            Convert::IntToFloat => {
                let value = load_int().to_f32();
                k.output().store(out_index, value);
            }
            Convert::IsNan => {
                let x = load_float();
                store_int((!x.equals(x)).to_i32());
            }
            Convert::IsInf => store_int(load_float().abs().greater_than(f32::MAX).to_i32()),
            Convert::IsZero => store_int(load_int().equals(0).to_i32()),
        }
    }
}

/// Declare an input, and a variable which contains one of its elements.
fn load<'k, T: Element>(
    k: Builder<'k>,
    input: InputSlot,
    name: &str,
    index: Expr<'k, u32>,
) -> Expr<'k, T> {
    k.let_(name, k.typed_input(input).load(index))
}

/// Load a pair of elements from the inputs at a position.
fn load_pair<'k, T: Element>(
    k: Builder<'k>,
    inputs: Slots<BinaryInputs>,
    p: Fields<'k, BinaryParams>,
    position: [Expr<'k, u32>; MAX_DIMS],
) -> [Expr<'k, T>; 2] {
    [
        load(k, inputs.a, "a_value", element_index(position, p.a_strides)),
        load(k, inputs.b, "b_value", element_index(position, p.b_strides)),
    ]
}

/// Compare pairs of elements. The result is one where the comparison is true, and zero otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Compare {
    pub op: CompareOp,

    /// Whether the inputs are integers instead of floats.
    pub ints: bool,
}

impl KernelTemplate for Compare {
    const NAME: &'static str = "compare";
    type Inputs = BinaryInputs;
    type Params = BinaryParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<BinaryInputs>, p: Fields<'k, BinaryParams>) {
        let position = tensor_position(k, p.shape);
        let (is_less, is_equal) = if self.ints {
            let [x, y] = load_pair::<i32>(k, inputs, p, position);
            (x.less_than(y), x.equals(y))
        } else {
            let [x, y] = load_pair::<f32>(k, inputs, p, position);
            (x.less_than(y), x.equals(y))
        };
        let result = match self.op {
            CompareOp::Equal => is_equal,
            CompareOp::Less => is_less,
            CompareOp::LessOrEqual => is_less.or(is_equal),
        };
        let index = element_index(position, p.out_strides);
        k.output().store(index, result.to_i32());
    }
}

/// Combine pairs of integers, which are true if they are not zero.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Logical {
    pub op: LogicalOp,
}

impl KernelTemplate for Logical {
    const NAME: &'static str = "logical";
    type Inputs = BinaryInputs;
    type Params = BinaryParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<BinaryInputs>, p: Fields<'k, BinaryParams>) {
        let position = tensor_position(k, p.shape);
        let [x, y] = load_pair::<i32>(k, inputs, p, position).map(|value| !value.equals(0));
        let result = match self.op {
            LogicalOp::And => x.and(y),
            LogicalOp::Or => x.or(y),
            LogicalOp::Xor => !x.to_i32().equals(y.to_i32()),
        };
        let index = element_index(position, p.out_strides);
        k.output().store(index, result.to_i32());
    }
}
