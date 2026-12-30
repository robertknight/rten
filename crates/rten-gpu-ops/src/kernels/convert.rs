//! Elementwise operations where the inputs or outputs are integers.

use rten_gpu::{DataType, KernelTemplate};
use rten_gpu_kernel::element::{Element, Ordered};
use rten_gpu_kernel::grid::Grid;
use rten_gpu_kernel::{Fields, Input, KernelBuilder, Slots, Stored, Varying};

use super::elementwise::{BinaryInputs, ElementwiseParams, UnaryInputs};
use crate::elementwise::{CompareOp, LogicalOp};
use crate::ops::MAX_DIMS;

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
    type Inputs = UnaryInputs;
    type Params = ElementwiseParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        match self {
            Convert::CopyInts => record_convert::<i32, i32>(k, inputs, p, |x| x),
            Convert::FloatToInt => record_convert::<f32, i32>(k, inputs, p, |x| x.to_i32()),
            Convert::IntToFloat => record_convert::<i32, f32>(k, inputs, p, |x| x.to_f32()),
            Convert::IsNan => record_convert::<f32, i32>(k, inputs, p, |x| x.eq(x).select(0, 1)),
            Convert::IsInf => {
                record_convert::<f32, i32>(k, inputs, p, |x| x.abs().gt(f32::MAX).select(1, 0))
            }
            Convert::IsZero => record_convert::<i32, i32>(k, inputs, p, |x| x.eq(0).select(1, 0)),
        }
    }
}

/// Record a kernel which applies `f` to each element.
fn record_convert<A: Element, B: Element>(
    k: KernelBuilder<'_>,
    inputs: Slots<UnaryInputs>,
    p: Fields<ElementwiseParams>,
    f: fn(Varying<A>) -> Varying<B>,
) -> Stored<'_> {
    let grid = k.grid(p.shape);
    let a = grid.input(inputs.a, p.a_strides);
    let out = grid.output(p.out_strides);
    out.store(|c| f(a.load(c)))
}

/// Compare pairs of elements. The result is one where the comparison is true, and zero otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Compare {
    pub op: CompareOp,

    /// Whether the inputs are integers instead of floats.
    pub ints: bool,
}

impl Compare {
    fn record_with_type<'r, T: Ordered>(
        &self,
        inputs: Slots<BinaryInputs>,
        p: Fields<ElementwiseParams>,
        grid: Grid<'r, MAX_DIMS>,
    ) -> Stored<'r> {
        let a: Input<T> = grid.input(inputs.a, p.a_strides);
        let b: Input<T> = grid.input(inputs.b, p.b_strides);
        let out = grid.output(p.out_strides);
        out.store(|c| {
            let (x, y) = (a.load(c), b.load(c));
            let is_equal = || x.eq(y).select::<i32>(1, 0);
            match self.op {
                CompareOp::Equal => is_equal(),
                CompareOp::Less => x.lt(y).select(1, 0),
                CompareOp::LessOrEqual => x.lt(y).select(1, is_equal()),
            }
        })
    }
}

impl KernelTemplate for Compare {
    const NAME: &'static str = "compare";
    type Inputs = BinaryInputs;
    type Params = ElementwiseParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let grid = k.grid(p.shape);
        if self.ints {
            self.record_with_type::<i32>(inputs, p, grid)
        } else {
            self.record_with_type::<f32>(inputs, p, grid)
        }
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
    type Params = ElementwiseParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let grid = k.grid(p.shape);
        let a: Input<i32> = grid.input(inputs.a, p.a_strides);
        let b: Input<i32> = grid.input(inputs.b, p.b_strides);
        let out = grid.output(p.out_strides);
        out.store(|c| {
            let x_is_false = a.load(c).eq(0);
            let y_is_false = b.load(c).eq(0);
            let y = y_is_false.select::<i32>(0, 1);
            match self.op {
                LogicalOp::And => x_is_false.select(0, y),
                LogicalOp::Or => x_is_false.select(y, 1),
                LogicalOp::Xor => x_is_false.select(y, y_is_false.select::<i32>(1, 0)),
            }
        })
    }
}
