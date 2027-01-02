//! Operations which use the positions of elements, or load elements from positions that they
//! compute. The kernels are written using [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{Builder, Expr, Fields, KernelTemplate, Slots, inputs, params};

use super::dims::{element_index, tensor_position};
use crate::shape::MAX_DIMS;

inputs! {
    /// Input of [`Triangle`].
    pub(crate) struct TriangleInputs<T> {
        pub a: T,
    }

    /// Inputs of [`GatherElements`].
    pub(crate) struct GatherElementsInputs<T> {
        pub a: T,
        pub indices: T,
    }

    /// Inputs of [`OneHot`].
    pub(crate) struct OneHotInputs<T> {
        pub indices: T,
    }

    /// Inputs of [`ReverseSequence`].
    pub(crate) struct ReverseSequenceInputs<T> {
        pub a: T,
        pub lengths: T,
    }

    /// Input of [`WindowSum`].
    pub(crate) struct WindowSumInputs<T> {
        pub a: T,
    }

    /// Inputs of [`RotaryEmbedding`].
    pub(crate) struct RotaryEmbeddingInputs<T> {
        pub a: T,
        pub cos: T,
        pub sin: T,
    }
}

params! {
    pub(crate) struct DiagonalParams {
        pub rows: u32,
        pub cols: u32,

        /// Column where the diagonal crosses the first row, plus `rows`.
        pub offset: u32,

        /// Value for elements which aren't copied by [`Triangle`], or for those selected by
        /// [`FillDiagonal`].
        pub value: f32,
    }

    pub(crate) struct RangeParams {
        pub start: f32,
        pub step: f32,
    }

    /// Shapes and strides are innermost first. Shapes are padded at the end with ones.
    pub(crate) struct GatherElementsParams {
        pub shape: [u32; MAX_DIMS],
        pub out_strides: [u32; MAX_DIMS],
        pub indices_strides: [u32; MAX_DIMS],

        /// Strides of the input, which are zero for the indexed dimension.
        pub a_strides: [u32; MAX_DIMS],

        /// Size and stride of the indexed dimension.
        pub axis_size: u32,
        pub axis_stride: u32,
    }

    pub(crate) struct OneHotParams {
        pub depth: u32,
        pub on_value: f32,
        pub off_value: f32,
    }

    pub(crate) struct ReverseSequenceParams {
        /// Number of elements for each time step.
        pub item_len: u32,
        pub seq_len: u32,
        pub time_stride: u32,
        pub batch_stride: u32,
    }

    pub(crate) struct WindowSumParams {
        /// Number of elements for each position in the summed dimension.
        pub item_len: u32,
        pub len: u32,

        /// Number of elements to add.
        pub count: u32,

        /// Distance between the elements to add.
        pub step: u32,

        /// Distance from the output's position to the first element to add.
        pub offset: u32,
    }

    pub(crate) struct RotaryEmbeddingParams {
        /// Size and strides of the dimensions of the input. The innermost is first.
        pub shape: [u32; 4],
        pub a_strides: [u32; 4],

        /// Number of pairs of elements to rotate in each vector.
        pub pairs: u32,

        /// Strides of the pairs, sequence and batch dimensions.
        pub cos_strides: [u32; 3],
        pub sin_strides: [u32; 3],
    }
}

/// Return the positions of an element relative to the first row of a matrix and to a diagonal.
///
/// These are equal for elements on the diagonal. The first is larger for elements above it.
fn diagonal_positions<'k>(
    p: Fields<'k, DiagonalParams>,
    col: Expr<'k, u32>,
    row: Expr<'k, u32>,
) -> [Expr<'k, u32>; 2] {
    // Add the number of rows to both, so that they aren't negative.
    [col + p.rows, row + p.offset]
}

/// Convert an index to a position in a dimension. Negative indices are relative to the end.
///
/// The result is outside of the dimension if the index is out of range.
fn resolve_index<'k>(index: Expr<'k, i32>, size: Expr<'k, u32>) -> Expr<'k, i32> {
    index.less_than(0).select(index + size.to_i32(), index)
}

/// Copy the elements of matrices on one side of a diagonal, and set the others to a constant.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Triangle {
    /// Copy the elements above the diagonal instead of below it.
    pub upper: bool,
}

impl KernelTemplate for Triangle {
    const NAME: &'static str = "triangle";
    type Inputs = TriangleInputs;
    type Params = DiagonalParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<TriangleInputs>,
        p: Fields<'k, DiagonalParams>,
    ) {
        let a = k.input(inputs.a);
        let output = k.output();
        let [col, row, matrix] = k.thread_position(["col", "row", "matrix"]);

        let index = k.let_("index", (matrix * p.rows + row) * p.cols + col);
        let x = k.let_("x", a.load(index));
        let [position, diagonal] = diagonal_positions(p, col, row);
        let is_outside = if self.upper {
            position.less_than(diagonal)
        } else {
            position.greater_than(diagonal)
        };
        output.store(index, is_outside.select(p.value, x));
    }
}

/// The elements of a matrix that [`FillDiagonal`] sets.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DiagonalPart {
    /// Elements on the diagonal.
    On,

    /// Elements on the diagonal or above it.
    Above,

    /// Elements on the diagonal or below it.
    Below,
}

/// Create a matrix which has the same value for elements on a diagonal, or on one side of it, and
/// is zero elsewhere.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FillDiagonal {
    pub part: DiagonalPart,
}

impl KernelTemplate for FillDiagonal {
    const NAME: &'static str = "fill_diagonal";
    type Inputs = ();
    type Params = DiagonalParams;

    fn record<'k>(&self, k: Builder<'k>, _: Slots<()>, p: Fields<'k, DiagonalParams>) {
        let output = k.output();
        let [col, row] = k.thread_position(["col", "row"]);

        let [position, diagonal] = diagonal_positions(p, col, row);
        let value = match self.part {
            DiagonalPart::On => position.equals(diagonal).select(p.value, 0.0),
            DiagonalPart::Above => position.less_than(diagonal).select(0.0, p.value),
            DiagonalPart::Below => position.greater_than(diagonal).select(0.0, p.value),
        };
        output.store(row * p.cols + col, value);
    }
}

/// Create a sequence of evenly spaced values.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Range;

impl KernelTemplate for Range {
    const NAME: &'static str = "range";
    type Inputs = ();
    type Params = RangeParams;

    fn record<'k>(&self, k: Builder<'k>, _: Slots<()>, p: Fields<'k, RangeParams>) {
        let output = k.output();
        let [i] = k.thread_position(["i"]);
        output.store(i, i.to_f32().mul_add(p.step, p.start));
    }
}

/// Load each element from a position in one dimension that is given by another tensor.
///
/// Negative positions are relative to the end of the dimension.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GatherElements;

impl KernelTemplate for GatherElements {
    const NAME: &'static str = "gather_elements";
    type Inputs = GatherElementsInputs;
    type Params = GatherElementsParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<GatherElementsInputs>,
        p: Fields<'k, GatherElementsParams>,
    ) {
        let a = k.input(inputs.a);
        let indices = k.typed_input::<i32>(inputs.indices);
        let output = k.output();
        let position = tensor_position(k, p.shape);

        let index = k.let_(
            "index",
            indices.load(element_index(position, p.indices_strides)),
        );
        let axis_position = k.let_(
            "axis_position",
            resolve_index(index, p.axis_size).clamp_index(p.axis_size),
        );
        let outer = element_index(position, p.a_strides);
        let value = k.let_("value", a.load(outer + axis_position * p.axis_stride));
        output.store(element_index(position, p.out_strides), value);
    }
}

/// Create a row for each index which has a different value at that position.
///
/// Negative indices are relative to the end of the row.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct OneHot;

impl KernelTemplate for OneHot {
    const NAME: &'static str = "one_hot";
    type Inputs = OneHotInputs;
    type Params = OneHotParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<OneHotInputs>, p: Fields<'k, OneHotParams>) {
        let indices = k.typed_input::<i32>(inputs.indices);
        let output = k.output();
        let [col, row] = k.thread_position(["col", "row"]);

        let index = k.let_("index", indices.load(row));
        let is_on = col.to_i32().equals(resolve_index(index, p.depth));
        output.store(row * p.depth + col, is_on.select(p.on_value, p.off_value));
    }
}

/// Reverse the first elements of each sequence in a batch. The number of elements is different for
/// each sequence.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ReverseSequence;

impl KernelTemplate for ReverseSequence {
    const NAME: &'static str = "reverse_sequence";
    type Inputs = ReverseSequenceInputs;
    type Params = ReverseSequenceParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<ReverseSequenceInputs>,
        p: Fields<'k, ReverseSequenceParams>,
    ) {
        let a = k.input(inputs.a);
        let lengths = k.typed_input::<i32>(inputs.lengths);
        let output = k.output();
        let [element, time, item] = k.thread_position(["element", "time", "item"]);

        let len = k.let_("len", lengths.load(item));
        let step = k.let_("step", time.to_i32());
        let source = step.less_than(len).select(len - 1 - step, step);
        let source = k.let_("source", source.clamp_index(p.seq_len));
        let index = item * p.batch_stride + source * p.time_stride + element;
        let x = k.let_("x", a.load(index));
        output.store((item * p.seq_len + time) * p.item_len + element, x);
    }
}

/// Add elements which are at or before each position in a dimension, and are the same distance apart.
/// Elements which are outside of the input are zero.
///
/// This computes one step of a cumulative sum.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WindowSum {
    /// Add elements after each position instead of before it.
    pub reverse: bool,
}

impl KernelTemplate for WindowSum {
    const NAME: &'static str = "window_sum";
    type Inputs = WindowSumInputs;
    type Params = WindowSumParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<WindowSumInputs>,
        p: Fields<'k, WindowSumParams>,
    ) {
        let a = k.input(inputs.a);
        let output = k.output();
        let [element, position, outer] = k.thread_position(["element", "position", "outer"]);

        let sum = k.var("sum", 0.0);
        k.for_("i", p.count, |i| {
            let distance = k.let_("distance", i * p.step + p.offset).to_i32();
            let source = if self.reverse {
                position.to_i32() + distance
            } else {
                position.to_i32() - distance
            };
            let source = k.let_("source", source);
            let is_inside = (source.greater_than(-1)).and(source.less_than(p.len.to_i32()));
            k.if_(is_inside, || {
                let row = outer * p.len + source.clamp_index(p.len);
                sum.add_assign(k.let_("x", a.load(row * p.item_len + element)));
            });
        });
        output.store((outer * p.len + position) * p.item_len + element, sum);
    }
}

/// Rotate pairs of elements in each vector, by angles whose cosines and sines are inputs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RotaryEmbedding {
    /// Rotate pairs of adjacent elements, instead of pairing elements in the first half of the
    /// rotated part of the vector with those in the second.
    pub interleaved: bool,
}

impl KernelTemplate for RotaryEmbedding {
    const NAME: &'static str = "rotary_embedding";
    type Inputs = RotaryEmbeddingInputs;
    type Params = RotaryEmbeddingParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<RotaryEmbeddingInputs>,
        p: Fields<'k, RotaryEmbeddingParams>,
    ) {
        let [a, cos, sin] = [inputs.a, inputs.cos, inputs.sin].map(|slot| k.input(slot));
        let output = k.output();
        let [element, head, outer] = k.thread_position(["element", "head", "outer"]);
        let [size, heads, seq_len, _] = p.shape;
        let step = k.let_("step", outer % seq_len);
        let item = k.let_("item", outer / seq_len);

        let [stride, head_stride, step_stride, item_stride] = p.a_strides;
        let row = k.let_(
            "row",
            head * head_stride + step * step_stride + item * item_stride,
        );
        let x = k.let_("x", a.load(row + element * stride));
        let result = k.var("result", x);
        let n_rotated = p.pairs * 2;
        k.if_(element.less_than(n_rotated), || {
            // Find the pair, and the other element in it.
            let (pair, other, is_first) = if self.interleaved {
                let pair = k.let_("pair", element / 2);
                (pair, pair * 2 + (element + 1) % 2, (element % 2).equals(0))
            } else {
                let pair = k.let_("pair", element % p.pairs);
                let other = (element + p.pairs) % n_rotated;
                (pair, other, element.less_than(p.pairs))
            };
            let y = k.let_("y", a.load(row + other * stride));
            let [cos, sin] = [
                ("cos_value", cos, p.cos_strides),
                ("sin_value", sin, p.sin_strides),
            ]
            .map(|(name, input, [pair_stride, step_stride, item_stride])| {
                let index = pair * pair_stride + step * step_stride + item * item_stride;
                k.let_(name, input.load(index))
            });
            result.set(x * cos + is_first.select(-y, y) * sin);
        });
        output.store((outer * heads + head) * size + element, result);
    }
}
