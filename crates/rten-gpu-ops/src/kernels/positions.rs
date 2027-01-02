//! Operations which use the positions of elements, or load elements from positions that they
//! compute.

use rten_gpu_kernel::grid::{Coord, IndexedInput};
use rten_gpu_kernel::{
    Fields, Input, KernelBuilder, KernelTemplate, NoInputs, Param, Recorder, Size, Slots, Stored,
    Varying, inputs, params,
};

use super::old_elementwise::UnaryInputs;
use crate::shape::MAX_DIMS;

inputs! {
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

    /// Inputs of [`ScatterElements`] and [`ScatterNd`].
    pub(crate) struct ScatterInputs<T> {
        pub indices: T,
        pub updates: T,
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
        pub batch: u32,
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

    /// Shapes and strides are innermost first. Shapes are padded at the end with ones.
    pub(crate) struct ScatterElementsParams {
        /// Shape of the indices and updates.
        pub shape: [u32; MAX_DIMS],
        pub indices_strides: [u32; MAX_DIMS],
        pub updates_strides: [u32; MAX_DIMS],

        /// Strides of the output, which are zero for the indexed dimension.
        pub out_strides: [u32; MAX_DIMS],

        /// Size and stride of the output's indexed dimension.
        pub axis_size: u32,
        pub axis_stride: u32,
    }

    pub(crate) struct ScatterNdParams {
        /// Number of elements to replace for each index.
        pub slice_len: u32,

        /// Sizes and strides of the output's indexed dimensions, outermost first. Only the first
        /// [`ScatterNd::index_len`] entries are used.
        pub sizes: [u32; MAX_DIMS],
        pub strides: [u32; MAX_DIMS],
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
fn diagonal_positions<'r>(
    r: &'r Recorder,
    p: Fields<DiagonalParams>,
    col: Coord,
    row: Coord,
) -> [Varying<'r, u32>; 2] {
    // Add the number of rows to both, so that they aren't negative.
    [
        col.position(r) + r.param(p.rows),
        row.position(r) + r.param(p.offset),
    ]
}

/// Convert an index to a position in a dimension. Negative indices are relative to the end.
fn resolve_index<'r>(
    r: &'r Recorder,
    index: Varying<'r, i32>,
    size: Param<u32>,
) -> Varying<'r, u32> {
    let position = index.to_u32();
    // Adding the size to a negative value which was converted wraps to the position.
    let from_end = position + r.param(size);
    index.lt(0).select::<u32>(from_end, position)
}

/// Copy the elements of matrices on one side of a diagonal, and set the others to a constant.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Triangle {
    /// Copy the elements above the diagonal instead of below it.
    pub upper: bool,
}

impl KernelTemplate for Triangle {
    const NAME: &'static str = "triangle";
    type Inputs = UnaryInputs;
    type Params = DiagonalParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let (rows, cols) = (p.rows, p.cols);
        let grid = k.grid([cols.into(), rows.into(), Size::LAUNCH]);
        let strides = [1.into(), cols.into(), rows * cols];
        let a = grid.input::<f32>(inputs.a, strides);
        let out = grid.output(strides);
        let [col, row, _] = grid.coords();
        let value = r.param(p.value);
        out.store(|c| {
            let [position, diagonal] = diagonal_positions(r, p, col, row);
            let is_outside = if self.upper {
                position.lt(diagonal)
            } else {
                position.gt(diagonal)
            };
            is_outside.select(value, a.load(c))
        })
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
    type Inputs = NoInputs;
    type Params = DiagonalParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        _: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let (rows, cols) = (p.rows, p.cols);
        let grid = k.grid([cols.into(), rows.into(), Size::from(1)]);
        let out = grid.output([Size::from(1), cols.into(), 0.into()]);
        let [col, row, _] = grid.coords();
        let value = r.param(p.value);
        out.store(|_| {
            let [position, diagonal] = diagonal_positions(r, p, col, row);
            match self.part {
                DiagonalPart::On => position.eq(diagonal).select::<f32>(value, 0.0),
                DiagonalPart::Above => position.lt(diagonal).select::<f32>(0.0, value),
                DiagonalPart::Below => position.gt(diagonal).select::<f32>(0.0, value),
            }
        })
    }
}

/// Create a sequence of evenly spaced values.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Range;

impl KernelTemplate for Range {
    const NAME: &'static str = "range";
    type Inputs = NoInputs;
    type Params = RangeParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        _: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let grid = k.grid([Size::LAUNCH, 1.into(), 1.into()]);
        let out = grid.output([1, 0, 0]);
        let [index, _, _] = grid.coords();
        let [start, step] = [p.start, p.step].map(|param| r.param(param));
        out.store(|_| index.position(r).to_f32().mul_add(step, start))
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

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let grid = k.grid(p.shape);
        let strides = p.a_strides.map(Size::from);
        let outer: Vec<_> = std::iter::zip(grid.coords(), strides).collect();
        let size = p.axis_size;
        let axis = [size.into(), p.axis_stride.into()];
        let a: IndexedInput<f32, 1> = grid.indexed_input(inputs.a, &outer, [axis]);
        let indices: Input<i32> = grid.input(inputs.indices, p.indices_strides);
        let out = grid.output(p.out_strides);
        out.store(|c| {
            let position = resolve_index(r, indices.load(c), size);
            a.load_clamped([position])
        })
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

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let depth = p.depth;
        let grid = k.grid([depth.into(), Size::LAUNCH, 1.into()]);
        let indices: Input<i32> = grid.input(inputs.indices, [0, 1, 0]);
        let out = grid.output([Size::from(1), depth.into(), 0.into()]);
        let [col, _, _] = grid.coords();
        let [on, off] = [p.on_value, p.off_value].map(|param| r.param(param));
        out.store(|c| {
            let position = resolve_index(r, indices.load(c), depth);
            col.position(r).eq(position).select::<f32>(on, off)
        })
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

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let [item_len, seq_len, batch] = [p.item_len, p.seq_len, p.batch];
        let grid = k.grid([item_len, seq_len, batch]);
        let [element, time, item] = grid.coords();
        let a: IndexedInput<f32, 1> = grid.indexed_input(
            inputs.a,
            &[(element, 1.into()), (item, p.batch_stride.into())],
            [[seq_len.into(), p.time_stride.into()]],
        );
        let lengths: Input<i32> = grid.input(inputs.lengths, [0, 0, 1]);
        let out = grid.output([1.into(), item_len.into(), item_len * seq_len]);
        out.store(|c| {
            let time = time.position(r);
            let len = lengths.load(c).to_u32();
            let reversed = len - 1 - time;
            let time = time.lt(len).select::<u32>(reversed, time);
            a.load_clamped([time])
        })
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
    type Inputs = UnaryInputs;
    type Params = WindowSumParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let (item_len, len) = (p.item_len, p.len);
        let grid = k.grid([item_len.into(), len.into(), Size::LAUNCH]);
        let [element, position, outer] = grid.coords();
        let a: IndexedInput<f32, 1> = grid.indexed_input(
            inputs.a,
            &[(element, 1.into()), (outer, item_len * len)],
            [[len.into(), item_len.into()]],
        );
        let out = grid.output([1.into(), item_len.into(), item_len * len]);
        let [count, step, offset] = [p.count, p.step, p.offset].map(|param| r.param(param));
        out.store(|_| {
            let position = position.position(r);
            r.sum_over(count, |k| {
                let distance = k * step + offset;
                let position = if self.reverse {
                    position + distance
                } else {
                    // Positions before the start wrap, so they are outside of the input.
                    position - distance
                };
                a.load_or([position], 0.)
            })
        })
    }
}

/// Replace elements of the output, whose positions in one dimension are given by a tensor. Other
/// elements are not changed.
///
/// Negative positions are relative to the end of the dimension. Updates whose position is out of
/// range are ignored.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ScatterElements;

impl KernelTemplate for ScatterElements {
    const NAME: &'static str = "scatter_elements";
    type Inputs = ScatterInputs;
    type Params = ScatterElementsParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let grid = k.grid(p.shape);
        let indices: Input<i32> = grid.input(inputs.indices, p.indices_strides);
        let updates: Input = grid.input(inputs.updates, p.updates_strides);
        let strides = p.out_strides.map(Size::from);
        let outer: Vec<_> = std::iter::zip(grid.coords(), strides).collect();
        let size = p.axis_size;
        let out = grid.indexed_output(&outer, &[[size.into(), p.axis_stride.into()]]);
        out.store(|c| {
            let position = resolve_index(r, indices.load(c), size);
            (vec![position], updates.load(c))
        })
    }
}

/// Replace slices of the output, whose positions in the first dimensions are given by a tensor.
/// Other elements are not changed.
///
/// Negative positions are relative to the end of the dimension. Slices whose position is out of
/// range are ignored.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ScatterNd {
    /// Number of dimensions which are indexed. This is at most [`MAX_DIMS`].
    pub index_len: usize,
}

impl KernelTemplate for ScatterNd {
    const NAME: &'static str = "scatter_nd";
    type Inputs = ScatterInputs;
    type Params = ScatterNdParams;

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let slice_len = p.slice_len;
        let grid = k.grid([slice_len.into(), Size::LAUNCH, 1.into()]);
        let [element, update, _] = grid.coords();
        let index_len = Size::from(self.index_len as u32);
        let indices: IndexedInput<i32, 1> = grid.indexed_input(
            inputs.indices,
            &[(update, index_len)],
            [[index_len, 1.into()]],
        );
        let updates: Input =
            grid.input(inputs.updates, [Size::from(1), slice_len.into(), 0.into()]);
        let sizes = &p.sizes[..self.index_len];
        let dims: Vec<_> = std::iter::zip(sizes, p.strides)
            .map(|(size, stride)| [(*size).into(), stride.into()])
            .collect();
        let out = grid.indexed_output(&[(element, 1.into())], &dims);
        out.store(|c| {
            let positions = sizes.iter().enumerate().map(|(i, size)| {
                let index = indices.load_clamped([r.constant(i as u32).to_varying()]);
                resolve_index(r, index, *size)
            });
            (positions.collect(), updates.load(c))
        })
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

    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r> {
        let r = k.recorder();
        let shape = p.shape;
        let grid = k.grid(shape);
        let [element, head, step, item] = grid.coords();
        let [stride, head_stride, step_stride, item_stride] = p.a_strides;
        let a: IndexedInput<f32, 1> = grid.indexed_input(
            inputs.a,
            &[
                (head, head_stride.into()),
                (step, step_stride.into()),
                (item, item_stride.into()),
            ],
            [[shape[0].into(), stride.into()]],
        );
        let pairs = p.pairs;
        let [cos, sin] =
            [(inputs.cos, p.cos_strides), (inputs.sin, p.sin_strides)].map(|(slot, strides)| {
                let [pair_stride, step_stride, item_stride] = strides;
                let outer = [(step, step_stride.into()), (item, item_stride.into())];
                let input: IndexedInput<f32, 1> =
                    grid.indexed_input(slot, &outer, [[pairs.into(), pair_stride.into()]]);
                input
            });
        let [size, heads, steps, _] = shape;
        let out = grid.output([1.into(), size.into(), size * heads, size * heads * steps]);

        out.store(|_| {
            let position = element.position(r);
            let pairs = r.param(pairs);
            // Find the pair, and the other element in it.
            let (pair, is_first, other) = if self.interleaved {
                let is_first = (position % 2).eq(0);
                let other = is_first.select::<u32>(position + 1, position - 1);
                (position / 2, is_first, other)
            } else {
                let is_first = position.lt(pairs);
                let pair = is_first.select::<u32>(position, position - pairs);
                let other = is_first.select::<u32>(position + pairs, pair);
                (pair, is_first, other)
            };
            let x = a.load_clamped([position]);
            let y = a.load_clamped([other]);
            let y = is_first.select::<f32>(-y, y);
            let rotated = x * cos.load_clamped([pair]) + y * sin.load_clamped([pair]);
            let is_rotated = position.lt(pairs + pairs);
            is_rotated.select::<f32>(rotated, x)
        })
    }
}
