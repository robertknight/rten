//! Operations which use the positions of elements, or load elements from positions that they
//! compute.

use rten_gpu::{TileOp, params};
use rten_tile::{Coord, IndexedInput, Input, KernelBuilder, Param, Recorder, Size, Stored, Tile};

use crate::kernels::MAX_DIMS;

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
fn diagonal_positions<'r>(r: &'r Recorder, col: Coord, row: Coord) -> [Tile<'r, u32>; 2] {
    // Add the number of rows to both, so that they aren't negative.
    [
        col.position(r) + r.size_value(r.param("rows")),
        row.position(r) + r.size_value(r.param("offset")),
    ]
}

/// Convert an index to a position in a dimension. Negative indices are relative to the end.
fn resolve_index<'r>(r: &'r Recorder, index: Tile<'r, i32>, size: Param) -> Tile<'r, u32> {
    let position = index.to_u32();
    // Adding the size to a negative value which was converted wraps to the position.
    let from_end = position + r.size_value(size);
    index.lt(0).select::<u32>(from_end, position)
}

/// Copy the elements of matrices on one side of a diagonal, and set the others to a constant.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Triangle {
    /// Copy the elements above the diagonal instead of below it.
    pub upper: bool,
}

impl TileOp for Triangle {
    const NAME: &'static str = "triangle";
    type Params = DiagonalParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let (rows, cols) = (r.param("rows"), r.param("cols"));
        let grid = k.grid([cols.into(), rows.into(), Size::LAUNCH]);
        let strides = [1.into(), cols.into(), rows * cols];
        let a = grid.input::<f32>("a", strides);
        let out = grid.output("result", strides);
        let [col, row, _] = grid.coords();
        let value = r.float_param(r.param("value"));
        out.store(|c| {
            let [position, diagonal] = diagonal_positions(r, col, row);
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

impl TileOp for FillDiagonal {
    const NAME: &'static str = "fill_diagonal";
    type Params = DiagonalParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let (rows, cols) = (r.param("rows"), r.param("cols"));
        let grid = k.grid([cols.into(), rows.into(), Size::from(1)]);
        let out = grid.output("result", [Size::from(1), cols.into(), 0.into()]);
        let [col, row, _] = grid.coords();
        let value = r.float_param(r.param("value"));
        out.store(|_| {
            let [position, diagonal] = diagonal_positions(r, col, row);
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

impl TileOp for Range {
    const NAME: &'static str = "range";
    type Params = RangeParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let grid = k.grid([Size::LAUNCH, 1.into(), 1.into()]);
        let out = grid.output("result", [1, 0, 0]);
        let [index, _, _] = grid.coords();
        let [start, step] = ["start", "step"].map(|name| r.float_param(r.param(name)));
        out.store(|_| index.position(r).to_f32().mul_add(step, start))
    }
}

/// Load each element from a position in one dimension that is given by another tensor.
///
/// Negative positions are relative to the end of the dimension.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GatherElements;

impl TileOp for GatherElements {
    const NAME: &'static str = "gather_elements";
    type Params = GatherElementsParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let grid = k.grid(r.param_array::<MAX_DIMS>("shape"));
        let strides = r.param_array::<MAX_DIMS>("a_strides").map(Size::from);
        let outer: Vec<_> = std::iter::zip(grid.coords(), strides).collect();
        let size = r.param("axis_size");
        let axis = [size.into(), r.param("axis_stride").into()];
        let a: IndexedInput<f32, 1> = grid.indexed_input("a", &outer, [axis]);
        let indices: Input<i32> = grid.input("indices", r.param_array("indices_strides"));
        let out = grid.output("result", r.param_array("out_strides"));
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

impl TileOp for OneHot {
    const NAME: &'static str = "one_hot";
    type Params = OneHotParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let depth = r.param("depth");
        let grid = k.grid([depth.into(), Size::LAUNCH, 1.into()]);
        let indices: Input<i32> = grid.input("indices", [0, 1, 0]);
        let out = grid.output("result", [Size::from(1), depth.into(), 0.into()]);
        let [col, _, _] = grid.coords();
        let [on, off] = ["on_value", "off_value"].map(|name| r.float_param(r.param(name)));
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

impl TileOp for ReverseSequence {
    const NAME: &'static str = "reverse_sequence";
    type Params = ReverseSequenceParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let [item_len, seq_len, batch] = ["item_len", "seq_len", "batch"].map(|name| r.param(name));
        let grid = k.grid([item_len, seq_len, batch]);
        let [element, time, item] = grid.coords();
        let a: IndexedInput<f32, 1> = grid.indexed_input(
            "a",
            &[(element, 1.into()), (item, r.param("batch_stride").into())],
            [[seq_len.into(), r.param("time_stride").into()]],
        );
        let lengths: Input<i32> = grid.input("lengths", [0, 0, 1]);
        let out = grid.output("result", [1.into(), item_len.into(), item_len * seq_len]);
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

impl TileOp for WindowSum {
    const NAME: &'static str = "window_sum";
    type Params = WindowSumParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let (item_len, len) = (r.param("item_len"), r.param("len"));
        let grid = k.grid([item_len.into(), len.into(), Size::LAUNCH]);
        let [element, position, outer] = grid.coords();
        let a: IndexedInput<f32, 1> = grid.indexed_input(
            "a",
            &[(element, 1.into()), (outer, item_len * len)],
            [[len.into(), item_len.into()]],
        );
        let out = grid.output("result", [1.into(), item_len.into(), item_len * len]);
        let [count, step, offset] =
            ["count", "step", "offset"].map(|name| r.size_value(r.param(name)));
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

/// Rotate pairs of elements in each vector, by angles whose cosines and sines are inputs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RotaryEmbedding {
    /// Rotate pairs of adjacent elements, instead of pairing elements in the first half of the
    /// rotated part of the vector with those in the second.
    pub interleaved: bool,
}

impl TileOp for RotaryEmbedding {
    const NAME: &'static str = "rotary_embedding";
    type Params = RotaryEmbeddingParams;

    fn record<'r>(&self, k: KernelBuilder<'r>) -> Stored<'r> {
        let r = k.recorder();
        let shape = r.param_array::<4>("shape");
        let grid = k.grid(shape);
        let [element, head, step, item] = grid.coords();
        let [stride, head_stride, step_stride, item_stride] = r.param_array("a_strides");
        let a: IndexedInput<f32, 1> = grid.indexed_input(
            "a",
            &[
                (head, head_stride.into()),
                (step, step_stride.into()),
                (item, item_stride.into()),
            ],
            [[shape[0].into(), stride.into()]],
        );
        let pairs = r.param("pairs");
        let [cos, sin] = [("cos", "cos_strides"), ("sin", "sin_strides")].map(|(name, strides)| {
            let [pair_stride, step_stride, item_stride] = r.param_array(strides);
            let outer = [(step, step_stride.into()), (item, item_stride.into())];
            let input: IndexedInput<f32, 1> =
                grid.indexed_input(name, &outer, [[pairs.into(), pair_stride.into()]]);
            input
        });
        let [size, heads, steps, _] = shape;
        let out = grid.output(
            "result",
            [1.into(), size.into(), size * heads, size * heads * steps],
        );

        out.store(|_| {
            let position = element.position(r);
            let pairs = r.size_value(pairs);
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
