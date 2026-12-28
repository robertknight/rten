//! Types for writing kernels, which record the operations that are applied to them.

use std::cell::{Cell, RefCell, RefMut};
use std::marker::PhantomData;
use std::ops::{Add, BitAnd, Div, Mul, Neg, Rem, Sub};

use crate::ir::{
    Access, BinaryOp, Buffer, Coord, ElementType, Extent, Kernel, Kind, Literal, Loads, Loop,
    LoopBody, MatMul, Matrices, Op, Param, ReduceOp, Split, StoreValue, UnaryOp, Value, ValueId,
};
use crate::size::Size;

/// Types of elements in tiles.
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

/// Types of values which have an order.
pub trait Ordered: Element {}

impl Ordered for f32 {}
impl Ordered for i32 {}
impl Ordered for u32 {}

/// Records the operations that a kernel uses.
///
/// This is passed to the function which describes a kernel. See [`Kernel::record`].
#[derive(Default)]
pub struct Recorder {
    // Values refer to the recorder, so that operators can add to it. Fields are in cells because
    // many values exist at once, so these references are shared.
    values: RefCell<Vec<Value>>,
    inputs: RefCell<Vec<Buffer>>,
    output: RefCell<Option<Buffer>>,
    loops: RefCell<Vec<Loop>>,
    row_value: Cell<Option<ValueId>>,

    /// What the kernel computes. This is set by `rows`, `grid` or `matrices`.
    kind: RefCell<Option<Kind>>,

    /// Index in `loops` of the innermost loop which is being recorded, or `None` outside of loops.
    current_loop: Cell<Option<usize>>,

    /// The values stored by the current loop.
    stored: RefCell<Vec<StoreValue>>,
}

impl Kernel {
    /// Record the operations used by a kernel.
    ///
    /// The kernel should write every element of its output. Any elements not written by the kernel
    /// will have whatever value they had before the kernel ran.
    ///
    /// Panics if the kernel is invalid.
    pub fn record(f: impl FnOnce(&Recorder)) -> Kernel {
        let recorder = Recorder::default();
        f(&recorder);
        let output = recorder.output.into_inner().expect("kernel has no output");
        let row_value = recorder.row_value.get();
        assert!(
            output.access != Access::RowValue || row_value.is_some(),
            "kernel doesn't store anything"
        );
        // Outputs are declared using types that are returned by methods which set this.
        let kind = recorder.kind.into_inner().expect("kernel has no kind");
        let mut kernel = Kernel {
            kind,
            values: recorder.values.into_inner(),
            inputs: recorder.inputs.into_inner(),
            output,
            loops: recorder.loops.into_inner(),
            row_value,
            divisors: Vec::new(),
        };
        let uses = kernel.find_uses();
        let mut divisors = Vec::new();
        for id in kernel.divisors() {
            match &kernel.values[id].op {
                Op::Literal(Literal::U32(value)) if *value != 0 => {}
                // Launches fail if the value of a size is zero.
                Op::Size(size) => {
                    if !uses[id].is_empty() && !divisors.contains(&**size) {
                        divisors.push(**size);
                    }
                }
                _ => panic!("integers can only be divided by sizes and non-zero constants"),
            }
        }
        kernel.divisors = divisors;
        for index in 0..kernel.inputs.len() {
            kernel.inputs[index].loads = kernel.find_loads(index);
        }
        kernel
    }
}

impl Recorder {
    /// Record what the kernel computes.
    ///
    /// Panics if this has already been set.
    pub(crate) fn set_kind(&self, kind: Kind) {
        let mut current = self.kind.borrow_mut();
        match (&*current, &kind) {
            (None, _) => *current = Some(kind),
            (Some(Kind::Rows), Kind::Rows) => {
                panic!("kernels can only have one length of row")
            }
            (Some(Kind::Grid { .. }), Kind::Grid { .. }) => {
                panic!("kernels can only have one grid")
            }
            (Some(Kind::Matrices(_)), Kind::Matrices(_)) => {
                panic!("kernels can only compute one matrix")
            }
            (Some(previous), _) => panic!(
                "kernels can't compute both {} and {}",
                previous.name(),
                kind.name()
            ),
        }
    }

    /// Return the matrices that the kernel computes.
    ///
    /// Panics if it computes something else.
    fn matrices_mut(&self) -> RefMut<'_, Matrices> {
        RefMut::map(self.kind.borrow_mut(), |kind| match kind {
            Some(Kind::Matrices(matrices)) => matrices,
            _ => panic!("kernel doesn't compute matrices"),
        })
    }

    /// Return the shape of the batch of matrices that the kernel computes, innermost dimension
    /// first.
    ///
    /// Panics if the kernel doesn't compute matrices.
    pub(crate) fn batch_shape(&self) -> Vec<Param> {
        self.matrices_mut().batch_shape.clone()
    }

    /// Set the matrix multiplication that computes the output.
    ///
    /// Panics if there already is one, or if the kernel computes scores which it doesn't use.
    pub(crate) fn set_matmul(&self, matmul: MatMul) {
        let is_softmax = matches!(
            self.loops.borrow()[matmul.left].body,
            LoopBody::Softmax { .. }
        );
        let mut matrices = self.matrices_mut();
        assert!(
            is_softmax || matrices.scores.is_none(),
            "scores can only be used by a softmax"
        );
        let previous = matrices.matmul.replace(matmul);
        assert!(
            previous.is_none(),
            "kernels can only have one matrix multiplication"
        );
    }

    /// Set the matrix multiplication that computes scores for a softmax. Panics if there already
    /// is one.
    pub(crate) fn set_scores(&self, matmul: MatMul) {
        let previous = self.matrices_mut().scores.replace(matmul);
        assert!(previous.is_none(), "kernels can only compute scores once");
    }

    /// Call `f` with the shape and splits of the grid that the kernel computes.
    ///
    /// Panics if it computes something else.
    fn with_grid<R>(&self, f: impl FnOnce(&[Size], &mut Vec<Split>) -> R) -> R {
        match &mut *self.kind.borrow_mut() {
            Some(Kind::Grid { shape, splits }) => f(shape, splits),
            _ => panic!("kernel doesn't compute a grid"),
        }
    }

    /// Record that a dimension of the grid contains part of several dimensions, and return the
    /// index of the split.
    pub(crate) fn add_split(&self, split: Split) -> usize {
        self.with_grid(|_, splits| {
            splits.push(split);
            splits.len() - 1
        })
    }

    /// Return the split with a given index.
    pub(crate) fn split(&self, index: usize) -> Split {
        self.with_grid(|_, splits| splits[index].clone())
    }

    /// Check that an output uses each dimension of the grid, unless its size is one.
    ///
    /// `used` contains the coordinates that determine where elements are stored.
    pub(crate) fn check_covers_grid(&self, used: &[Coord]) {
        self.with_grid(|shape, splits| {
            for (dim, size) in shape.iter().enumerate() {
                let is_split = splits.iter().enumerate().any(|(index, split)| {
                    let mut parts = 0..=split.shape.len();
                    split.dim == dim
                        && parts.all(|part| used.contains(&Coord::Part { split: index, part }))
                });
                assert!(
                    size.as_constant() == Some(1) || used.contains(&Coord::Grid(dim)) || is_split,
                    "output doesn't use dimension {dim} of the grid"
                );
            }
        });
    }

    /// Return the loop with a given index, if it has been recorded.
    pub(crate) fn loop_info(&self, index: usize) -> Option<Loop> {
        self.loops.borrow().get(index).cloned()
    }

    /// Check that code inside a loop is being recorded.
    pub(crate) fn check_in_loop(&self) {
        assert!(
            self.current_loop.get().is_some(),
            "tiles can only be used inside loops"
        );
    }

    /// Store a value in the output for each iteration of the current loop.
    pub(crate) fn store(&self, value: StoreValue) {
        self.check_scope(value.value);
        self.stored.borrow_mut().push(value);
    }

    /// Check that a value can be used by the code which is being recorded.
    pub(crate) fn check_scope(&self, id: ValueId) {
        let parent = self.values.borrow()[id].parent;
        let mut current = self.current_loop.get();
        let loops = self.loops.borrow();
        while current != parent
            && let Some(index) = current
        {
            current = loops[index].parent;
        }
        assert!(
            current == parent,
            "value was used outside of the loop which created it"
        );
    }

    pub(crate) fn push(&self, op: Op, parent: Option<usize>) -> ValueId {
        for operand in op.operands() {
            self.check_scope(operand);
        }
        let mut values = self.values.borrow_mut();
        let value = Value { op, parent };
        // Reuse identical values. This is possible because inputs are never modified.
        if let Some(id) = values.iter().position(|other| *other == value) {
            return id;
        }
        values.push(value);
        values.len() - 1
    }

    pub(crate) fn scalar<T>(&self, op: Op) -> Scalar<'_, T> {
        // Scalars that are created in a loop don't depend on tiles, but are only visible there.
        Scalar {
            recorder: self,
            id: self.push(op, self.current_loop.get()),
            element: PhantomData,
        }
    }

    pub(crate) fn tile<T>(&self, op: Op) -> Tile<'_, T> {
        self.check_in_loop();
        let parent = self.current_loop.get();
        Tile {
            recorder: self,
            id: self.push(op, parent),
            element: PhantomData,
        }
    }

    /// Return a parameter with a given name.
    pub fn param(&self, name: &'static str) -> Param {
        Param { name, index: None }
    }

    /// Return the elements of a parameter which is an array.
    pub fn param_array<const N: usize>(&self, name: &'static str) -> [Param; N] {
        std::array::from_fn(|i| Param {
            name,
            index: Some(i),
        })
    }

    /// Return the value of a parameter, or a size which is calculated from parameters.
    pub fn size_value(&self, size: impl Into<Size>) -> Scalar<'_, u32> {
        self.scalar(Op::Size(Box::new(size.into().known())))
    }

    /// Return the value of a parameter which is a float.
    pub fn float_param(&self, param: Param) -> Scalar<'_, f32> {
        self.scalar(Op::FloatParam(param))
    }

    /// Return a value that is known when recording the kernel.
    pub fn constant<T: Element>(&self, value: T) -> Scalar<'_, T> {
        self.scalar(Op::Literal(value.literal()))
    }

    /// Return the offset for a position in outer dimensions, given their sizes and strides.
    pub(crate) fn outer_start<'r>(
        &'r self,
        mut index: Scalar<'r, u32>,
        dims: &[[Param; 2]],
    ) -> Scalar<'r, u32> {
        let mut start = None;
        for [size, stride] in dims {
            let size = self.size_value(*size);
            let offset = index % size * self.size_value(*stride);
            start = Some(start.map_or(offset, |start| start + offset));
            index = index / size;
        }
        start.unwrap_or_else(|| self.constant(0))
    }

    pub(crate) fn add_input<T: Element>(&self, name: &'static str, access: Access) -> Input<'_, T> {
        assert!(
            self.current_loop.get().is_none(),
            "inputs must be declared outside of loops"
        );
        let mut inputs = self.inputs.borrow_mut();
        let element = T::BUFFER.expect("inputs can't contain this type");
        inputs.push(Buffer {
            name,
            element,
            // This is replaced after recording the kernel.
            loads: Loads::None,
            access,
        });
        Input {
            recorder: self,
            index: inputs.len() - 1,
            element: PhantomData,
        }
    }

    pub(crate) fn add_output<T: Element>(
        &self,
        name: &'static str,
        access: Access,
    ) -> Output<'_, T> {
        assert!(
            self.current_loop.get().is_none(),
            "outputs must be declared outside of loops"
        );
        let previous = self.output.borrow_mut().replace(Buffer {
            name,
            element: T::BUFFER.expect("outputs can't contain this type"),
            loads: Loads::None,
            access,
        });
        assert!(previous.is_none(), "kernels can only have one output");
        Output {
            recorder: self,
            element: PhantomData,
        }
    }

    /// Declare that the kernel computes rows of a given length. Each workgroup computes one row.
    pub fn rows(&self, row_len: Param) -> Rows<'_> {
        self.set_kind(Kind::Rows);
        Rows {
            recorder: self,
            row_len,
        }
    }

    /// Declare that the kernel computes each element of a grid independently.
    ///
    /// `shape` contains the size of each dimension, innermost first.
    pub fn grid<const N: usize>(&self, shape: [impl Into<Size>; N]) -> Grid<'_, N> {
        assert!(N >= 3, "grids must have at least 3 dimensions");
        let shape = shape.map(|size| size.into());
        let shape = Vec::from_iter((0..N).map(|dim| shape[dim].for_dim(dim)));
        let is_valid = |dim: usize| dim < 2 || dim == N - 1 || !shape[dim].is_launch();
        assert!(
            (0..N).all(is_valid),
            "the size of the launch can only be used for the first two dimensions and the last one"
        );
        self.set_kind(Kind::Grid {
            shape,
            splits: Vec::new(),
        });
        Grid { recorder: self }
    }
}

/// Return pairs of the size and stride of each dimension.
pub(crate) fn zip_dims(shape: &[Param], strides: &[Param]) -> Vec<[Param; 2]> {
    std::iter::zip(shape, strides)
        .map(|(size, stride)| [*size, *stride])
        .collect()
}

/// Rows of elements, where each workgroup computes one row.
#[derive(Copy, Clone)]
pub struct Rows<'r> {
    recorder: &'r Recorder,
    row_len: Param,
}

/// Part of a row, grid or matrix which is processed by one tile. The last chunk can be shorter
/// than the tile.
#[derive(Copy, Clone)]
pub struct Chunk {
    pub(crate) extent: Extent,
}

impl Recorder {
    pub(crate) fn record_loop(
        &self,
        extent: Extent,
        body: impl FnOnce(Chunk) -> LoopBody,
    ) -> usize {
        // Threads can run different numbers of iterations, so they would not all reach a barrier
        // which is inside a loop.
        assert!(
            self.current_loop.get().is_none(),
            "loops and reductions can't be used inside loops"
        );
        self.record_nested(extent, |_| body(Chunk { extent }))
    }

    /// Record a loop which can be inside another one. `body` is called with the loop's index.
    pub(crate) fn record_nested(
        &self,
        extent: Extent,
        body: impl FnOnce(usize) -> LoopBody,
    ) -> usize {
        let parent = self.current_loop.get();
        let index = self.loops.borrow().len();
        self.loops.borrow_mut().push(Loop {
            parent,
            extent,
            // This is replaced after recording the body.
            body: LoopBody::Store(Vec::new()),
        });
        self.current_loop.set(Some(index));
        let body = body(index);
        self.current_loop.set(parent);
        self.loops.borrow_mut()[index].body = body;
        index
    }

    /// Return the elements visited by the outermost loop which is being recorded.
    pub(crate) fn current_extent(&self) -> Option<Extent> {
        let loops = self.loops.borrow();
        let mut info = &loops[self.current_loop.get()?];
        while let Some(parent) = info.parent {
            info = &loops[parent];
        }
        Some(info.extent)
    }

    /// Record a loop which stores a tile in the output.
    pub(crate) fn record_store(&self, extent: Extent, f: impl FnOnce(Chunk)) {
        self.record_loop(extent, |chunk| {
            f(chunk);
            let stored = self.stored.take();
            assert!(!stored.is_empty(), "loop doesn't store anything");
            LoopBody::Store(stored)
        });
    }
}

impl<'r> Rows<'r> {
    /// Return the index of the row that the workgroup computes.
    fn index(self) -> Scalar<'r, u32> {
        self.recorder.scalar(Op::Row)
    }

    /// Return how to access rows which don't have gaps between them.
    fn contiguous_access(self) -> Access {
        let start = self.index() * self.recorder.size_value(self.row_len);
        Access::Rows {
            row_len: self.row_len,
            start: start.id,
        }
    }

    /// Declare a contiguous input which has the same number of rows as the output.
    pub fn input(self, name: &'static str) -> Input<'r> {
        self.recorder.add_input(name, self.contiguous_access())
    }

    /// Declare an input that can be broadcast or have gaps between elements.
    ///
    /// `outer_shape` and `outer_strides` describe the dimensions before the last one, innermost
    /// first. `stride` is the distance between elements in a row.
    pub fn strided_input<const N: usize>(
        self,
        name: &'static str,
        outer_shape: [Param; N],
        outer_strides: [Param; N],
        stride: Param,
    ) -> Input<'r> {
        let outer = zip_dims(&outer_shape, &outer_strides);
        let access = Access::StridedRows {
            row_len: self.row_len,
            start: self.recorder.outer_start(self.index(), &outer).id,
            stride,
            outer,
        };
        self.recorder.add_input(name, access)
    }

    /// Declare a contiguous input that contains one row, which every workgroup uses.
    pub fn shared_input(self, name: &'static str) -> Input<'r> {
        let row_len = self.row_len;
        self.recorder.add_input(name, Access::SharedRow { row_len })
    }

    /// Declare an input that contains one element for each row.
    ///
    /// The input has `count` elements. If there are more rows than this, elements are repeated.
    pub fn repeated_input_values(self, name: &'static str, count: Param) -> InputValue<'r> {
        let index = (self.index() % self.recorder.size_value(count)).id;
        let access = Access::RepeatedValue { count, index };
        InputValue(self.recorder.add_input(name, access))
    }

    /// Declare the output, which is contiguous.
    pub fn output<T: Element>(self, name: &'static str) -> Output<'r, T> {
        self.recorder.add_output(name, self.contiguous_access())
    }

    /// Declare an output that contains one element for each row.
    pub fn output_value<T: Element>(self, name: &'static str) -> OutputValue<'r, T> {
        OutputValue(self.recorder.add_output(name, Access::RowValue))
    }

    /// Combine the values that `f` returns. `T` must be the type that `op` supports.
    fn reduce<T>(self, op: ReduceOp, f: impl FnOnce(Chunk) -> Tile<'r, T>) -> Scalar<'r, T> {
        let index = self
            .recorder
            .record_loop(Extent::Row(self.row_len), |chunk| {
                let tile = f(chunk);
                self.recorder.check_scope(tile.id);
                LoopBody::Reduce(op, tile.id)
            });
        self.recorder.scalar(Op::Reduce(index))
    }

    /// Return the sum of the values that `f` returns for each element in the row.
    pub fn sum(self, f: impl FnOnce(Chunk) -> Tile<'r, f32>) -> Scalar<'r, f32> {
        self.reduce(ReduceOp::Sum, f)
    }

    /// Return the product of the values that `f` returns for each element in the row.
    pub fn product(self, f: impl FnOnce(Chunk) -> Tile<'r, f32>) -> Scalar<'r, f32> {
        self.reduce(ReduceOp::Product, f)
    }

    /// Return the maximum of the values that `f` returns for each element in the row.
    ///
    /// The result is at least `f32::MIN`, even if the row is empty or all values are negative
    /// infinity.
    pub fn max(self, f: impl FnOnce(Chunk) -> Tile<'r, f32>) -> Scalar<'r, f32> {
        self.reduce(ReduceOp::Max, f)
    }

    /// Return the position in the row of the first element for which `f` returns true, or
    /// `u32::MAX` if there isn't one.
    pub fn find(self, f: impl FnOnce(Chunk) -> Tile<'r, bool>) -> Scalar<'r, u32> {
        self.reduce(ReduceOp::Min, |chunk| {
            let position: Tile<u32> = self.recorder.tile(Op::RowPosition);
            f(chunk).select(position, u32::MAX)
        })
    }

    /// Call `f` to process each chunk of the row. This must store a tile in the output.
    pub fn for_each(self, f: impl FnOnce(Chunk)) {
        self.recorder.record_store(Extent::Row(self.row_len), f);
    }
}

/// A grid of elements that are computed independently, by any number of workgroups.
#[derive(Copy, Clone)]
pub struct Grid<'r, const N: usize> {
    pub(crate) recorder: &'r Recorder,
}

impl<'r, const N: usize> Grid<'r, N> {
    /// Declare an input, given the stride of each dimension. Strides can be zero.
    pub fn input<T: Element>(
        self,
        name: &'static str,
        strides: [impl Into<Size>; N],
    ) -> Input<'r, T> {
        let strides = strides.map(|stride| stride.into().known()).to_vec();
        self.recorder.add_input(name, Access::Grid { strides })
    }

    /// Declare the output, given the stride of each dimension.
    pub fn output<T: Element>(
        self,
        name: &'static str,
        strides: [impl Into<Size>; N],
    ) -> Output<'r, T> {
        let strides = strides.map(|stride| stride.into().known()).to_vec();
        self.recorder.add_output(name, Access::Grid { strides })
    }

    /// Call `f` to process each chunk of the grid. This must store a tile in the output.
    pub fn for_each(self, f: impl FnOnce(Chunk)) {
        self.recorder.record_store(Extent::Grid, f);
    }
}

/// An input whose elements can be loaded.
pub struct Input<'r, T = f32> {
    pub(crate) recorder: &'r Recorder,
    pub(crate) index: usize,
    element: PhantomData<T>,
}

impl<T> Copy for Input<'_, T> {}

impl<T> Clone for Input<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'r, T> Input<'r, T> {
    /// Load the elements for part of the workgroup's row or grid.
    pub fn load(&self, chunk: Chunk) -> Tile<'r, T> {
        assert_eq!(
            self.recorder.inputs.borrow()[self.index].access.extent(),
            Some(chunk.extent),
            "input and chunk have different shapes"
        );
        self.recorder.tile(Op::Load(self.index))
    }
}

/// An input which contains one element for each row.
#[derive(Copy, Clone)]
pub struct InputValue<'r>(Input<'r>);

impl<'r> InputValue<'r> {
    /// Load the element for the workgroup's row.
    pub fn load(&self) -> Scalar<'r, f32> {
        let Input {
            recorder, index, ..
        } = self.0;
        Scalar {
            recorder,
            // Load this outside of any loop, because it is the same for every chunk.
            id: recorder.push(Op::Load(index), None),
            element: PhantomData,
        }
    }
}

/// An output with the same shape as the workgroup's row or grid.
pub struct Output<'r, T = f32> {
    pub(crate) recorder: &'r Recorder,
    element: PhantomData<T>,
}

impl<T> Copy for Output<'_, T> {}

impl<T> Clone for Output<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'r, T> Output<'r, T> {
    /// Store the elements for part of the workgroup's row or grid.
    pub fn store(&self, chunk: Chunk, tile: impl IntoTile<'r, T>) {
        let output = self.recorder.output.borrow();
        assert_eq!(
            output.as_ref().and_then(|output| output.access.extent()),
            Some(chunk.extent),
            "output and chunk have different shapes"
        );
        assert!(
            self.recorder.current_loop.get().is_some(),
            "tiles can only be stored inside loops"
        );
        let tile = tile.into_tile(self.recorder);
        self.recorder.check_scope(tile.id);
        let mut stored = self.recorder.stored.borrow_mut();
        assert!(stored.is_empty(), "loops can only store one tile");
        stored.push(StoreValue {
            index: None,
            condition: None,
            value: tile.id,
        });
    }
}

/// An output which contains one element for each row.
#[derive(Copy, Clone)]
pub struct OutputValue<'r, T = f32>(Output<'r, T>);

impl<'r, T> OutputValue<'r, T> {
    /// Store the element for the workgroup's row.
    pub fn store(&self, value: Scalar<'r, T>) {
        let recorder = self.0.recorder;
        assert!(
            recorder.current_loop.get().is_none(),
            "scalars can't be stored inside loops"
        );
        recorder.check_scope(value.id);
        let previous = recorder.row_value.replace(Some(value.id));
        assert!(previous.is_none(), "kernels can only store one scalar");
    }
}

/// A value which is the same for all threads in a workgroup.
pub struct Scalar<'r, T> {
    recorder: &'r Recorder,
    pub(crate) id: ValueId,
    element: PhantomData<T>,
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
        match self.recorder.values.borrow()[self.id].op {
            Op::Literal(Literal::U32(value)) => Some(value),
            _ => None,
        }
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

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::panic::catch_unwind;

    use super::Recorder;
    use crate::{Kernel, MatrixLayout, Stride};

    #[test]
    fn test_invalid_kernels() {
        struct Case {
            kernel: fn(&Recorder),
            expected: &'static str,
        }
        let cases = [
            Case {
                kernel: |_| {},
                expected: "no output",
            },
            // Threads could reach the barriers in the inner reduction a different number of times.
            Case {
                kernel: |r| {
                    let rows = r.rows(r.param("row_len"));
                    let a = rows.input("a");
                    rows.sum(|c| a.load(c) / rows.sum(|c| a.load(c)));
                },
                expected: "can't be used inside loops",
            },
            // The tile would only contain part of the row.
            Case {
                kernel: |r| {
                    let rows = r.rows(r.param("row_len"));
                    let a = rows.input("a");
                    let leaked = Cell::new(None);
                    rows.sum(|c| {
                        leaked.set(Some(a.load(c)));
                        a.load(c)
                    });
                    rows.sum(|_| leaked.get().unwrap().exp());
                },
                expected: "outside of the loop",
            },
            Case {
                kernel: |r| {
                    let layout = MatrixLayout::Threads {
                        tile: [4, 4],
                        thread_tile: [4, 4],
                    };
                    let [rows, cols, depth] = ["rows", "cols", "depth"].map(|name| r.param(name));
                    let grid = r.matrices([rows, cols], [], layout);
                    let strides =
                        ["row_stride", "col_stride"].map(|name| Stride::Param(r.param(name)));
                    let a = grid.left_input("a", depth, strides, []);
                    let out = grid.output("result");
                    grid.for_each(|c| out.store(c, a.load(c)));
                },
                expected: "different shapes",
            },
            Case {
                kernel: |r| {
                    let grid = r.grid(r.param_array::<3>("shape"));
                    grid.output::<f32>("result", r.param_array("strides"));
                    r.rows(r.param("row_len"));
                },
                expected: "both Grid and Rows",
            },
            Case {
                kernel: |r| {
                    r.rows(r.param("a_len"));
                    r.rows(r.param("b_len"));
                },
                expected: "one length of row",
            },
            Case {
                kernel: |r| {
                    let rows = r.rows(r.param("row_len"));
                    rows.output_value::<f32>("result");
                },
                expected: "doesn't store anything",
            },
        ];
        for Case { kernel, expected } in cases {
            let err = catch_unwind(|| Kernel::record(kernel)).unwrap_err();
            let message = (err.downcast_ref::<String>().cloned())
                .or_else(|| err.downcast_ref::<&str>().map(|msg| msg.to_string()))
                .unwrap();
            assert!(message.contains(expected), "{message}");
        }
    }
}
