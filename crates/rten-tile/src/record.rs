//! Types for writing kernels, which record the operations that are applied to them.

use std::cell::{Cell, RefCell, RefMut};
use std::marker::PhantomData;
use std::ops::{Add, BitAnd, Div, Mul, Neg, Rem, Sub};

use crate::identifier::Identifier;
use crate::inputs::{InputSlot, Inputs, Slots};
use crate::ir::{
    Access, BinaryOp, Buffer, Coord, ElementType, Extent, Kernel, Kind, Literal, Loop, LoopBody,
    MatMul, Matrices, Op, ReduceOp, Split, StoreValue, UnaryOp, Value, ValueId,
};
use crate::params::{Fields, Param, ParamPosition, ParamType, Params};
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

/// Records the operations that a kernel uses.
///
/// Kernels get this from [`KernelBuilder::recorder`].
#[derive(Default)]
pub struct Recorder {
    // Values refer to the recorder, so that operators can add to it. Fields are in cells because
    // many values exist at once, so these references are shared.
    values: RefCell<Vec<Value>>,
    inputs: RefCell<Vec<(InputSlot, Buffer)>>,
    output: RefCell<Option<Buffer>>,
    loops: RefCell<Vec<Loop>>,
    row_value: Cell<Option<ValueId>>,

    /// What the kernel computes. This is set by the methods of [`KernelBuilder`].
    kind: RefCell<Option<Kind>>,

    /// Index in `loops` of the innermost loop which is being recorded, or `None` outside of loops.
    current_loop: Cell<Option<usize>>,
}

/// Declares what a kernel computes.
///
/// This is passed to the function which describes a kernel, which must call one of the methods
/// that consume it. See [`Kernel::record`].
pub struct KernelBuilder<'r> {
    recorder: &'r Recorder,
}

/// Shows that a kernel stores its output.
///
/// This is returned by the `store` methods of outputs.
pub struct Stored<'r>(PhantomData<&'r Recorder>);

impl Stored<'_> {
    pub(crate) fn new() -> Self {
        Stored(PhantomData)
    }
}

impl Kernel {
    /// Record the operations used by a kernel.
    ///
    /// `f` declares what the kernel computes using the [`KernelBuilder`], and returns the result of
    /// storing the output. `I` and `P` are the types of the kernel's inputs and parameters. `f` is
    /// called with the slots of the inputs and the fields of the parameters.
    ///
    /// The recorded kernel doesn't have inputs which are never loaded.
    ///
    /// The kernel should write every element of its output. Any elements not written by the kernel
    /// will have whatever value they had before the kernel ran.
    ///
    /// Panics if the kernel is invalid.
    pub fn record<I: Inputs, P: Params>(
        f: impl FnOnce(KernelBuilder<'_>, Slots<I>, Fields<P>) -> Stored<'_>,
    ) -> Kernel {
        let record = |recorder: &Recorder| {
            f(
                KernelBuilder { recorder },
                I::slots(),
                P::fields(ParamPosition::START),
            );
        };
        Self::record_dyn(Box::new(record), P::TYPE)
    }

    /// Implements [`record`](Self::record), without depending on the type of the kernel. This way
    /// it is only compiled once.
    fn record_dyn(record: Box<dyn FnOnce(&Recorder) + '_>, params: ParamType) -> Kernel {
        let recorder = Recorder::default();
        record(&recorder);
        let mut param_names = Vec::new();
        params.add_names("params", &mut param_names);
        // `f` can only return a value after setting the kind and output.
        let kind = recorder.kind.into_inner().expect("kernel has no kind");
        let output = recorder.output.into_inner().expect("kernel has no output");
        let (input_slots, inputs) = recorder.inputs.into_inner().into_iter().unzip();
        let mut kernel = Kernel {
            kind,
            values: recorder.values.into_inner(),
            inputs,
            input_slots,
            output,
            loops: recorder.loops.into_inner(),
            row_value: recorder.row_value.get(),
            divisors: Vec::new(),
            param_names,
        };
        kernel.remove_unused_inputs();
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
        kernel
    }
}

impl Recorder {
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
    pub(crate) fn batch_shape(&self) -> Vec<Param<u32>> {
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

    /// Return the value of a parameter.
    pub fn param<T: ParamValue>(&self, param: Param<T>) -> Scalar<'_, T> {
        self.scalar(T::read(param))
    }

    /// Return the value of a size which is calculated from parameters.
    pub fn size_value(&self, size: Size) -> Scalar<'_, u32> {
        self.scalar(Op::Size(Box::new(size.known())))
    }

    /// Return a value that is known when recording the kernel.
    pub fn constant<T: Element>(&self, value: T) -> Scalar<'_, T> {
        self.scalar(Op::Literal(value.literal()))
    }

    /// Return the offset for a position in outer dimensions, given their sizes and strides.
    pub(crate) fn outer_start<'r>(
        &'r self,
        mut index: Scalar<'r, u32>,
        dims: &[[Param<u32>; 2]],
    ) -> Scalar<'r, u32> {
        let mut start = None;
        for [size, stride] in dims {
            let size = self.param(*size);
            let offset = index % size * self.param(*stride);
            start = Some(start.map_or(offset, |start| start + offset));
            index = index / size;
        }
        start.unwrap_or_else(|| self.constant(0))
    }

    pub(crate) fn add_input<T: Element>(&self, slot: InputSlot, access: Access) -> Input<'_, T> {
        assert!(
            self.current_loop.get().is_none(),
            "inputs must be declared outside of loops"
        );
        let mut inputs = self.inputs.borrow_mut();
        assert!(
            inputs.iter().all(|(other, _)| *other != slot),
            "input {} is declared twice",
            slot.name()
        );
        let buffer = Buffer {
            name: slot.name(),
            element: T::BUFFER.expect("inputs can't contain this type"),
            // This is replaced after recording the kernel.
            loads: None,
            access,
        };
        inputs.push((slot, buffer));
        Input {
            recorder: self,
            index: inputs.len() - 1,
            element: PhantomData,
        }
    }

    pub(crate) fn add_output<T: Element>(&self, access: Access) -> Output<'_, T> {
        assert!(
            self.current_loop.get().is_none(),
            "outputs must be declared outside of loops"
        );
        let previous = self.output.borrow_mut().replace(Buffer {
            name: const { Identifier::new("result") },
            element: T::BUFFER.expect("outputs can't contain this type"),
            loads: None,
            access,
        });
        assert!(previous.is_none(), "kernels can only have one output");
        Output {
            recorder: self,
            element: PhantomData,
        }
    }
}

impl<'r> KernelBuilder<'r> {
    /// Return the recorder, which has methods for creating values.
    pub fn recorder(&self) -> &'r Recorder {
        self.recorder
    }

    /// Set what the kernel computes.
    pub(crate) fn set_kind(self, kind: Kind) {
        self.recorder.kind.replace(Some(kind));
    }

    /// Declare that the kernel computes rows of a given length. Each workgroup computes one row.
    pub fn rows(self, row_len: Param<u32>) -> Rows<'r> {
        let recorder = self.recorder;
        self.set_kind(Kind::Rows);
        Rows { recorder, row_len }
    }

    /// Declare that the kernel computes each element of a grid independently.
    ///
    /// `shape` contains the size of each dimension, innermost first.
    pub fn grid<const N: usize>(self, shape: [impl Into<Size>; N]) -> Grid<'r, N> {
        let recorder = self.recorder;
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
        Grid { recorder }
    }
}

/// Return pairs of the size and stride of each dimension.
pub(crate) fn zip_dims(shape: &[Param<u32>], strides: &[Param<u32>]) -> Vec<[Param<u32>; 2]> {
    std::iter::zip(shape, strides)
        .map(|(size, stride)| [*size, *stride])
        .collect()
}

/// Rows of elements, where each workgroup computes one row.
#[derive(Copy, Clone)]
pub struct Rows<'r> {
    recorder: &'r Recorder,
    row_len: Param<u32>,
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
        self.check_not_in_loop();
        self.record_nested(extent, |_| body(Chunk { extent }))
    }

    /// Record a loop which can be inside another one. `body` is called with the loop's index.
    pub(crate) fn record_nested(
        &self,
        extent: Extent,
        body: impl FnOnce(usize) -> LoopBody,
    ) -> usize {
        let index = self.start_loop(extent);
        let body = body(index);
        self.finish_loop(body);
        index
    }

    /// Panic if a loop is being recorded.
    fn check_not_in_loop(&self) {
        // Threads can run different numbers of iterations, so they would not all reach a barrier
        // which is inside a loop.
        assert!(
            self.current_loop.get().is_none(),
            "loops and reductions can't be used inside loops"
        );
    }

    /// Start recording the body of a loop, and return its index.
    fn start_loop(&self, extent: Extent) -> usize {
        let parent = self.current_loop.get();
        let index = self.loops.borrow().len();
        self.loops.borrow_mut().push(Loop {
            parent,
            extent,
            // This is replaced after recording the body.
            body: LoopBody::Store(Vec::new()),
        });
        self.current_loop.set(Some(index));
        index
    }

    /// Set the body of the innermost loop which is being recorded, and continue with its parent.
    fn finish_loop(&self, body: LoopBody) {
        let index = self.current_loop.get().expect("should be in a loop");
        let current = &mut self.loops.borrow_mut()[index];
        current.body = body;
        self.current_loop.set(current.parent);
    }

    /// Return the elements that tiles which are stored in the output contain.
    fn output_extent(&self) -> Extent {
        (self.output.borrow().as_ref())
            .and_then(|output| output.access.extent())
            .expect("output should contain tiles")
    }

    /// Return the body of a loop which stores a tile in the output.
    fn store_tile(&self, tile: ValueId) -> LoopBody {
        self.check_scope(tile);
        LoopBody::Store(vec![StoreValue {
            index: None,
            condition: None,
            value: tile,
        }])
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
}

impl<'r> Rows<'r> {
    /// Return the index of the row that the workgroup computes.
    fn index(self) -> Scalar<'r, u32> {
        self.recorder.scalar(Op::Row)
    }

    /// Return how to access rows which don't have gaps between them.
    fn contiguous_access(self) -> Access {
        let start = self.index() * self.recorder.param(self.row_len);
        Access::Rows {
            row_len: self.row_len,
            start: start.id,
        }
    }

    /// Declare a contiguous input which has the same number of rows as the output.
    pub fn input(self, slot: InputSlot) -> Input<'r> {
        self.recorder.add_input(slot, self.contiguous_access())
    }

    /// Declare an input that can be broadcast or have gaps between elements.
    ///
    /// `outer_shape` and `outer_strides` describe the dimensions before the last one, innermost
    /// first. `stride` is the distance between elements in a row.
    pub fn strided_input<const N: usize>(
        self,
        slot: InputSlot,
        outer_shape: [Param<u32>; N],
        outer_strides: [Param<u32>; N],
        stride: Param<u32>,
    ) -> Input<'r> {
        let outer = zip_dims(&outer_shape, &outer_strides);
        let access = Access::StridedRows {
            row_len: self.row_len,
            start: self.recorder.outer_start(self.index(), &outer).id,
            stride,
            outer,
        };
        self.recorder.add_input(slot, access)
    }

    /// Declare a contiguous input that contains one row, which every workgroup uses.
    pub fn shared_input(self, slot: InputSlot) -> Input<'r> {
        let row_len = self.row_len;
        self.recorder.add_input(slot, Access::SharedRow { row_len })
    }

    /// Declare an input that contains one element for each row.
    ///
    /// The input has `count` elements. If there are more rows than this, elements are repeated.
    pub fn repeated_input_values(self, slot: InputSlot, count: Param<u32>) -> InputValue<'r> {
        let index = (self.index() % self.recorder.param(count)).id;
        let access = Access::RepeatedValue { count, index };
        InputValue(self.recorder.add_input(slot, access))
    }

    /// Declare the output, which is contiguous.
    pub fn output<T: Element>(self) -> Output<'r, T> {
        self.recorder.add_output(self.contiguous_access())
    }

    /// Declare an output that contains one element for each row.
    pub fn output_value<T: Element>(self) -> OutputValue<'r, T> {
        OutputValue(self.recorder.add_output(Access::RowValue))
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
}

/// A grid of elements that are computed independently, by any number of workgroups.
#[derive(Copy, Clone)]
pub struct Grid<'r, const N: usize> {
    pub(crate) recorder: &'r Recorder,
}

impl<'r, const N: usize> Grid<'r, N> {
    /// Declare an input, given the stride of each dimension. Strides can be zero.
    pub fn input<T: Element>(self, slot: InputSlot, strides: [impl Into<Size>; N]) -> Input<'r, T> {
        let strides = strides.map(|stride| stride.into().known()).to_vec();
        self.recorder.add_input(slot, Access::Grid { strides })
    }

    /// Declare the output, given the stride of each dimension.
    pub fn output<T: Element>(self, strides: [impl Into<Size>; N]) -> Output<'r, T> {
        let strides = strides.map(|stride| stride.into().known()).to_vec();
        self.recorder.add_output(Access::Grid { strides })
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
            self.recorder.inputs.borrow()[self.index].1.access.extent(),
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

impl<'r, T> Output<'r, T> {
    /// Store the tile that `f` returns for each chunk of the workgroup's row, grid or matrix.
    pub fn store<V: IntoTile<'r, T>>(self, f: impl FnOnce(Chunk) -> V) -> Stored<'r> {
        let recorder = self.recorder;
        recorder.record_loop(recorder.output_extent(), |chunk| {
            recorder.store_tile(f(chunk).into_tile(recorder).id)
        });
        Stored::new()
    }
}

/// An output which contains one element for each row.
pub struct OutputValue<'r, T = f32>(Output<'r, T>);

impl<'r, T> OutputValue<'r, T> {
    /// Store the element for the workgroup's row.
    pub fn store(self, value: Scalar<'r, T>) -> Stored<'r> {
        let recorder = self.0.recorder;
        assert!(
            recorder.current_loop.get().is_none(),
            "scalars can't be stored inside loops"
        );
        recorder.check_scope(value.id);
        recorder.row_value.set(Some(value.id));
        Stored::new()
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

    use super::{KernelBuilder, Stored};
    use crate::{Fields, Kernel, MatrixLayout, Slots, Stride, inputs, params};

    inputs! {
        struct TestInputs<T> {
            a: T,
            b: Option<T>,
        }
    }

    params! {
        struct TestParams {
            row_len: u32,
            rows: u32,
            cols: u32,
            depth: u32,
            strides: [u32; 2],
        }
    }

    #[test]
    fn test_invalid_kernels() {
        struct Case {
            kernel: fn(KernelBuilder<'_>, Slots<TestInputs>, Fields<TestParams>) -> Stored<'_>,
            expected: &'static str,
        }
        let cases = [
            // Threads could reach the barriers in the inner reduction a different number of times.
            Case {
                kernel: |k, inputs, p| {
                    let rows = k.rows(p.row_len);
                    let a = rows.input(inputs.a);
                    let out = rows.output_value();
                    out.store(rows.sum(|c| a.load(c) / rows.sum(|c| a.load(c))))
                },
                expected: "can't be used inside loops",
            },
            // The tile would only contain part of the row.
            Case {
                kernel: |k, inputs, p| {
                    let rows = k.rows(p.row_len);
                    let a = rows.input(inputs.a);
                    let out = rows.output_value();
                    let leaked = Cell::new(None);
                    rows.sum(|c| {
                        leaked.set(Some(a.load(c)));
                        a.load(c)
                    });
                    out.store(rows.sum(|_| leaked.get().unwrap().exp()))
                },
                expected: "outside of the loop",
            },
            Case {
                kernel: |k, inputs, p| {
                    let layout = MatrixLayout::Threads {
                        tile: [4, 4],
                        thread_tile: [4, 4],
                    };
                    let grid = k.matrices([p.rows, p.cols], [], layout);
                    let a = grid.left_input(inputs.a, p.depth, p.strides.map(Stride::Param), []);
                    let out = grid.output();
                    out.store(|c| a.load(c))
                },
                expected: "different shapes",
            },
            Case {
                kernel: |k, _, p| {
                    let rows = k.rows(p.row_len);
                    rows.output::<f32>();
                    let out = rows.output();
                    out.store(|_| 0.0)
                },
                expected: "only have one output",
            },
            Case {
                kernel: |k, inputs, p| {
                    let rows = k.rows(p.row_len);
                    let [a, b] = [inputs.a; 2].map(|a| rows.input(a));
                    let out = rows.output();
                    out.store(|c| a.load(c) + b.load(c))
                },
                expected: "input a is declared twice",
            },
        ];
        for Case { kernel, expected } in cases {
            let err =
                catch_unwind(|| Kernel::record::<TestInputs, TestParams>(kernel)).unwrap_err();
            let message = (err.downcast_ref::<String>().cloned())
                .or_else(|| err.downcast_ref::<&str>().map(|msg| msg.to_string()))
                .unwrap();
            assert!(message.contains(expected), "{message}");
        }
    }

    #[test]
    fn test_optional_inputs() {
        // Declare the inputs in a different order than their fields.
        let record = |has_b: bool| {
            Kernel::record::<TestInputs, TestParams>(|k, inputs, p| {
                let rows = k.rows(p.row_len);
                let b = rows.input(inputs.b);
                let a = rows.input(inputs.a);
                let out = rows.output();
                out.store(|c| {
                    if has_b {
                        a.load(c) - b.load(c)
                    } else {
                        a.load(c)
                    }
                })
            })
        };
        let without_b = TestInputs { a: 1, b: None };
        let with_b = TestInputs { a: 1, b: Some(2) };
        let args = |kernel: &Kernel, inputs| kernel.bind_inputs(&inputs).collect::<Vec<_>>();
        assert_eq!(args(&record(true), with_b), [2, 1]);
        assert_eq!(args(&record(false), with_b), [1]);
        assert_eq!(args(&record(false), without_b), [1]);
        assert!(catch_unwind(|| args(&record(true), without_b)).is_err());
    }
}
