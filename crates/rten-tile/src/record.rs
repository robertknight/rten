//! Types for writing kernels, which record the operations that are applied to them.

use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::ops::{Add, BitAnd, Div, Mul, Neg, Rem, Sub};

use crate::ir::{
    Access, BinaryOp, Buffer, ElementType, Extent, Kernel, Literal, Loads, Loop, LoopBody, MatMul,
    Matrices, Op, Param, ReduceOp, Split, StoreValue, UnaryOp, Value, ValueId,
};
use crate::size::Size;

/// Types of elements in tiles.
pub trait Element: Copy {
    /// The type of inputs that contain these elements, if supported.
    #[doc(hidden)]
    #[allow(private_interfaces)]
    const INPUT: Option<ElementType> = None;

    #[doc(hidden)]
    #[allow(private_interfaces)]
    fn literal(self) -> Literal;
}

macro_rules! impl_element {
    ($type:ty, $variant:ident $(, $input:ident)?) => {
        impl Element for $type {
            $(
                #[allow(private_interfaces)]
                const INPUT: Option<ElementType> = Some(ElementType::$input);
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

/// What a kernel computes.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum Kind {
    Rows,
    Grid,
    Matrices,
}

/// A group of threads that computes one row of the output, or part of a grid of elements
/// or a matrix.
#[derive(Default)]
pub struct Group {
    values: RefCell<Vec<Value>>,
    inputs: RefCell<Vec<Buffer>>,
    output: RefCell<Option<Buffer>>,
    pub(crate) loops: RefCell<Vec<Loop>>,
    row_value: Cell<Option<ValueId>>,
    pub(crate) grid: RefCell<Option<Vec<Size>>>,
    pub(crate) splits: RefCell<Vec<Split>>,
    pub(crate) matrices: RefCell<Option<Matrices>>,
    pub(crate) matmul: RefCell<Option<MatMul>>,
    pub(crate) scores: RefCell<Option<MatMul>>,

    /// What each workgroup computes.
    kind: Cell<Option<Kind>>,

    /// The loop which is being recorded.
    pub(crate) current_loop: Cell<Option<usize>>,

    /// The values stored by the current loop.
    pub(crate) stored: RefCell<Vec<StoreValue>>,
}

impl Kernel {
    /// Record the operations used by a kernel.
    ///
    /// Panics if the kernel is invalid.
    pub fn record(f: impl FnOnce(&Group)) -> Kernel {
        let group = Group::default();
        f(&group);
        let output = group.output.into_inner().expect("kernel has no output");
        let row_value = group.row_value.get();
        assert!(
            output.access != Access::RowValue || row_value.is_some(),
            "kernel doesn't store anything"
        );
        let mut kernel = Kernel {
            values: group.values.into_inner(),
            inputs: group.inputs.into_inner(),
            output,
            loops: group.loops.into_inner(),
            row_value,
            grid: group.grid.into_inner(),
            splits: group.splits.into_inner(),
            divisors: Vec::new(),
            matrices: group.matrices.into_inner(),
            matmul: group.matmul.into_inner(),
            scores: group.scores.into_inner(),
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

impl Group {
    /// Record what the kernel computes. Panics if it already computes something else.
    pub(crate) fn set_kind(&self, kind: Kind) {
        let previous = self.kind.replace(Some(kind)).unwrap_or(kind);
        assert!(
            previous == kind,
            "kernels can't compute both {previous:?} and {kind:?}"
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
            group: self,
            id: self.push(op, self.current_loop.get()),
            element: PhantomData,
        }
    }

    pub(crate) fn tile<T>(&self, op: Op) -> Tile<'_, T> {
        let parent = self.current_loop.get();
        assert!(parent.is_some(), "tiles can only be used inside loops");
        Tile {
            group: self,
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

    /// Return the row that this group computes.
    pub fn row(&self) -> Scalar<'_, u32> {
        self.set_kind(Kind::Rows);
        self.scalar(Op::Row)
    }

    /// Return the offset for a position in outer dimensions, given their sizes and strides.
    pub(crate) fn outer_start<'g>(
        &'g self,
        mut index: Scalar<'g, u32>,
        dims: &[[Param; 2]],
    ) -> Scalar<'g, u32> {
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
        let element = T::INPUT.expect("inputs can't contain this type");
        inputs.push(Buffer {
            name,
            element,
            // This is replaced after recording the kernel.
            loads: Loads::None,
            access,
        });
        Input {
            group: self,
            index: inputs.len() - 1,
            element: PhantomData,
        }
    }

    pub(crate) fn set_output(&self, name: &'static str, access: Access) {
        assert!(
            self.current_loop.get().is_none(),
            "outputs must be declared outside of loops"
        );
        let previous = self.output.borrow_mut().replace(Buffer {
            name,
            element: ElementType::F32,
            loads: Loads::None,
            access,
        });
        assert!(previous.is_none(), "kernels can only have one output");
    }

    /// Declare a contiguous input which has the same number of rows as the output.
    pub fn input_rows(&self, name: &'static str, row_len: Param) -> Input<'_> {
        let start = (self.row() * self.size_value(row_len)).id;
        self.add_input(name, Access::Rows { row_len, start })
    }

    /// Declare an input that can be broadcast or have gaps between elements.
    ///
    /// `outer_shape` and `outer_strides` describe the dimensions before the last one, innermost
    /// first. `stride` is the distance between elements in a row.
    pub fn strided_input_rows<const N: usize>(
        &self,
        name: &'static str,
        row_len: Param,
        outer_shape: [Param; N],
        outer_strides: [Param; N],
        stride: Param,
    ) -> Input<'_> {
        let outer = zip_dims(&outer_shape, &outer_strides);
        let access = Access::StridedRows {
            row_len,
            start: self.outer_start(self.row(), &outer).id,
            stride,
            outer,
        };
        self.add_input(name, access)
    }

    /// Declare a contiguous input that contains one row, which every group uses.
    pub fn shared_input_row(&self, name: &'static str, row_len: Param) -> Input<'_> {
        self.add_input(name, Access::SharedRow { row_len })
    }

    /// Declare an input that contains one element for each row.
    ///
    /// The input has `count` elements. If there are more rows than this, elements are repeated.
    pub fn repeated_input_values(&self, name: &'static str, count: Param) -> InputValue<'_> {
        let index = (self.row() % self.size_value(count)).id;
        let input = self.add_input(name, Access::RepeatedValue { count, index });
        InputValue(input)
    }

    /// Declare the output, which is contiguous. Each group writes one row.
    pub fn output_rows(&self, name: &'static str, row_len: Param) -> Output<'_> {
        let start = (self.row() * self.size_value(row_len)).id;
        self.set_output(name, Access::Rows { row_len, start });
        Output { group: self }
    }

    /// Declare an output that contains one element for each row.
    pub fn output_value(&self, name: &'static str) -> OutputValue<'_> {
        self.row();
        self.set_output(name, Access::RowValue);
        OutputValue { group: self }
    }

    /// Declare that the kernel computes each element of a grid independently.
    ///
    /// `shape` contains the size of each dimension, innermost first.
    pub fn grid<const N: usize>(&self, shape: [impl Into<Size>; N]) -> Grid<'_, N> {
        assert!(N >= 3, "grids must have at least 3 dimensions");
        self.set_kind(Kind::Grid);
        let shape = shape.map(|size| size.into());
        let shape = Vec::from_iter((0..N).map(|dim| shape[dim].for_dim(dim)));
        let is_valid = |dim: usize| dim < 2 || dim == N - 1 || !shape[dim].is_launch();
        assert!(
            (0..N).all(is_valid),
            "the size of the launch can only be used for the first two dimensions and the last one"
        );
        let previous = self.grid.borrow_mut().replace(shape);
        assert!(previous.is_none(), "kernels can only have one grid");
        Grid { group: self }
    }

    /// Divide rows of a given length into chunks which are the size of a tile.
    pub fn chunks(&self, row_len: Param) -> Chunks<'_> {
        Chunks {
            group: self,
            row_len,
        }
    }
}

/// Return pairs of the size and stride of each dimension.
pub(crate) fn zip_dims(shape: &[Param], strides: &[Param]) -> Vec<[Param; 2]> {
    std::iter::zip(shape, strides)
        .map(|(size, stride)| [*size, *stride])
        .collect()
}

/// Chunks of a row.
#[derive(Copy, Clone)]
pub struct Chunks<'g> {
    group: &'g Group,
    row_len: Param,
}

/// Part of a row, grid or matrix which is processed by one tile. The last chunk can be shorter
/// than the tile.
#[derive(Copy, Clone)]
pub struct Chunk {
    pub(crate) extent: Extent,
}

impl Group {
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
        if let Extent::Row(_) = extent {
            // Check that this kernel processes rows.
            self.row();
        }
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

impl<'g> Chunks<'g> {
    fn reduce(self, op: ReduceOp, f: impl FnOnce(Chunk) -> Tile<'g, f32>) -> Scalar<'g, f32> {
        let index = self.group.record_loop(Extent::Row(self.row_len), |chunk| {
            let tile = f(chunk);
            self.group.check_scope(tile.id);
            LoopBody::Reduce(op, tile.id)
        });
        self.group.scalar(Op::Reduce(index))
    }

    /// Return the sum of the values that `f` returns for each element in the row.
    pub fn sum(self, f: impl FnOnce(Chunk) -> Tile<'g, f32>) -> Scalar<'g, f32> {
        self.reduce(ReduceOp::Sum, f)
    }

    /// Return the maximum of the values that `f` returns for each element in the row.
    ///
    /// The result is at least `f32::MIN`, even if the row is empty or all values are negative
    /// infinity.
    pub fn max(self, f: impl FnOnce(Chunk) -> Tile<'g, f32>) -> Scalar<'g, f32> {
        self.reduce(ReduceOp::Max, f)
    }

    /// Call `f` to process each chunk. This must store a tile in the output.
    pub fn for_each(self, f: impl FnOnce(Chunk)) {
        self.group.record_store(Extent::Row(self.row_len), f);
    }
}

/// A grid of elements that are computed independently, by any number of workgroups.
#[derive(Copy, Clone)]
pub struct Grid<'g, const N: usize> {
    pub(crate) group: &'g Group,
}

impl<'g, const N: usize> Grid<'g, N> {
    /// Declare an input, given the stride of each dimension. Strides can be zero.
    pub fn input<T: Element>(
        self,
        name: &'static str,
        strides: [impl Into<Size>; N],
    ) -> Input<'g, T> {
        let strides = strides.map(|stride| stride.into().known()).to_vec();
        self.group.add_input(name, Access::Grid { strides })
    }

    /// Declare the output, given the stride of each dimension.
    pub fn output(self, name: &'static str, strides: [impl Into<Size>; N]) -> Output<'g> {
        let strides = strides.map(|stride| stride.into().known()).to_vec();
        self.group.set_output(name, Access::Grid { strides });
        Output { group: self.group }
    }

    /// Call `f` to process each chunk of the grid. This must store a tile in the output.
    pub fn for_each(self, f: impl FnOnce(Chunk)) {
        self.group.record_store(Extent::Grid, f);
    }
}

/// An input whose elements can be loaded.
pub struct Input<'g, T = f32> {
    pub(crate) group: &'g Group,
    pub(crate) index: usize,
    element: PhantomData<T>,
}

impl<T> Copy for Input<'_, T> {}

impl<T> Clone for Input<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'g, T> Input<'g, T> {
    /// Load the elements for part of the group's row or grid.
    pub fn load(&self, chunk: Chunk) -> Tile<'g, T> {
        assert_eq!(
            self.group.inputs.borrow()[self.index].access.extent(),
            Some(chunk.extent),
            "input and chunk have different shapes"
        );
        self.group.tile(Op::Load(self.index))
    }
}

/// An input which contains one element for each row.
#[derive(Copy, Clone)]
pub struct InputValue<'g>(Input<'g>);

impl<'g> InputValue<'g> {
    /// Load the element for the group's row.
    pub fn load(&self) -> Scalar<'g, f32> {
        let Input { group, index, .. } = self.0;
        Scalar {
            group,
            // Load this outside of any loop, because it is the same for every chunk.
            id: group.push(Op::Load(index), None),
            element: PhantomData,
        }
    }
}

/// An output with the same shape as the group's row or grid.
#[derive(Copy, Clone)]
pub struct Output<'g> {
    pub(crate) group: &'g Group,
}

impl<'g> Output<'g> {
    /// Store the elements for part of the group's row or grid.
    pub fn store(&self, chunk: Chunk, tile: impl IntoTile<'g, f32>) {
        let output = self.group.output.borrow();
        assert_eq!(
            output.as_ref().and_then(|output| output.access.extent()),
            Some(chunk.extent),
            "output and chunk have different shapes"
        );
        assert!(
            self.group.current_loop.get().is_some(),
            "tiles can only be stored inside loops"
        );
        let tile = tile.into_tile(self.group);
        self.group.check_scope(tile.id);
        let mut stored = self.group.stored.borrow_mut();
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
pub struct OutputValue<'g> {
    group: &'g Group,
}

impl<'g> OutputValue<'g> {
    /// Store the element for the group's row.
    pub fn store(&self, value: Scalar<'g, f32>) {
        assert!(
            self.group.current_loop.get().is_none(),
            "scalars can't be stored inside loops"
        );
        self.group.check_scope(value.id);
        let previous = self.group.row_value.replace(Some(value.id));
        assert!(previous.is_none(), "kernels can only store one scalar");
    }
}

/// A value which is the same for all threads in a group.
pub struct Scalar<'g, T> {
    group: &'g Group,
    pub(crate) id: ValueId,
    element: PhantomData<T>,
}

/// A value which is different for each lane.
pub struct Tile<'g, T> {
    pub(crate) group: &'g Group,
    pub(crate) id: ValueId,
    pub(crate) element: PhantomData<T>,
}

/// Values which can be used as a [`Tile`]. Scalars and constants are copied to every lane.
pub trait IntoTile<'g, T> {
    #[doc(hidden)]
    fn into_tile(self, group: &'g Group) -> Tile<'g, T>;
}

impl<'g, T> IntoTile<'g, T> for Tile<'g, T> {
    fn into_tile(self, _group: &'g Group) -> Tile<'g, T> {
        self
    }
}

impl<'g, T> IntoTile<'g, T> for Scalar<'g, T> {
    fn into_tile(self, group: &'g Group) -> Tile<'g, T> {
        Tile {
            group,
            id: self.id,
            element: PhantomData,
        }
    }
}

impl<'g, T: Element> IntoTile<'g, T> for T {
    fn into_tile(self, group: &'g Group) -> Tile<'g, T> {
        group.constant(self).into_tile(group)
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

        impl<'g, T> $type<'g, T> {
            fn unary(self, op: UnaryOp) -> Self {
                self.group.$create(Op::Unary(op, self.id))
            }

            pub(crate) fn binary<U>(self, op: BinaryOp, other: Self) -> $type<'g, U> {
                self.group.$create(Op::Binary(op, self.id, other.id))
            }
        }

        impl Neg for $type<'_, f32> {
            type Output = Self;

            fn neg(self) -> Self {
                self.unary(UnaryOp::Neg)
            }
        }

        impl<'g> $type<'g, u32> {
            /// Convert this to the nearest float.
            pub fn to_f32(self) -> $type<'g, f32> {
                self.group.$create(Op::Unary(UnaryOp::ToFloat, self.id))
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
        impl<'g, T: Number> $trait for Scalar<'g, T> {
            type Output = Scalar<'g, T>;

            fn $method(self, other: Self) -> Scalar<'g, T> {
                self.binary(BinaryOp::$op, other)
            }
        }

        impl<'g, T: Number> $trait<Tile<'g, T>> for Scalar<'g, T> {
            type Output = Tile<'g, T>;

            fn $method(self, other: Tile<'g, T>) -> Tile<'g, T> {
                self.into_tile(self.group).binary(BinaryOp::$op, other)
            }
        }

        impl<'g, T: Number, U: IntoTile<'g, T>> $trait<U> for Tile<'g, T> {
            type Output = Tile<'g, T>;

            fn $method(self, other: U) -> Tile<'g, T> {
                self.binary(BinaryOp::$op, other.into_tile(self.group))
            }
        }

        impl_operator!($trait, $method, f32, Scalar);
        impl_operator!($trait, $method, f32, Tile);
        impl_operator!($trait, $method, u32, Scalar);
        impl_operator!($trait, $method, u32, Tile);
    };

    // Implement an operator where the first operand is a constant.
    ($trait:ident, $method:ident, $element:ty, $type:ident) => {
        impl<'g> $trait<$type<'g, $element>> for $element {
            type Output = $type<'g, $element>;

            fn $method(self, other: $type<'g, $element>) -> $type<'g, $element> {
                other.group.constant(self).$method(other)
            }
        }
    };
}
impl_operator!(Add, add, Add);
impl_operator!(Sub, sub, Sub);
impl_operator!(Mul, mul, Mul);
impl_operator!(Div, div, Div);

// Remainders of floats are not supported, because backends define them differently.
impl<'g> Rem for Scalar<'g, u32> {
    type Output = Scalar<'g, u32>;

    fn rem(self, other: Self) -> Scalar<'g, u32> {
        self.binary(BinaryOp::Rem, other)
    }
}

impl<'g, T: IntoTile<'g, u32>> Rem<T> for Tile<'g, u32> {
    type Output = Tile<'g, u32>;

    fn rem(self, other: T) -> Tile<'g, u32> {
        self.binary(BinaryOp::Rem, other.into_tile(self.group))
    }
}

impl Tile<'_, u32> {
    /// Return the value if it is known when recording the kernel.
    pub(crate) fn as_constant(self) -> Option<u32> {
        match self.group.values.borrow()[self.id].op {
            Op::Literal(Literal::U32(value)) => Some(value),
            _ => None,
        }
    }
}

impl<'g> Tile<'g, i32> {
    /// Convert this to an unsigned integer. Negative values wrap.
    pub fn to_u32(self) -> Tile<'g, u32> {
        self.group.tile(Op::Unary(UnaryOp::ToUint, self.id))
    }
}

impl<'g, T: Number> Tile<'g, T> {
    pub fn gt(self, other: impl IntoTile<'g, T>) -> Tile<'g, bool> {
        self.binary(BinaryOp::Greater, other.into_tile(self.group))
    }

    pub fn lt(self, other: impl IntoTile<'g, T>) -> Tile<'g, bool> {
        self.binary(BinaryOp::Less, other.into_tile(self.group))
    }

    pub fn eq(self, other: impl IntoTile<'g, T>) -> Tile<'g, bool> {
        self.binary(BinaryOp::Equal, other.into_tile(self.group))
    }
}

impl<'g> Tile<'g, f32> {
    /// Return the smaller of two values. The result is not specified if either is NaN.
    pub fn min(self, other: impl IntoTile<'g, f32>) -> Self {
        self.binary(BinaryOp::Min, other.into_tile(self.group))
    }

    /// Return the larger of two values. The result is not specified if either is NaN.
    pub fn max(self, other: impl IntoTile<'g, f32>) -> Self {
        self.binary(BinaryOp::Max, other.into_tile(self.group))
    }

    pub fn tanh(self) -> Self {
        // Some GPUs return NaN for large inputs to the built-in function. The result is one long
        // before this limit.
        self.max(-20.0).min(20.0).unary(UnaryOp::Tanh)
    }

    /// Compute this to the power `exponent`. The result is not specified if this is negative.
    pub fn pow(self, exponent: impl IntoTile<'g, f32>) -> Self {
        self.binary(BinaryOp::Pow, exponent.into_tile(self.group))
    }

    /// Compute `self * y + z` with a single rounding.
    pub fn mul_add(self, y: impl IntoTile<'g, f32>, z: impl IntoTile<'g, f32>) -> Self {
        let (y, z) = (y.into_tile(self.group), z.into_tile(self.group));
        self.group.tile(Op::MulAdd(self.id, y.id, z.id))
    }

    /// Round towards zero and convert to an integer.
    ///
    /// Negative values wrap, as if they were converted to a signed integer first. The result
    /// is not specified if this is NaN or doesn't fit in a signed integer.
    pub fn to_u32(self) -> Tile<'g, u32> {
        self.group.tile(Op::Unary(UnaryOp::ToUint, self.id))
    }
}

impl<'g> Tile<'g, bool> {
    /// Return elements of `if_true` where this is true, and `if_false` otherwise.
    pub fn select<T>(
        self,
        if_true: impl IntoTile<'g, T>,
        if_false: impl IntoTile<'g, T>,
    ) -> Tile<'g, T> {
        self.group.tile(Op::Select {
            condition: self.id,
            if_true: if_true.into_tile(self.group).id,
            if_false: if_false.into_tile(self.group).id,
        })
    }
}

impl BitAnd for Tile<'_, bool> {
    type Output = Self;

    fn bitand(self, other: Self) -> Self {
        self.binary(BinaryOp::And, other)
    }
}

impl<'g, T: Element> Scalar<'g, T> {
    /// Return whether this is greater than `other`.
    pub fn gt(self, other: T) -> Scalar<'g, bool> {
        self.binary(BinaryOp::Greater, self.group.constant(other))
    }
}

impl<'g, T> Scalar<'g, T> {
    /// Copy this to every lane of a tile.
    pub fn to_tile(self) -> Tile<'g, T> {
        self.into_tile(self.group)
    }
}

impl<'g> Scalar<'g, bool> {
    /// Return `if_true` if this is true, or `if_false` otherwise.
    pub fn select<T: Element>(self, if_true: Scalar<'g, T>, if_false: T) -> Scalar<'g, T> {
        let if_false = self.group.constant(if_false);
        self.group.scalar(Op::Select {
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

    use super::Group;
    use crate::Kernel;

    #[test]
    fn test_invalid_kernels() {
        struct Case {
            kernel: fn(&Group),
            expected: &'static str,
        }
        let cases = [
            Case {
                kernel: |_| {},
                expected: "no output",
            },
            // Threads could reach the barriers in the inner reduction a different number of times.
            Case {
                kernel: |g| {
                    let row_len = g.param("row_len");
                    let a = g.input_rows("a", row_len);
                    let chunks = g.chunks(row_len);
                    chunks.sum(|c| a.load(c) / chunks.sum(|c| a.load(c)));
                },
                expected: "can't be used inside loops",
            },
            // The tile would only contain part of the row.
            Case {
                kernel: |g| {
                    let row_len = g.param("row_len");
                    let a = g.input_rows("a", row_len);
                    let chunks = g.chunks(row_len);
                    let leaked = Cell::new(None);
                    chunks.sum(|c| {
                        leaked.set(Some(a.load(c)));
                        a.load(c)
                    });
                    chunks.sum(|_| leaked.get().unwrap().exp());
                },
                expected: "outside of the loop",
            },
            Case {
                kernel: |g| {
                    let a = g.input_rows("a", g.param("a_len"));
                    g.chunks(g.param("b_len")).sum(|c| a.load(c));
                },
                expected: "different shapes",
            },
            Case {
                kernel: |g| {
                    let grid = g.grid(g.param_array::<3>("shape"));
                    grid.output("result", g.param_array("strides"));
                    g.row();
                },
                expected: "both Grid and Rows",
            },
            Case {
                kernel: |g| {
                    g.output_value("result");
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
