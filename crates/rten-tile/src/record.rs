//! Types for writing kernels, which record the operations that are applied to them.

use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::ops::{Add, Div, Mul, Neg, Rem, Sub};

use crate::ir::{
    BinaryOp, Input, Kernel, Literal, Loop, LoopBody, Op, Output, Param, ReduceOp, Strides,
    UnaryOp, Value, ValueId,
};

/// Types of elements in tiles.
pub trait Element: Copy {
    #[doc(hidden)]
    #[allow(private_interfaces)]
    fn literal(self) -> Literal;
}

macro_rules! impl_element {
    ($type:ty, $variant:ident) => {
        impl Element for $type {
            #[allow(private_interfaces)]
            fn literal(self) -> Literal {
                Literal::$variant(self)
            }
        }
    };
}
impl_element!(f32, F32);
impl_element!(u32, U32);
impl_element!(bool, Bool);

/// A group of threads that computes one row of the output.
#[derive(Default)]
pub struct Group {
    values: RefCell<Vec<Value>>,
    inputs: RefCell<Vec<Input>>,
    output: RefCell<Option<Output>>,
    loops: RefCell<Vec<Loop>>,

    /// The loop which is being recorded.
    current_loop: Cell<Option<usize>>,

    /// The value stored by the current loop.
    stored: Cell<Option<ValueId>>,
}

impl Kernel {
    /// Record the operations used by a kernel.
    ///
    /// Panics if the kernel is invalid.
    pub fn record(f: impl FnOnce(&Group)) -> Kernel {
        let group = Group::default();
        f(&group);
        let output = group.output.into_inner().expect("kernel has no output");
        Kernel {
            values: group.values.into_inner(),
            inputs: group.inputs.into_inner(),
            output,
            loops: group.loops.into_inner(),
        }
    }
}

impl Group {
    /// Check that a value can be used by the code which is being recorded.
    fn check_scope(&self, id: ValueId) {
        let parent = self.values.borrow()[id].parent;
        assert!(
            parent.is_none() || parent == self.current_loop.get(),
            "value was used outside of the loop which created it"
        );
    }

    fn push(&self, op: Op, parent: Option<usize>) -> ValueId {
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

    fn scalar<T>(&self, op: Op) -> Scalar<'_, T> {
        // Scalars that are created in a loop don't depend on tiles, but are only visible there.
        Scalar {
            group: self,
            id: self.push(op, self.current_loop.get()),
            element: PhantomData,
        }
    }

    fn tile<T>(&self, op: Op) -> Tile<'_, T> {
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

    /// Return the value of a parameter.
    pub fn param_value(&self, param: Param) -> Scalar<'_, u32> {
        self.scalar(Op::Param(param))
    }

    /// Return a value that is known when recording the kernel.
    pub fn constant<T: Element>(&self, value: T) -> Scalar<'_, T> {
        self.scalar(Op::Literal(value.literal()))
    }

    /// Return the row that this group computes.
    pub fn row(&self) -> Scalar<'_, u32> {
        self.scalar(Op::Row)
    }

    fn add_input(&self, input: Input) -> InputRows<'_> {
        assert!(
            self.current_loop.get().is_none(),
            "inputs must be declared outside of loops"
        );
        let mut inputs = self.inputs.borrow_mut();
        inputs.push(input);
        InputRows {
            group: self,
            index: inputs.len() - 1,
        }
    }

    /// Declare a contiguous input which has the same number of rows as the output.
    pub fn input_rows(&self, name: &'static str, row_len: Param) -> InputRows<'_> {
        self.add_input(Input {
            name,
            row_len,
            strides: None,
            start: (self.row() * self.param_value(row_len)).id,
        })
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
    ) -> InputRows<'_> {
        let mut start = None;
        let mut row = self.row();
        for i in 0..N {
            let size = self.param_value(outer_shape[i]);
            let offset = row % size * self.param_value(outer_strides[i]);
            start = Some(start.map_or(offset, |start| start + offset));
            row = row / size;
        }
        let start = start.unwrap_or_else(|| self.constant(0));
        self.add_input(Input {
            name,
            row_len,
            strides: Some(Strides {
                outer: std::iter::zip(outer_shape, outer_strides)
                    .map(|(size, stride)| [size, stride])
                    .collect(),
                stride,
            }),
            start: start.id,
        })
    }

    /// Declare the output, which is contiguous. Each group writes one row.
    pub fn output_rows(&self, name: &'static str, row_len: Param) -> OutputRows<'_> {
        assert!(
            self.current_loop.get().is_none(),
            "outputs must be declared outside of loops"
        );
        let start = (self.row() * self.param_value(row_len)).id;
        let previous = self.output.borrow_mut().replace(Output {
            name,
            row_len,
            start,
        });
        assert!(previous.is_none(), "kernels can only have one output");
        OutputRows {
            group: self,
            row_len,
        }
    }

    /// Divide rows of a given length into chunks which are the size of a tile.
    pub fn chunks(&self, row_len: Param) -> Chunks<'_> {
        Chunks {
            group: self,
            row_len,
        }
    }
}

/// Chunks of a row.
#[derive(Copy, Clone)]
pub struct Chunks<'g> {
    group: &'g Group,
    row_len: Param,
}

/// Part of a row which is processed by one tile. The last chunk of a row can be shorter than the
/// tile.
#[derive(Copy, Clone)]
pub struct Chunk {
    row_len: Param,
}

impl<'g> Chunks<'g> {
    fn record_loop(self, body: impl FnOnce(Chunk) -> LoopBody) -> usize {
        // Threads can run different numbers of iterations, so they would not all reach a barrier
        // which is inside a loop.
        let group = self.group;
        assert!(
            group.current_loop.get().is_none(),
            "loops and reductions can't be used inside loops"
        );
        let index = group.loops.borrow().len();
        group.current_loop.set(Some(index));
        let body = body(Chunk {
            row_len: self.row_len,
        });
        group.current_loop.set(None);
        group.loops.borrow_mut().push(Loop {
            row_len: self.row_len,
            body,
        });
        index
    }

    fn reduce(self, op: ReduceOp, f: impl FnOnce(Chunk) -> Tile<'g, f32>) -> Scalar<'g, f32> {
        let index = self.record_loop(|chunk| {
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
        self.record_loop(|chunk| {
            f(chunk);
            let stored = self.group.stored.take();
            LoopBody::Store(stored.expect("loop doesn't store anything"))
        });
    }
}

/// Rows of an input.
#[derive(Copy, Clone)]
pub struct InputRows<'g> {
    group: &'g Group,
    index: usize,
}

impl<'g> InputRows<'g> {
    /// Load part of the group's row.
    pub fn load(&self, chunk: Chunk) -> Tile<'g, f32> {
        assert_eq!(
            self.group.inputs.borrow()[self.index].row_len,
            chunk.row_len,
            "input and chunk have different row lengths"
        );
        self.group.tile(Op::Load(self.index))
    }
}

/// Rows of the output.
#[derive(Copy, Clone)]
pub struct OutputRows<'g> {
    group: &'g Group,
    row_len: Param,
}

impl<'g> OutputRows<'g> {
    /// Store part of the group's row.
    pub fn store(&self, chunk: Chunk, tile: impl IntoTile<'g, f32>) {
        assert_eq!(
            self.row_len, chunk.row_len,
            "output and chunk have different row lengths"
        );
        assert!(
            self.group.current_loop.get().is_some(),
            "tiles can only be stored inside loops"
        );
        let tile = tile.into_tile(self.group);
        self.group.check_scope(tile.id);
        let previous = self.group.stored.replace(Some(tile.id));
        assert!(previous.is_none(), "loops can only store one tile");
    }
}

/// A value which is the same for all threads in a group.
pub struct Scalar<'g, T> {
    group: &'g Group,
    id: ValueId,
    element: PhantomData<T>,
}

/// A value which is different for each lane.
pub struct Tile<'g, T> {
    group: &'g Group,
    id: ValueId,
    element: PhantomData<T>,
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

            fn binary<U>(self, op: BinaryOp, other: Self) -> $type<'g, U> {
                self.group.$create(Op::Binary(op, self.id, other.id))
            }
        }

        impl Neg for $type<'_, f32> {
            type Output = Self;

            fn neg(self) -> Self {
                self.unary(UnaryOp::Neg)
            }
        }

        impl $type<'_, f32> {
            pub fn exp(self) -> Self {
                self.unary(UnaryOp::Exp)
            }

            /// Return the natural logarithm.
            pub fn ln(self) -> Self {
                self.unary(UnaryOp::Log)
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
        impl<'g, T: Element> $trait for Scalar<'g, T> {
            type Output = Scalar<'g, T>;

            fn $method(self, other: Self) -> Scalar<'g, T> {
                self.binary(BinaryOp::$op, other)
            }
        }

        impl<'g, T: Element> $trait<Tile<'g, T>> for Scalar<'g, T> {
            type Output = Tile<'g, T>;

            fn $method(self, other: Tile<'g, T>) -> Tile<'g, T> {
                self.into_tile(self.group).binary(BinaryOp::$op, other)
            }
        }

        impl<'g, T, U: IntoTile<'g, T>> $trait<U> for Tile<'g, T> {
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
impl_operator!(Rem, rem, Rem);

impl<'g, T: Element> Scalar<'g, T> {
    /// Return whether this is greater than `other`.
    pub fn gt(self, other: T) -> Scalar<'g, bool> {
        self.binary(BinaryOp::Greater, self.group.constant(other))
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
                expected: "different row lengths",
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
