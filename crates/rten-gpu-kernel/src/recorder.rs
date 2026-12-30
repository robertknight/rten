//! Records the operations that kernels use.

use std::cell::{Cell, RefCell, RefMut};
use std::fmt;
use std::marker::PhantomData;

use crate::args::params::Param;
use crate::args::{Identifier, InputSlot, ParamType};
use crate::element::{Element, ParamValue};
use crate::io::{Input, Output};
use crate::ir::{
    Access, Buffer, Coord, Extent, Kind, Literal, Loop, LoopBody, MatMul, Matrices, Op, ReduceOp,
    Split, StoreValue, Value, ValueId,
};
use crate::kernel::Kernel;
use crate::size::Size;
use crate::value::{IntoVarying, Uniform, Varying};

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
/// that consume it. See [`KernelTemplate::record`](crate::KernelTemplate::record).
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

/// Implements [`Kernel::from_template`], without depending on the type of the template. This way it
/// is only compiled once.
pub(crate) fn record_kernel(
    record: Box<dyn FnOnce(&Recorder) + '_>,
    name: Identifier,
    template: &dyn fmt::Debug,
    split_rows: bool,
    params: ParamType,
) -> Kernel {
    let recorder = Recorder::default();
    record(&recorder);
    let mut param_names = Vec::new();
    params.add_names("params", &mut param_names);
    // `f` can only return a value after setting the kind and output.
    let kind = recorder.kind.into_inner().expect("kernel has no kind");
    let output = recorder.output.into_inner().expect("kernel has no output");
    let (input_slots, inputs) = recorder.inputs.into_inner().into_iter().unzip();
    let mut kernel = Kernel {
        name,
        description: format!("{template:?}"),
        split_rows,
        params,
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
    fn check_in_loop(&self) {
        assert!(
            self.current_loop.get().is_some(),
            "varying values can only be used inside loops"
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

    pub(crate) fn uniform<T>(&self, op: Op) -> Uniform<'_, T> {
        // Uniform values that are created in a loop are only visible there.
        Uniform {
            recorder: self,
            id: self.push(op, self.current_loop.get()),
            element: PhantomData,
        }
    }

    pub(crate) fn varying<T>(&self, op: Op) -> Varying<'_, T> {
        self.check_in_loop();
        let parent = self.current_loop.get();
        Varying {
            recorder: self,
            id: self.push(op, parent),
            element: PhantomData,
        }
    }

    /// Return the value of a parameter.
    pub fn param<T: ParamValue>(&self, param: Param<T>) -> Uniform<'_, T> {
        self.uniform(T::read(param))
    }

    /// Return the value of a size which is calculated from parameters.
    pub fn size_value(&self, size: Size) -> Uniform<'_, u32> {
        self.uniform(Op::Size(Box::new(size.known())))
    }

    /// Return a value that is known when recording the kernel.
    pub fn constant<T: Element>(&self, value: T) -> Uniform<'_, T> {
        self.uniform(Op::Literal(value.literal()))
    }

    /// Return the offset for a position in outer dimensions, given their sizes and strides.
    pub(crate) fn outer_start<'r>(
        &'r self,
        mut index: Uniform<'r, u32>,
        dims: &[[Param<u32>; 2]],
    ) -> Uniform<'r, u32> {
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
    pub(crate) fn new(recorder: &'r Recorder) -> KernelBuilder<'r> {
        KernelBuilder { recorder }
    }

    /// Return the recorder, which has methods for creating values.
    pub fn recorder(&self) -> &'r Recorder {
        self.recorder
    }

    /// Set what the kernel computes.
    pub(crate) fn set_kind(self, kind: Kind) {
        self.recorder.kind.replace(Some(kind));
    }
}

/// Return pairs of the size and stride of each dimension.
pub(crate) fn zip_dims(shape: &[Param<u32>], strides: &[Param<u32>]) -> Vec<[Param<u32>; 2]> {
    std::iter::zip(shape, strides)
        .map(|(size, stride)| [*size, *stride])
        .collect()
}

/// Part of a row, grid or matrix that contains one element for each thread. The last chunk can
/// contain fewer.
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
    fn record_nested(&self, extent: Extent, body: impl FnOnce(usize) -> LoopBody) -> usize {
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

    /// Return the elements that chunks of an input contain, or `None` if it isn't loaded in chunks.
    pub(crate) fn input_extent(&self, index: usize) -> Option<Extent> {
        self.inputs.borrow()[index].1.access.extent()
    }

    /// Return a value if it is an integer that is known when recording the kernel.
    pub(crate) fn constant_value(&self, id: ValueId) -> Option<u32> {
        match self.values.borrow()[id].op {
            Op::Literal(Literal::U32(value)) => Some(value),
            _ => None,
        }
    }

    /// Return the elements that chunks of the output contain.
    pub(crate) fn output_extent(&self) -> Extent {
        (self.output.borrow().as_ref())
            .and_then(|output| output.access.extent())
            .expect("output should be stored in chunks")
    }

    /// Return the body of a loop which stores a value in the output.
    pub(crate) fn store_value(&self, value: ValueId) -> LoopBody {
        self.check_scope(value);
        LoopBody::Store(vec![StoreValue {
            index: None,
            condition: None,
            value,
        }])
    }

    /// Store the output for the workgroup's row.
    pub(crate) fn store_row_value(&self, value: ValueId) {
        assert!(
            self.current_loop.get().is_none(),
            "uniform values can't be stored inside loops"
        );
        self.check_scope(value);
        self.row_value.set(Some(value));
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

impl Recorder {
    /// Return the sum of the values that `f` returns for each integer less than `count`.
    ///
    /// Unlike reductions, each thread computes a separate sum. This can only be used inside
    /// loops.
    pub fn sum_over<'r>(
        &'r self,
        count: impl IntoVarying<'r, u32>,
        f: impl FnOnce(Varying<'r, u32>) -> Varying<'r, f32>,
    ) -> Varying<'r, f32> {
        self.reduce_over(ReduceOp::Sum, count, f)
    }

    /// Return the maximum of the values that `f` returns for each integer less than `count`.
    ///
    /// The result is at least `f32::MIN`. See also [`sum_over`](Self::sum_over).
    pub fn max_over<'r>(
        &'r self,
        count: impl IntoVarying<'r, u32>,
        f: impl FnOnce(Varying<'r, u32>) -> Varying<'r, f32>,
    ) -> Varying<'r, f32> {
        self.reduce_over(ReduceOp::Max, count, f)
    }

    fn reduce_over<'r>(
        &'r self,
        op: ReduceOp,
        count: impl IntoVarying<'r, u32>,
        f: impl FnOnce(Varying<'r, u32>) -> Varying<'r, f32>,
    ) -> Varying<'r, f32> {
        self.check_in_loop();
        let count = count.into_varying(self).id;
        self.check_scope(count);
        let index = self.record_nested(Extent::Range(count), |index| {
            let value = f(Varying {
                recorder: self,
                id: self.push(Op::RangeIndex(index), Some(index)),
                element: PhantomData,
            });
            self.check_scope(value.id);
            LoopBody::Reduce(op, value.id)
        });
        self.varying(Op::ReduceRange(index))
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::panic::catch_unwind;

    use super::{KernelBuilder, Stored};
    use crate::matrix::{MatrixLayout, Stride};
    use crate::{Fields, Kernel, NoInputs, Size, Slots, inputs, params};

    inputs! {
        struct TestInputs<T> {
            a: T,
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
            // The value would only contain part of the row.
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
    #[should_panic(expected = "integers can only be divided by sizes")]
    fn test_divide_by_position() {
        Kernel::record::<NoInputs, [u32; 0]>(|k, _, _| {
            let r = k.recorder();
            let grid = k.grid([Size::LAUNCH, 1.into(), 1.into()]);
            let [x, _, _] = grid.coords();
            let out = grid.output([1, 0, 0]);
            out.store(|_| {
                let x = x.position(r);
                (r.constant(6).to_varying() / x).to_f32()
            })
        });
    }
}
