//! Types for kernels which compute rows.
//!
//! Use [`KernelBuilder::rows`] to create [`Rows`]. Each workgroup computes one row, so kernels can
//! use reductions such as [`Rows::sum`]. See the [crate docs](crate) for an example.

use std::marker::PhantomData;

use crate::args::InputSlot;
use crate::args::params::Param;
use crate::element::Element;
use crate::io::{Input, Output};
use crate::ir::{Access, Extent, Kind, LoopBody, Op, ReduceOp};
use crate::recorder::{Chunk, KernelBuilder, Recorder, Stored, zip_dims};
use crate::value::{Uniform, Varying};

impl<'r> KernelBuilder<'r> {
    /// Declare that the kernel computes rows of a given length. Each workgroup computes one row.
    pub fn rows(self, row_len: Param<u32>) -> Rows<'r> {
        let recorder = self.recorder();
        self.set_kind(Kind::Rows);
        Rows { recorder, row_len }
    }
}

/// Rows of elements, where each workgroup computes one row.
#[derive(Copy, Clone)]
pub struct Rows<'r> {
    recorder: &'r Recorder,
    row_len: Param<u32>,
}

impl<'r> Rows<'r> {
    /// Return the index of the row that the workgroup computes.
    fn index(self) -> Uniform<'r, u32> {
        self.recorder.uniform(Op::RowIndex)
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
    fn reduce<T>(self, op: ReduceOp, f: impl FnOnce(Chunk) -> Varying<'r, T>) -> Uniform<'r, T> {
        let loop_id = self
            .recorder
            .record_loop(Extent::Row(self.row_len), |chunk| {
                let value = f(chunk);
                self.recorder.check_scope(value.id);
                LoopBody::Reduce(op, value.id)
            });
        self.recorder.uniform(Op::ReduceRow(loop_id))
    }

    /// Return the sum of the values that `f` returns for each element in the row.
    pub fn sum(self, f: impl FnOnce(Chunk) -> Varying<'r, f32>) -> Uniform<'r, f32> {
        self.reduce(ReduceOp::Sum, f)
    }

    /// Return the product of the values that `f` returns for each element in the row.
    pub fn product(self, f: impl FnOnce(Chunk) -> Varying<'r, f32>) -> Uniform<'r, f32> {
        self.reduce(ReduceOp::Product, f)
    }

    /// Return the maximum of the values that `f` returns for each element in the row.
    ///
    /// The result is at least `f32::MIN`, even if the row is empty or all values are negative
    /// infinity.
    pub fn max(self, f: impl FnOnce(Chunk) -> Varying<'r, f32>) -> Uniform<'r, f32> {
        self.reduce(ReduceOp::Max, f)
    }

    /// Return the position in the row of the first element for which `f` returns true, or
    /// `u32::MAX` if there isn't one.
    pub fn find(self, f: impl FnOnce(Chunk) -> Varying<'r, bool>) -> Uniform<'r, u32> {
        self.reduce(ReduceOp::Min, |chunk| {
            let position: Varying<u32> = self.recorder.varying(Op::RowPosition);
            f(chunk).select(position, u32::MAX)
        })
    }
}

/// An input which contains one element for each row.
#[derive(Copy, Clone)]
pub struct InputValue<'r>(Input<'r>);

impl<'r> InputValue<'r> {
    /// Load the element for the workgroup's row.
    pub fn load(&self) -> Uniform<'r, f32> {
        let Input {
            recorder, index, ..
        } = self.0;
        Uniform {
            recorder,
            // Load this outside of any loop, because it is the same for every chunk.
            id: recorder.push(Op::Load(index), None),
            element: PhantomData,
        }
    }
}

/// An output which contains one element for each row.
pub struct OutputValue<'r, T = f32>(Output<'r, T>);

impl<'r, T> OutputValue<'r, T> {
    /// Store the element for the workgroup's row.
    pub fn store(self, value: Uniform<'r, T>) -> Stored<'r> {
        self.0.recorder.store_row_value(value.id);
        Stored::new()
    }
}
