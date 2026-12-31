//! Inputs and outputs whose elements are loaded and stored in chunks.

use std::marker::PhantomData;

use crate::ir::Op;
use crate::recorder::{Chunk, Recorder, Stored};
use crate::value::{IntoVarying, Varying};

/// An input whose elements can be loaded.
pub struct Input<'r, T = f32> {
    pub(crate) recorder: &'r Recorder,
    pub(crate) index: usize,
    pub(crate) element: PhantomData<T>,
}

impl<T> Copy for Input<'_, T> {}

impl<T> Clone for Input<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'r, T> Input<'r, T> {
    /// Load the elements for part of the workgroup's row, grid or matrix.
    pub fn load(&self, chunk: Chunk) -> Varying<'r, T> {
        assert_eq!(
            self.recorder.input_extent(self.index),
            Some(chunk.extent),
            "input and chunk have different shapes"
        );
        self.recorder.varying(Op::Load(self.index))
    }
}

/// An output with the same shape as the workgroup's row, grid or matrix.
pub struct Output<'r, T = f32> {
    pub(crate) recorder: &'r Recorder,
    pub(crate) element: PhantomData<T>,
}

impl<'r, T> Output<'r, T> {
    /// Store the value that `f` returns for each chunk of the workgroup's row, grid or matrix.
    pub fn store<V: IntoVarying<'r, T>>(self, f: impl FnOnce(Chunk) -> V) -> Stored<'r> {
        let recorder = self.recorder;
        recorder.record_loop(recorder.output_extent(), |chunk| {
            recorder.store_value(f(chunk).into_varying(recorder).id)
        });
        Stored::new()
    }
}
