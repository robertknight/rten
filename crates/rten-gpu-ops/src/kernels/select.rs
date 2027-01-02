//! Selects elements from two tensors, using a kernel which is written using
//! [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{Builder, Fields, KernelTemplate, Slots, inputs, params};

use super::dims::{element_index, tensor_position};
use crate::shape::MAX_DIMS;

inputs! {
    /// Inputs of [`Select`].
    pub(crate) struct SelectInputs<T> {
        pub cond: T,
        pub a: T,
        pub b: T,
    }
}

params! {
    /// The shape and strides are innermost first. The shape is padded at the end with ones.
    pub(crate) struct SelectParams {
        pub shape: [u32; MAX_DIMS],
        pub cond_strides: [u32; MAX_DIMS],
        pub a_strides: [u32; MAX_DIMS],
        pub b_strides: [u32; MAX_DIMS],
        pub out_strides: [u32; MAX_DIMS],
    }
}

/// Select elements from `a` where `cond` is not zero, or `b` otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Select;

impl KernelTemplate for Select {
    const NAME: &'static str = "select";
    type Inputs = SelectInputs;
    type Params = SelectParams;

    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<SelectInputs>, p: Fields<'k, SelectParams>) {
        let cond = k.typed_input::<i32>(inputs.cond);
        let a = k.input(inputs.a);
        let b = k.input(inputs.b);
        let output = k.output();

        let position = tensor_position(k, p.shape);
        let index = |strides| element_index(position, strides);
        let is_selected = k.let_("cond_value", cond.load(index(p.cond_strides)));
        let a = k.let_("a_value", a.load(index(p.a_strides)));
        let b = k.let_("b_value", b.load(index(p.b_strides)));
        output.store(index(p.out_strides), is_selected.equals(0).select(b, a));
    }
}
