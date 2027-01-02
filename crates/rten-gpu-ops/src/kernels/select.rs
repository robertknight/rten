//! Selects elements from two tensors, using a kernel which is written using
//! [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{Builder, Expr, Fields, KernelTemplate, Slots, inputs, params};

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
    }
}

/// Select elements from `a` where `cond` is not zero, or `b` otherwise. The output is contiguous.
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

        // Threads have three dimensions. The last one contains all of the outer dimensions.
        let [x, y, outer] = k.thread_position(["x", "y", "outer"]);
        let z = k.let_("z", outer % p.shape[2]);
        let w = k.let_("w", outer / p.shape[2] % p.shape[3]);
        let rest = k.let_("rest", outer / p.shape[2] / p.shape[3]);
        let v = k.let_("v", rest % p.shape[4]);
        let u = k.let_("u", rest / p.shape[4]);
        let index = |strides: [Expr<'k, u32>; MAX_DIMS]| {
            (std::iter::zip([x, y, z, w, v, u], strides))
                .map(|(position, stride)| position * stride)
                .reduce(|x, y| x + y)
                .expect("should have at least one dimension")
        };

        let is_selected = k.let_("cond_value", cond.load(index(p.cond_strides)));
        let a = k.let_("a_value", a.load(index(p.a_strides)));
        let b = k.let_("b_value", b.load(index(p.b_strides)));
        let out_index = (outer * p.shape[1] + y) * p.shape[0] + x;
        output.store(out_index, is_selected.equals(0).select(b, a));
    }
}
