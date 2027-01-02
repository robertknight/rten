//! Sets every element of a tensor to the same value, using a kernel which is written using
//! [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{Builder, Fields, KernelTemplate, params};

params! {
    pub(crate) struct FillParams {
        pub value: f32,
    }
}

/// Set each element to the same value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Fill;

impl KernelTemplate for Fill {
    const NAME: &'static str = "fill";
    type Inputs = ();
    type Params = FillParams;

    fn record<'k>(&self, k: Builder<'k>, _: (), p: Fields<'k, FillParams>) {
        let output = k.output();
        let [i] = k.thread_position(["i"]);
        output.store(i, p.value);
    }
}
