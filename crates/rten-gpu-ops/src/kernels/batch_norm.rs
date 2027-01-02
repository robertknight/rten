//! Batch normalization, which is written using [`rten_gpu_kernel_ng`].

use rten_gpu_kernel_ng::{Builder, Fields, KernelTemplate, Slots, inputs, params};

inputs! {
    /// Inputs of [`BatchNorm`]. All of them except for `a` have one element for each channel.
    pub(crate) struct BatchNormInputs<T> {
        pub a: T,
        pub scale: T,
        pub bias: T,
        pub mean: T,
        pub variance: T,
    }
}

params! {
    pub(crate) struct BatchNormParams {
        pub channels: u32,

        /// Number of elements in each channel.
        pub channel_len: u32,
        pub epsilon: f32,
    }
}

/// Normalize each channel of an `[N, C, ...]` tensor, given its mean and variance.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BatchNorm;

impl KernelTemplate for BatchNorm {
    const NAME: &'static str = "batch_norm";
    type Inputs = BatchNormInputs;
    type Params = BatchNormParams;

    fn record<'k>(
        &self,
        k: Builder<'k>,
        inputs: Slots<BatchNormInputs>,
        p: Fields<'k, BatchNormParams>,
    ) {
        let a = k.input(inputs.a);
        let scale = k.input(inputs.scale);
        let bias = k.input(inputs.bias);
        let mean = k.input(inputs.mean);
        let variance = k.input(inputs.variance);
        let output = k.output();
        let [element, channel, batch] = k.thread_position(["element", "channel", "batch"]);

        let index = k.let_(
            "index",
            (batch * p.channels + channel) * p.channel_len + element,
        );
        let x = k.let_("x", a.load(index));
        let scale = k.let_("scale_value", scale.load(channel));
        let bias = k.let_("bias_value", bias.load(channel));
        let mean = k.let_("mean_value", mean.load(channel));
        let variance = k.let_("variance_value", variance.load(channel));
        let multiplier = scale / (variance + p.epsilon).sqrt();
        output.store(index, (x - mean) * multiplier + bias);
    }
}
