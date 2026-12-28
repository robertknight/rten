//! Code shared by the examples.

use rten::ModelOptions;
#[cfg(feature = "metal")]
use rten::{Backend, BackendOptions};

/// Return options for loading a model which can run on a GPU.
///
/// The model runs on the GPU if the `metal` feature is enabled, or the CPU otherwise. This is
/// not used for decoders which generate one token at a time.
pub fn accelerated_model_options() -> ModelOptions {
    #[cfg_attr(not(feature = "metal"), allow(unused_mut))]
    let mut options = ModelOptions::with_all_ops();
    #[cfg(feature = "metal")]
    options.backend(BackendOptions::new().backend(Backend::Metal));
    options
}
