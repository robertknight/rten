//! Code shared by the examples.

use rten::ModelOptions;
#[cfg(any(feature = "ane", feature = "metal"))]
use rten::{Backend, BackendOptions};

/// Return options for loading a model which can run on an accelerator.
///
/// The accelerator is the Apple Neural Engine if the `ane` feature is enabled, or the GPU if
/// the `metal` feature is enabled. Otherwise the model runs on the CPU.
///
/// This is not used for decoders which generate one token at a time. The Neural Engine would
/// have to compile them again for each token, because the size of the key-value cache changes.
pub fn accelerated_model_options() -> ModelOptions {
    #[cfg_attr(not(any(feature = "ane", feature = "metal")), allow(unused_mut))]
    let mut options = ModelOptions::with_all_ops();
    #[cfg(feature = "ane")]
    options.backend(BackendOptions::new().backend(Backend::Ane));
    #[cfg(all(feature = "metal", not(feature = "ane")))]
    options.backend(BackendOptions::new().backend(Backend::Metal));
    options
}
