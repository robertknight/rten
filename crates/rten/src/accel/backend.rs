//! Options for choosing the accelerator that runs a model.

use super::AcceleratorError;
use super::gpu;
use crate::graph::Graph;

/// Specifies which hardware runs supported parts of a model, and the API used to access it.
///
/// Each backend is enabled by the crate feature with the same name.
#[derive(Copy, Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Backend {
    /// Use NVIDIA GPUs. The CUDA toolkit must be installed.
    #[cfg(feature = "cuda")]
    Cuda,

    /// Use the GPU in Apple Silicon Macs.
    #[cfg(feature = "metal")]
    Metal,
}

/// Options for running models on a GPU or other accelerator.
///
/// See [`ModelOptions::backend`](crate::ModelOptions::backend).
#[derive(Clone, Debug, Default)]
pub struct BackendOptions {
    backend: Option<Backend>,
    tf32: bool,
}

impl BackendOptions {
    /// Create options which choose a backend automatically.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set which backend to use.
    ///
    /// By default, this is the first one which is available on the current system, out of
    /// those which are enabled by crate features.
    pub fn backend(mut self, backend: Backend) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Set whether matrix multiplications and convolutions can use the TF32 format.
    ///
    /// This is faster, but less accurate. It rounds inputs to about 3 significant
    /// digits. The default is false.
    ///
    /// This only affects the CUDA backend, with GPUs based on the Ampere architecture or
    /// later.
    pub fn tf32(mut self, enable: bool) -> Self {
        self.tf32 = enable;
        self
    }
}

/// Run operators in `graph` on an accelerator where possible.
///
/// This has no effect if the backend is not available. It fails if there is a problem
/// after connecting to the accelerator, such as not having enough memory for the weights.
pub fn accelerate_graph(
    graph: &mut Graph,
    options: &BackendOptions,
) -> Result<(), AcceleratorError> {
    gpu::accelerate_graph(graph, options.backend, options.tf32)
}
