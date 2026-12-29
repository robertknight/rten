//! Options for choosing the accelerator that runs a model.

/// Specifies which hardware runs supported parts of a model, and the API used to access it.
///
/// Each backend except for [`Cpu`](Self::Cpu) is enabled by the crate feature with the same name.
#[derive(Copy, Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Backend {
    /// Run the whole model on the CPU.
    Cpu,

    /// Use NVIDIA GPUs. The CUDA toolkit must be installed.
    #[cfg(feature = "cuda")]
    Cuda,

    /// Use the GPU in Apple Silicon Macs.
    #[cfg(feature = "metal")]
    Metal,

    /// Use GPUs that support Vulkan 1.3. This is not available on macOS.
    #[cfg(feature = "vulkan")]
    Vulkan,
}

/// Options for running models on a GPU or other accelerator.
///
/// See [`ModelOptions::backend`](crate::ModelOptions::backend).
#[derive(Clone, Debug, Default)]
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub struct BackendOptions {
    pub(super) backend: Option<Backend>,
    pub(super) tf32: bool,
}

impl BackendOptions {
    /// Create options which choose a backend automatically.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set which backend to use.
    ///
    /// By default, this is the preferred one for the current system, out of those enabled by
    /// crate features.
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
