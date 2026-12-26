//! Options for choosing the accelerator that runs a model.

use std::path::PathBuf;

use super::AcceleratorError;
#[cfg(feature = "gpu")]
use super::gpu;
use crate::graph::Graph;

/// Specifies which hardware runs supported parts of a model, and the API used to access it.
///
/// Each backend is enabled by the crate feature with the same name.
#[derive(Copy, Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Backend {
    /// Use the Apple Neural Engine (ANE) in Apple Silicon Macs.
    ///
    /// **This is experimental**. It uses a private macOS API, so it may stop working in
    /// future versions of macOS. It only supports a small number of operators.
    ///
    /// The model is compiled for the ANE the first time that it is run with each
    /// combination of input shapes. This can take several seconds, so use a small number of
    /// input sizes. If the model has an input which masks unused positions, inputs can be
    /// padded to a fixed size. Models whose input shapes change every time they are run,
    /// such as decoders with a key-value cache that grows, are not suitable. Neither are
    /// models where the parts that the ANE supports are split into more than 64 pieces.
    ///
    /// Files used to compile models are kept in `~/Library/Caches/rten/ane`, so that models
    /// don't have to be compiled again when they are next loaded. This includes a half
    /// precision copy of each model's weights. If a model file is moved or modified, new files
    /// are created. The old ones are not deleted automatically.
    /// They can be deleted when no models are using the ANE. macOS stores the compiled code
    /// separately, and may delete it to save space.
    ///
    /// The ANE uses half precision, so results are less accurate than on the CPU, and
    /// large values can overflow.
    #[cfg(feature = "ane")]
    Ane,

    /// Use NVIDIA GPUs. The CUDA toolkit must be installed.
    #[cfg(feature = "cuda")]
    Cuda,

    /// Use NVIDIA GPUs, with kernels written using NVIDIA's cuTile library.
    ///
    /// **This is experimental**. Version 13.2 or later of the CUDA toolkit must be installed.
    /// The first time that a model is run is slow, because kernels are compiled when they
    /// are first used. Compiled kernels are stored in `~/.cache/cutile`.
    #[cfg(feature = "cutile")]
    Cutile,

    /// Use the GPU in Apple Silicon Macs.
    #[cfg(feature = "metal")]
    Metal,

    /// Use the GPU and Apple Neural Engine (ANE) in Apple Silicon Macs, via Apple's MPSGraph
    /// framework.
    ///
    /// **This is experimental**. MPSGraph chooses which hardware runs each part of the model.
    ///
    /// The model is compiled the first time that it is run with each combination of input
    /// shapes after it is loaded. This can take several seconds, so models whose input shapes
    /// change every time they are run are not suitable.
    ///
    /// MPSGraph ends the process if it fails to compile or run part of a model, rather than
    /// reporting an error.
    #[cfg(feature = "mpsgraph")]
    MpsGraph,

    /// Use any GPU which supports Vulkan 1.3 and the optional features that are
    /// needed.
    ///
    /// This is usually slower than the backends for specific types of GPU.
    #[cfg(feature = "vulkan")]
    Vulkan,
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
    /// By default, this is the first GPU backend which is available on the current
    /// system, out of those which are enabled by crate features. Backends for
    /// specific types of GPU are preferred to Vulkan. Backends for other types of
    /// hardware are only used if they are specified here.
    pub fn backend(mut self, backend: Backend) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Set whether matrix multiplications and convolutions can use the TF32 format.
    ///
    /// This is faster, but less accurate. It rounds inputs to about 3 significant
    /// digits. The default is false.
    ///
    /// This only affects the CUDA and cuTile backends, with GPUs based on the Ampere
    /// architecture or later.
    pub fn tf32(mut self, enable: bool) -> Self {
        self.tf32 = enable;
        self
    }
}

/// Run operators in `graph` on an accelerator where possible.
///
/// `model_files` contains the files that the graph was loaded from, or is empty if it was
/// loaded from memory.
///
/// This has no effect if the backend is not available. It fails if there is a problem
/// after connecting to the accelerator, such as not having enough memory for the weights.
#[allow(unused_variables)] // Unused if no backends are supported by the target
pub fn accelerate_graph(
    graph: &mut Graph,
    options: &BackendOptions,
    model_files: &[PathBuf],
) -> Result<(), AcceleratorError> {
    #[cfg(feature = "gpu")]
    let use_gpu = |graph, backend| gpu::accelerate_graph(graph, backend, options.tf32);

    let Some(backend) = options.backend else {
        #[cfg(feature = "gpu")]
        return use_gpu(graph, None);
        #[cfg(not(feature = "gpu"))]
        return Ok(());
    };
    match backend {
        #[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
        Backend::Ane => super::ane::accelerate_graph(graph, model_files),
        #[cfg(all(
            feature = "ane",
            not(all(target_os = "macos", target_arch = "aarch64"))
        ))]
        Backend::Ane => Ok(()),
        #[cfg(feature = "cuda")]
        Backend::Cuda => use_gpu(graph, Some(gpu::GpuBackend::Cuda)),
        #[cfg(feature = "cutile")]
        Backend::Cutile => use_gpu(graph, Some(gpu::GpuBackend::Cutile)),
        #[cfg(feature = "metal")]
        Backend::Metal => use_gpu(graph, Some(gpu::GpuBackend::Metal)),
        #[cfg(all(feature = "mpsgraph", target_os = "macos", target_arch = "aarch64"))]
        Backend::MpsGraph => super::mpsgraph::accelerate_graph(graph),
        #[cfg(all(
            feature = "mpsgraph",
            not(all(target_os = "macos", target_arch = "aarch64"))
        ))]
        Backend::MpsGraph => Ok(()),
        #[cfg(feature = "vulkan")]
        Backend::Vulkan => use_gpu(graph, Some(gpu::GpuBackend::Vulkan)),
    }
}
