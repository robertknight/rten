//! Runs kernels on GPUs using [Vulkan](https://www.vulkan.org).
//!
//! This implements the interfaces in [`rten_gpu`], which are used by rten to run
//! parts of a model on the GPU.
//!
//! The Vulkan library is loaded when connecting to a device. The device must support
//! Vulkan 1.3. Kernels are translated directly to SPIR-V, so a shader compiler is not
//! needed.

mod commands;
mod context;
mod device;

pub use device::VulkanDevice;
