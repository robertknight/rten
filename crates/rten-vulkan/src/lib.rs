//! Kernels for GPUs using [Vulkan](https://www.vulkan.org).
//!
//! This implements the interfaces in [`rten_gpu`], which are used by rten to run
//! parts of a model on the GPU. It requires a device that supports Vulkan 1.3.
//!
//! The shaders in `src/shaders` are compiled ahead of time. After changing them
//! or the definitions of operations and shared kernels in rten-gpu, run
//! `src/shaders/build.sh`.

mod commands;
mod context;
mod device;

pub use device::VulkanDevice;
