//! Runs kernels on NVIDIA GPUs using [CUDA](https://developer.nvidia.com/cuda-toolkit).
//!
//! This implements the interfaces in [`rten_gpu`], which are used by rten to run
//! parts of a model on the GPU.
//!
//! The NVIDIA driver, NVRTC and cuBLAS libraries are loaded when connecting to a
//! device. NVRTC and cuBLAS are part of the CUDA toolkit.

mod commands;
mod device;

pub use device::CudaDevice;
