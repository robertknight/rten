//! Kernels for NVIDIA GPUs using [cuTile Rust](https://github.com/NVIDIA/cuda-rust).
//!
//! This implements the interfaces in [`rten_gpu`], which are used by rten to run
//! parts of a model on the GPU. It is an experimental alternative to rten-cuda. Kernels
//! are written in Rust, using operations on small arrays ("tiles"), and there is no
//! dependency on cuBLAS or NVRTC.
//!
//! Kernels are compiled when they are first used, by running the `tileiras` program from the
//! CUDA toolkit. Version 13.2 or later is needed. The environment variable
//! `CUDA_TOOLKIT_PATH` sets the location of the toolkit.

mod commands;
mod device;
mod kernels;
mod launch;

pub use device::CutileDevice;
