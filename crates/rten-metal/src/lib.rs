//! Runs kernels on Apple GPUs using [Metal](https://developer.apple.com/metal/).
//!
//! This implements the interfaces in [`rten_gpu`], which are used by rten to run
//! parts of a model on the GPU on macOS.
#![cfg(target_os = "macos")]

mod device;

pub use device::MetalDevice;
