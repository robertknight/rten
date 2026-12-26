//! Accelerator which runs operators on a GPU.
//!
//! This is independent of the type of GPU. It uses the interfaces in
//! [`rten_gpu`], which are implemented by a separate crate for each backend.

use std::sync::{Arc, Mutex};

use rten_gpu::{Device, GpuError};

use super::AcceleratorError;
use crate::graph::Graph;

mod executor;
mod operators;

/// API used to access the GPU.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum GpuBackend {
    #[cfg(feature = "cuda")]
    Cuda,
    #[cfg(feature = "cutile")]
    Cutile,
    #[cfg(feature = "metal")]
    Metal,
    #[cfg(feature = "vulkan")]
    Vulkan,
}

impl GpuBackend {
    /// Backends to try if one is not specified, in order of preference.
    ///
    /// Vulkan is last because it is usually slower than the others. cuTile is not included
    /// because it is experimental.
    const AUTOMATIC: &[GpuBackend] = &[
        #[cfg(feature = "metal")]
        Self::Metal,
        #[cfg(feature = "cuda")]
        Self::Cuda,
        #[cfg(feature = "vulkan")]
        Self::Vulkan,
    ];

    /// Return a connection to the GPU which is shared by all models.
    fn shared_device(self) -> Result<Arc<dyn Device>, AcceleratorError> {
        static DEVICES: Mutex<Vec<(GpuBackend, Arc<dyn Device>)>> = Mutex::new(Vec::new());

        let mut devices = DEVICES.lock().unwrap();
        if let Some((_, device)) = devices.iter().find(|(backend, _)| *backend == self) {
            return Ok(device.clone());
        }
        let device = self.connect()?;
        devices.push((self, device.clone()));
        Ok(device)
    }

    fn connect(self) -> Result<Arc<dyn Device>, GpuError> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda => Ok(Arc::new(rten_cuda::CudaDevice::new()?)),
            #[cfg(feature = "cutile")]
            Self::Cutile => Ok(Arc::new(rten_cutile::CutileDevice::new()?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal => Ok(Arc::new(rten_metal::MetalDevice::new()?)),
            #[cfg(all(feature = "metal", not(target_os = "macos")))]
            Self::Metal => Err(GpuError::Unsupported("Metal is only available on macOS")),
            #[cfg(feature = "vulkan")]
            Self::Vulkan => Ok(Arc::new(rten_vulkan::VulkanDevice::new()?)),
        }
    }
}

/// Return a connection to the GPU using the first backend that is available.
fn automatic_device() -> Result<Arc<dyn Device>, AcceleratorError> {
    let mut errors = Vec::new();
    for backend in GpuBackend::AUTOMATIC {
        match backend.shared_device() {
            Ok(device) => return Ok(device),
            Err(err) => errors.push(format!("{backend:?}: {err}")),
        }
    }
    Err(AcceleratorError(format!(
        "no GPU backend is available ({})",
        errors.join(", ")
    )))
}

/// Run operators in `graph` on a GPU where possible.
///
/// This uses the first backend that is available if `backend` is `None`. See
/// [`BackendOptions::tf32`](super::BackendOptions::tf32) for the meaning of `tf32`.
///
/// This has no effect if no GPU is available. It fails if there is a problem after
/// connecting to the GPU, such as not having enough memory for the weights.
pub fn accelerate_graph(
    graph: &mut Graph,
    backend: Option<GpuBackend>,
    tf32: bool,
) -> Result<(), AcceleratorError> {
    let connect = || {
        let device = match backend {
            Some(backend) => backend.shared_device(),
            None => automatic_device(),
        };
        device
            .inspect_err(|err| {
                if super::debug_enabled() {
                    eprintln!("GPU: {err}");
                }
            })
            .ok()
    };
    if let Some(mut executor) = executor::GpuExecutor::new(connect, graph)? {
        executor.set_tf32(tf32);
        graph.set_accelerator(Some(Arc::new(executor)));
    }
    Ok(())
}

#[cfg(all(
    test,
    any(
        all(feature = "metal", target_os = "macos"),
        all(feature = "cuda", not(target_os = "macos")),
        feature = "vulkan"
    )
))]
mod tests {
    use std::sync::Arc;

    use super::{GpuBackend, automatic_device};

    #[test]
    fn test_automatic_device() {
        let expected = [
            #[cfg(all(feature = "metal", target_os = "macos"))]
            GpuBackend::Metal,
            #[cfg(all(feature = "cuda", not(target_os = "macos")))]
            GpuBackend::Cuda,
            #[cfg(feature = "vulkan")]
            GpuBackend::Vulkan,
        ][0];
        let device = automatic_device().unwrap();
        assert!(Arc::ptr_eq(&device, &expected.shared_device().unwrap()));
    }
}
