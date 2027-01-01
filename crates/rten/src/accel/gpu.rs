//! Accelerator which runs operators on a GPU.
//!
//! This is independent of the type of GPU. It uses the interfaces in
//! [`rten_gpu`], which are implemented by a separate crate for each backend.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use rten_gpu::{Device, GpuError};

use super::{AcceleratorError, Backend, BackendOptions};
use crate::graph::Graph;
use crate::ops::If;

mod attention;
mod executor;
mod operators;

use executor::{GpuExecutor, UploadedConstants};

pub use operators::GpuOp;

impl Backend {
    /// Backends to try if one is not specified, in order of preference.
    const AUTOMATIC: &[Backend] = &[
        #[cfg(feature = "metal")]
        Self::Metal,
        #[cfg(feature = "cuda")]
        Self::Cuda,
        #[cfg(feature = "vulkan")]
        Self::Vulkan,
    ];

    /// Return a connection to the GPU which is shared by all models.
    ///
    /// Panics if this is [`Backend::Cpu`].
    fn shared_device(self) -> Result<Arc<dyn Device>, AcceleratorError> {
        static DEVICES: Mutex<Vec<(Backend, Arc<dyn Device>)>> = Mutex::new(Vec::new());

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
            Self::Cpu => panic!("the CPU backend does not use a GPU"),
            #[cfg(feature = "cuda")]
            Self::Cuda => Ok(Arc::new(rten_cuda::CudaDevice::new()?)),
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
    for backend in Backend::AUTOMATIC {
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
/// This includes operators in the branches of `If` operators.
///
/// This has no effect if the backend is [`Backend::Cpu`] or is not available. It fails if there is
/// a problem after connecting to the GPU, such as not having enough memory for the weights.
pub fn accelerate_graph(graph: &Graph, options: &BackendOptions) -> Result<(), AcceleratorError> {
    if options.backend == Some(Backend::Cpu) {
        return Ok(());
    }
    let connect_error = RefCell::new(None);
    let connect = || {
        let device = match options.backend {
            Some(backend) => backend.shared_device(),
            None => automatic_device(),
        };
        device
            .inspect_err(|err| {
                if super::debug_enabled() {
                    eprintln!("GPU: {err}");
                }
                connect_error.replace(Some(err.to_string()));
            })
            .ok()
    };
    let uses_gpu = add_executors(
        graph,
        &connect,
        options.tf32,
        &mut UploadedConstants::default(),
    )?;
    if !uses_gpu {
        let reason = connect_error
            .take()
            .unwrap_or_else(|| "no operators are worth running on it".to_string());
        graph.set_accelerator_unused_reason(reason);
    }
    Ok(())
}

/// Create executors for a graph and the branches of `If` operators.
///
/// Each graph has its own executor, so values that are passed between graphs are
/// copied to the CPU. The bodies of `Loop` and `Scan` operators don't use the GPU,
/// because this would happen in every iteration.
///
/// Returns true if any executors were created.
fn add_executors(
    graph: &Graph,
    connect: &dyn Fn() -> Option<Arc<dyn Device>>,
    tf32: bool,
    constants: &mut UploadedConstants,
) -> Result<bool, AcceleratorError> {
    let mut uses_gpu = false;
    if let Some(mut executor) = GpuExecutor::new(connect, graph, constants)? {
        executor.set_tf32(tf32);
        graph.set_accelerator(Arc::new(executor));
        uses_gpu = true;
    }
    for (_, node) in graph.iter() {
        if let Some(op_node) = node.as_operator()
            && let Some(if_op) = op_node.operator().downcast_ref::<If>()
        {
            for branch in [&if_op.then_branch, &if_op.else_branch] {
                uses_gpu |= add_executors(branch, connect, tf32, constants)?;
            }
        }
    }
    Ok(uses_gpu)
}

#[cfg(all(
    test,
    feature = "onnx_format",
    any(
        all(feature = "metal", target_os = "macos"),
        all(feature = "cuda", not(target_os = "macos")),
        all(feature = "vulkan", not(target_os = "macos"))
    )
))]
mod tests {
    use std::cell::Cell;
    use std::sync::Arc;

    use rten_onnx::onnx;
    use rten_tensor::Tensor;
    use rten_tensor::prelude::*;
    use rten_tensor::rng::XorShiftRng;
    use rten_tensor::test_util::expect_equal_with_tolerance;

    use super::executor::UploadedConstants;
    use super::{Backend, add_executors, automatic_device};
    use crate::graph::Dimension;
    use crate::model::ModelOptions;
    use crate::model::onnx_builder::{
        GraphProtoExt, NodeProtoExt, ValueInfoProtoExt, create_node, create_tensor_from_view,
        create_value_info,
    };

    /// Test a model where both branches of an `If` operator use the same weights.
    #[test]
    fn test_if_branches() {
        let mut rng = XorShiftRng::new(1234);
        let weights = Tensor::<f32>::rand(&[64, 1024], &mut rng);
        let branch = |activation| {
            onnx::GraphProto::default()
                .with_node(
                    create_node("MatMul")
                        .with_input("x")
                        .with_input("weights")
                        .with_output("product"),
                )
                .with_node(
                    create_node(activation)
                        .with_input("product")
                        .with_output("result"),
                )
                .with_output(create_value_info("result"))
        };
        let if_node = create_node("If")
            .with_input("cond")
            .with_attr("then_branch", branch("Relu"))
            .with_attr("else_branch", branch("Sigmoid"))
            .with_output("y");
        let x_shape = [Dimension::Symbolic("n".to_string()), Dimension::Fixed(64)];
        let model = onnx::GraphProto::default()
            .with_initializer(create_tensor_from_view("weights", weights.view()))
            .with_input(
                create_value_info("cond")
                    .with_dtype(onnx::DataType::BOOL)
                    .with_shape(&[]),
            )
            .with_input(
                create_value_info("x")
                    .with_dtype(onnx::DataType::FLOAT)
                    .with_shape(&x_shape),
            )
            .with_node(if_node)
            .with_output(create_value_info("y"))
            .into_model();
        let model = ModelOptions::with_all_ops()
            .load(model.write_buf().unwrap())
            .unwrap();

        let x = Tensor::<f32>::rand(&[3, 64], &mut rng);
        let run = |cond: i32| -> Tensor<f32> {
            let inputs = model.input_ids().iter().copied();
            let inputs = inputs
                .zip([Tensor::from(cond).into(), x.view().into()])
                .collect();
            let [y] = model.run_n(inputs, [model.output_ids()[0]], None).unwrap();
            y.try_into().unwrap()
        };
        let conditions = [0, 1];
        let expected = conditions.map(run);

        let n_executors = Cell::new(0);
        let connect = || {
            n_executors.update(|n| n + 1);
            Some(automatic_device().unwrap())
        };
        let mut constants = UploadedConstants::default();
        let uses_gpu = add_executors(model.graph(), &connect, false, &mut constants).unwrap();
        assert!(uses_gpu);
        assert_eq!(n_executors.get(), 2);
        assert_eq!(constants.len(), 1);

        for (cond, expected) in conditions.into_iter().zip(expected) {
            expect_equal_with_tolerance(&run(cond), &expected, 1e-4, 0.).unwrap();
        }
    }

    #[test]
    fn test_automatic_device() {
        let expected = [
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Backend::Metal,
            #[cfg(all(feature = "cuda", not(target_os = "macos")))]
            Backend::Cuda,
            #[cfg(all(feature = "vulkan", not(target_os = "macos")))]
            Backend::Vulkan,
        ][0];
        let device = automatic_device().unwrap();
        assert!(Arc::ptr_eq(&device, &expected.shared_device().unwrap()));
    }
}
