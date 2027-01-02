//! Runs operators on the GPU.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use rten_gpu::Tensor as GpuTensor;
use rten_gpu::{BufferPool as GpuBufferPool, DataType as GpuDataType, Device, Element};
use rten_gpu_ops::OpEncoder;
use rten_tensor::prelude::*;
use rten_tensor::{Tensor, TensorView};
use rustc_hash::FxHashMap;

use super::operators::{GpuInput, GpuOp, InputValues, convert_op, unsupported};
use crate::accel::support::{OpSupport, promote_light_ops};
use crate::accel::{
    Accelerator, AcceleratorError, AcceleratorRun, HostValues, IsLastUse, RunOpError, debug_enabled,
};
use crate::buffer_pool::{AutoReturn, BufferPool};
use crate::env::env_flag;
use crate::graph::{Graph, Node, NodeId, OperatorNode, TypedConstant};
use crate::operator::{InputList, OpRunContext};
use crate::value::{DataType, Value, ValueType, ValueView};

/// Return true if an operator uses the values of inputs which contain floats.
fn uses_float_values(graph: &Graph, op_node: &OperatorNode) -> bool {
    let is_float = |id: &NodeId| {
        let dtype = graph.get_node(*id).and_then(|node| node.dtype());
        dtype == Some(ValueType::Tensor(DataType::Float))
    };
    !op_node.operator().uses_only_shape() && op_node.input_ids().iter().flatten().any(is_float)
}

/// Unsupported operators with the same name and reason.
struct UnsupportedOps<'a> {
    name: &'a str,
    reason: String,
    count: usize,
}

/// Supported and unsupported operators in a graph.
type SupportedOps<'a> = (FxHashMap<NodeId, GpuOp>, Vec<UnsupportedOps<'a>>);

/// Find operators which can run on the GPU.
fn supported_ops(graph: &Graph) -> SupportedOps<'_> {
    let mut ops = FxHashMap::default();
    let mut unsupported: Vec<UnsupportedOps> = Vec::new();
    for (op_id, node) in graph.iter() {
        let Some(op_node) = node.as_operator() else {
            continue;
        };
        match convert_op(graph, op_node) {
            Ok(op) => {
                ops.insert(op_id, op);
            }
            // Many operators on integers compute shapes, so they run on the CPU.
            Err(_) if !uses_float_values(graph, op_node) => {}
            Err(err) => {
                let name = op_node.operator().name();
                let reason = err.to_string();
                match (unsupported.iter_mut()).find(|op| op.name == name && op.reason == reason) {
                    Some(op) => op.count += 1,
                    None => unsupported.push(UnsupportedOps {
                        name,
                        reason,
                        count: 1,
                    }),
                }
            }
        }
    }
    promote_light_ops(graph, &mut ops);
    (ops, unsupported)
}

/// Identifies the data of a constant by its address, shape and strides.
type ConstantKey = (*const (), Vec<usize>, Vec<usize>);

/// Constants which have been copied to the GPU.
///
/// This allows graphs which use the same weights, such as the branches of an `If`
/// operator, to share one copy. It must not outlive the graphs.
#[derive(Default)]
pub struct UploadedConstants(FxHashMap<ConstantKey, GpuTensor>);

impl UploadedConstants {
    /// Copy a constant to the GPU, or reuse the existing copy if there is one.
    fn upload<T: Element>(
        &mut self,
        device: &dyn Device,
        constant: TensorView<T>,
    ) -> Result<GpuTensor, AcceleratorError> {
        let key = (
            constant.data_ptr().cast(),
            constant.shape().to_vec(),
            constant.strides().to_vec(),
        );
        if let Some(tensor) = self.0.get(&key) {
            return Ok(tensor.clone());
        }
        let tensor = device.tensor(constant.to_contiguous().data(), constant.shape())?;
        self.0.insert(key, tensor.clone());
        Ok(tensor)
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

/// Runs operators in a graph using the operations in rten-gpu-ops.
pub struct GpuExecutor {
    device: Arc<dyn Device>,

    /// Whether matrix multiplications can use TF32.
    tf32: bool,

    /// Operators which can run on the GPU.
    ops: FxHashMap<NodeId, GpuOp>,

    /// Constants used by `ops`.
    constants: FxHashMap<NodeId, GpuTensor>,

    /// Buffers for temporary values. Each concurrent run uses its own pool.
    pools: Mutex<Vec<GpuBufferPool>>,

    /// Run operators on the GPU even if this is not worthwhile.
    always_use_gpu: bool,
}

impl std::fmt::Debug for GpuExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuExecutor")
            .field("device", &self.device.name())
            .field("n_ops", &self.ops.len())
            .finish_non_exhaustive()
    }
}

impl GpuExecutor {
    /// Create an executor for a graph, whose nodes must not change afterwards.
    ///
    /// Returns `None` if there are no operators that are worth running on the
    /// GPU, or if `connect` does because no GPU is available. In the first case
    /// `connect` is not called.
    ///
    /// Fails if the weights can't be copied to the GPU. Weights which are already in
    /// `uploaded` are not copied again.
    pub fn new(
        connect: impl FnOnce() -> Option<Arc<dyn Device>>,
        graph: &Graph,
        uploaded: &mut UploadedConstants,
    ) -> Result<Option<GpuExecutor>, AcceleratorError> {
        let (ops, unsupported) = supported_ops(graph);
        if debug_enabled() {
            eprintln!("GPU: {} operators supported", ops.len());
            for UnsupportedOps {
                name,
                reason,
                count,
            } in unsupported
            {
                eprintln!("  {count} {name} unsupported: {reason}");
            }
        }
        if !ops.values().any(|op| op.support == OpSupport::Heavy) {
            return Ok(None);
        }

        let Some(device) = connect() else {
            return Ok(None);
        };
        if debug_enabled() {
            eprintln!("GPU: using {}", device.name());
        }
        Self::with_ops(device, graph, ops, uploaded).map(Some)
    }

    /// Create an executor which runs `ops`, and copy their weights to the GPU.
    fn with_ops(
        device: Arc<dyn Device>,
        graph: &Graph,
        ops: FxHashMap<NodeId, GpuOp>,
        uploaded: &mut UploadedConstants,
    ) -> Result<GpuExecutor, AcceleratorError> {
        let mut constants = FxHashMap::default();
        for input in ops.values().flat_map(|op| &op.inputs) {
            if let Some(Node::Constant(constant)) = graph.get_node(input.id)
                && !constants.contains_key(&input.id)
            {
                let tensor = if let Some(view) = TypedConstant::<f32>::as_typed_view(constant) {
                    uploaded.upload(device.as_ref(), view)?
                } else if let Some(view) = TypedConstant::<i32>::as_typed_view(constant) {
                    uploaded.upload(device.as_ref(), view)?
                } else {
                    continue;
                };
                constants.insert(input.id, tensor);
            }
        }
        Ok(GpuExecutor {
            device,
            tf32: false,
            ops,
            constants,
            pools: Mutex::new(Vec::new()),
            always_use_gpu: false,
        })
    }

    /// Create an executor which runs as many operators as possible on the GPU,
    /// and fails if the GPU can't run an operator with floating point inputs.
    #[cfg(test)]
    pub fn new_for_testing(
        device: Arc<dyn Device>,
        graph: &Graph,
    ) -> Result<GpuExecutor, AcceleratorError> {
        let (ops, unsupported) = supported_ops(graph);
        if let Some(UnsupportedOps { reason, .. }) = unsupported.into_iter().next() {
            return Err(AcceleratorError(reason));
        }
        let mut executor = Self::with_ops(device, graph, ops, &mut UploadedConstants::default())?;
        executor.always_use_gpu = true;
        Ok(executor)
    }

    /// Set whether matrix multiplications can use TF32.
    pub fn set_tf32(&mut self, enabled: bool) {
        self.tf32 = enabled;
    }
}

impl Accelerator for GpuExecutor {
    fn start_run(&self, profile: bool) -> Result<Box<dyn AcceleratorRun + '_>, AcceleratorError> {
        let pool = self.pools.lock().unwrap().pop().unwrap_or_default();
        let mut encoder = OpEncoder::new(self.device.as_ref(), pool)?;
        encoder.set_tf32(self.tf32);
        Ok(Box::new(GpuRun {
            executor: self,
            encoder,
            tensors: FxHashMap::default(),
            profile,
            debug: debug_enabled(),
            verify: env_flag("RTEN_ACCEL_VERIFY", false),
            stats: Stats::default(),
        }))
    }
}

#[derive(Default)]
struct Stats {
    /// Time in seconds that the GPU spent running operators.
    gpu_time: f64,

    n_ops: usize,

    /// Number of times that the CPU waited for the GPU.
    n_waits: usize,

    /// Number of values copied from the GPU.
    n_reads: usize,
}

struct GpuRun<'a> {
    executor: &'a GpuExecutor,
    encoder: OpEncoder<'a>,

    /// Values in GPU memory, other than constants.
    tensors: FxHashMap<NodeId, GpuTensor>,

    /// Record the time taken by each operator.
    profile: bool,

    debug: bool,
    verify: bool,
    stats: Stats,
}

impl GpuRun<'_> {
    /// Get a value or constant, copying it to the GPU if necessary.
    fn tensor(
        &mut self,
        id: NodeId,
        host_values: &HostValues,
        pool: &BufferPool,
    ) -> Result<GpuTensor, RunOpError> {
        let existing = self.executor.constants.get(&id);
        if let Some(tensor) = existing.or_else(|| self.tensors.get(&id)) {
            return Ok(tensor.clone());
        }
        let tensor = match host_values(id) {
            Some(ValueView::FloatTensor(view)) => {
                let data = view.to_contiguous_in(pool).auto_return(pool);
                self.encoder.tensor(data.data(), data.shape())?
            }
            Some(ValueView::Int32Tensor(view)) => {
                let data = view.to_contiguous_in(pool).auto_return(pool);
                self.encoder.tensor(data.data(), data.shape())?
            }
            _ => return unsupported("expected float or integer input"),
        };
        // Keep the tensor in case it is used again.
        self.tensors.insert(id, tensor.clone());
        Ok(tensor)
    }

    fn encode(
        &mut self,
        op: &GpuOp,
        op_node: &OperatorNode,
        host_values: &HostValues,
        is_last_use: &IsLastUse,
        pool: &BufferPool,
    ) -> Result<(), RunOpError> {
        let tensors = op
            .inputs
            .iter()
            .map(|input| {
                let tensor = self.tensor(input.id, host_values, pool)?;
                Ok(match &input.perm {
                    Some(perm) => tensor.permute(perm)?,
                    None => tensor,
                })
            })
            .collect::<Result<Vec<_>, RunOpError>>()?;
        // Other values can use the same buffer, if they are the result of an operator such
        // as `Reshape`.
        let can_overwrite = |(input, tensor): (&GpuInput, &GpuTensor)| {
            is_last_use(input.id)
                && !self.executor.constants.contains_key(&input.id)
                // The input is also used to verify the output.
                && !self.verify
                && self
                    .tensors
                    .iter()
                    .all(|(id, other)| *id == input.id || !other.shares_buffer(tensor))
        };
        let can_overwrite = op.inputs.iter().zip(&tensors).map(can_overwrite).collect();

        // Read inputs which were computed by the GPU, but are used by the CPU.
        let is_missing = |id: &NodeId| host_values(*id).is_none();
        let missing: Vec<NodeId> = op.cpu_inputs.iter().copied().filter(is_missing).collect();
        let cpu_values: FxHashMap<NodeId, Value> = self.read(&missing, pool)?.into_iter().collect();
        let host_values = &|id: NodeId| match cpu_values.get(&id) {
            Some(value) => Some(value.as_view()),
            None => host_values(id),
        };

        let inputs = InputValues {
            tensors,
            can_overwrite,
            host_values,
        };
        let outputs = (op.encode)(&inputs, &mut self.encoder)?;
        for (id, output) in op_node.output_ids().iter().zip(outputs) {
            if let Some(id) = id {
                self.tensors.insert(*id, output);
            }
        }
        Ok(())
    }

    /// Copy a contiguous tensor to the CPU's memory.
    fn read_tensor<T: Element>(
        &mut self,
        tensor: &GpuTensor,
        pool: &BufferPool,
    ) -> Result<Tensor<T>, AcceleratorError> {
        let mut data: Vec<T> = pool.alloc(tensor.len());
        self.encoder.read(tensor, &mut data)?;
        Ok(Tensor::from_data(tensor.shape(), data))
    }

    /// Run an operator on the CPU, using the same inputs as the GPU, and print
    /// the largest difference between the results.
    fn print_diff(
        &mut self,
        op_node: &OperatorNode,
        host_values: &HostValues,
        pool: &BufferPool,
    ) -> Result<(), AcceleratorError> {
        let input_ids: Vec<NodeId> = op_node.input_ids().iter().copied().flatten().collect();
        let gpu_inputs: FxHashMap<NodeId, Value> =
            self.read(&input_ids, pool)?.into_iter().collect();
        let mut inputs = InputList::new();
        for id in op_node.input_ids() {
            inputs.push_optional(id.and_then(|id| match gpu_inputs.get(&id) {
                Some(value) => Some(value.as_view()),
                None => host_values(id),
            }));
        }
        let ctx = OpRunContext::new(pool, &inputs, op_node.output_mask());
        let expected = op_node
            .operator()
            .run(&ctx)
            .map_err(|err| AcceleratorError(err.to_string()))?;

        for (id, expected) in op_node.output_ids().iter().zip(expected) {
            let Some(id) = id else {
                continue;
            };
            let actual = self.read(&[*id], pool)?.pop().map(|(_, value)| value);
            let actual: Option<Tensor<f32>> = actual.and_then(|value| value.into_tensor());
            let (Some(actual), Some(expected)) = (actual, expected.into_tensor::<f32>()) else {
                continue;
            };
            let result = if actual.shape() == expected.shape() {
                let (max_diff, nan_mismatches) = max_difference(&actual, &expected);
                let max_value = expected.iter().fold(0f32, |max, x| max.max(x.abs()));
                format!(
                    "max difference from CPU {max_diff}, max value {max_value}, {nan_mismatches} NaN mismatches"
                )
            } else {
                format!(
                    "shape {:?} differs from CPU shape {:?}",
                    actual.shape(),
                    expected.shape()
                )
            };
            eprintln!(
                "GPU: {} ({}): {result}",
                op_node.operator().name(),
                op_node.name().unwrap_or_default(),
            );
        }
        Ok(())
    }
}

/// Return the largest difference between corresponding elements in two tensors,
/// and the number of elements where only one is NaN.
fn max_difference(a: &Tensor<f32>, b: &Tensor<f32>) -> (f32, usize) {
    let mut max_diff = 0f32;
    let mut nan_mismatches = 0;
    for (x, y) in a.iter().zip(b.iter()) {
        if x.is_nan() != y.is_nan() {
            nan_mismatches += 1;
        } else if x != y && !x.is_nan() {
            max_diff = max_diff.max((x - y).abs());
        }
    }
    (max_diff, nan_mismatches)
}

impl AcceleratorRun for GpuRun<'_> {
    fn run_op(
        &mut self,
        op_id: NodeId,
        op_node: &OperatorNode,
        host_values: &HostValues,
        is_last_use: &IsLastUse,
        pool: &BufferPool,
    ) -> Result<(), RunOpError> {
        let executor = self.executor;
        let Some(op) = executor.ops.get(&op_id) else {
            return unsupported("operator not supported");
        };

        // Don't copy values to the GPU for a small amount of work.
        let worthwhile = op.support == OpSupport::Heavy
            || executor.always_use_gpu
            || op
                .inputs
                .iter()
                .any(|input| self.tensors.contains_key(&input.id));
        if !worthwhile {
            return Err(RunOpError::NotWorthwhile);
        }

        if self.profile {
            self.encoder.set_label(Some(op_id.as_u32()));
        }
        let result = self.encode(op, op_node, host_values, is_last_use, pool);
        if self.profile {
            self.encoder.set_label(None);
        }
        if let Err(RunOpError::Unsupported(reason)) = &result {
            // In tests, stop the run, as using the CPU would hide the problem.
            if cfg!(test) {
                return Err(AcceleratorError(reason.to_string()).into());
            }
            if self.debug {
                eprintln!(
                    "GPU: using CPU for {} because {reason}",
                    op_node.name().unwrap_or_default()
                );
            }
        }
        result?;

        self.stats.n_ops += 1;
        if self.verify {
            self.print_diff(op_node, host_values, pool)?;
        }
        Ok(())
    }

    fn dtype_and_shape(&self, id: NodeId) -> Option<(DataType, &[usize])> {
        let tensor = self.tensors.get(&id)?;
        let dtype = match tensor.dtype() {
            GpuDataType::Float32 => DataType::Float,
            GpuDataType::Int32 => DataType::Int32,
        };
        Some((dtype, tensor.shape()))
    }

    fn read(
        &mut self,
        ids: &[NodeId],
        pool: &BufferPool,
    ) -> Result<Vec<(NodeId, Value)>, AcceleratorError> {
        let mut tensors = Vec::new();
        for id in ids {
            if let Some(tensor) = self.tensors.get(id) {
                tensors.push((*id, self.encoder.contiguous(tensor)?));
            }
        }
        if tensors.is_empty() {
            return Ok(Vec::new());
        }

        self.stats.gpu_time += self.encoder.finish()?;
        self.stats.n_waits += 1;
        self.stats.n_reads += tensors.len();
        tensors
            .into_iter()
            .map(|(id, tensor)| {
                let value = match tensor.dtype() {
                    GpuDataType::Float32 => self.read_tensor::<f32>(&tensor, pool)?.into(),
                    GpuDataType::Int32 => self.read_tensor::<i32>(&tensor, pool)?.into(),
                };
                Ok((id, value))
            })
            .collect()
    }

    fn take_timings(&mut self) -> Result<Vec<(NodeId, Duration)>, AcceleratorError> {
        self.stats.gpu_time += self.encoder.finish()?;
        let mut times: FxHashMap<u32, f64> = FxHashMap::default();
        for (label, seconds) in self.encoder.take_timings() {
            *times.entry(label).or_default() += seconds;
        }
        Ok(times
            .into_iter()
            .map(|(label, seconds)| (NodeId::from_u32(label), Duration::from_secs_f64(seconds)))
            .collect())
    }

    fn remove(&mut self, id: NodeId) {
        self.tensors.remove(&id);
    }
}

impl Drop for GpuRun<'_> {
    fn drop(&mut self) {
        if self.debug {
            let Stats {
                gpu_time,
                n_ops,
                n_waits,
                n_reads,
            } = self.stats;
            eprintln!(
                "GPU: ran {n_ops} operators. GPU time {:.2}ms, {n_waits} waits, {n_reads} values read",
                gpu_time * 1000.,
            );
        }

        // Release this run's buffers, so they can be reused by the next one.
        self.tensors.clear();
        let mut pools = self.executor.pools.lock().unwrap();
        pools.push(self.encoder.take_pool());

        // Trim all unused pools, so that memory is freed after a period when there
        // were more concurrent runs.
        pools.retain_mut(|pool| {
            pool.trim();
            !pool.is_empty()
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use rten_gpu::backend::{Buffer, CachedKernel, Commands, KernelFormat};
    use rten_gpu::{Device, GpuError};
    use rten_tensor::Tensor;
    use rten_tensor::prelude::*;
    use rten_tensor::rng::XorShiftRng;
    use rten_tensor::test_util::expect_equal_with_tolerance;

    use super::{GpuExecutor, OpSupport};
    use crate::accel::test_ops::{
        check_invalid_op_case, check_op_case, invalid_op_cases, op_cases,
    };
    use crate::graph::builder::{Expr, OutputMeta};
    use crate::graph::{Dimension, Graph, NodeId};
    use crate::operator::Operator;
    use crate::ops;
    use crate::value::{DataType, Value, ValueType};

    /// Return a device for each backend that is enabled.
    fn devices() -> Vec<Arc<dyn Device>> {
        vec![
            #[cfg(all(feature = "metal", target_os = "macos"))]
            crate::accel::Backend::Metal.shared_device().unwrap(),
            #[cfg(all(feature = "cuda", not(target_os = "macos")))]
            crate::accel::Backend::Cuda.shared_device().unwrap(),
            #[cfg(all(feature = "vulkan", not(target_os = "macos")))]
            crate::accel::Backend::Vulkan.shared_device().unwrap(),
        ]
    }

    #[test]
    fn test_ops() {
        for device in devices() {
            // Use several threads, because some devices are slow to compile the kernels that are
            // used by each case.
            let cases = Mutex::new(op_cases().into_iter());
            let next_case = || cases.lock().unwrap().next();
            std::thread::scope(|scope| {
                for _ in 0..16 {
                    scope.spawn(|| {
                        while let Some(case) = next_case() {
                            let name = case.name;
                            let executor =
                                GpuExecutor::new_for_testing(device.clone(), &case.graph)
                                    .unwrap_or_else(|err| panic!("{name}: {err}"));
                            check_op_case(Arc::new(executor), case, 1e-4);
                        }
                    });
                }
            });
        }
    }

    /// Test that operators which the CPU rejects fail instead of panicking or
    /// succeeding.
    #[test]
    fn test_invalid_ops() {
        for device in devices() {
            for case in invalid_op_cases() {
                let executor = GpuExecutor::new_for_testing(device.clone(), &case.graph).unwrap();
                check_invalid_op_case(Arc::new(executor), case);
            }
        }
    }

    #[test]
    fn test_gather_indices() {
        for device in devices() {
            check_gather_indices(device);
        }
    }

    fn check_gather_indices(device: Arc<dyn Device>) {
        let weights = Tensor::from([[1f32, 2.], [3., 4.], [5., 6.]]);
        let indices = Expr::value_with_info(
            "indices",
            ValueType::Tensor(DataType::Int32),
            &[Dimension::Symbolic("n".to_string())],
        );
        let shape = vec![Dimension::Symbolic("n".to_string()), Dimension::Fixed(2)];
        let rows = Expr::constant(weights).apply(
            ops::Gather { axis: 0 },
            std::slice::from_ref(&indices),
            &[OutputMeta::Meta((DataType::Float, shape))],
        );
        let graph = Expr::make_graph([indices], [rows]);
        let executor = GpuExecutor::new_for_testing(device, &graph).unwrap();
        graph.set_accelerator(Arc::new(executor));

        let run = |indices: &[i32]| {
            let inputs = vec![(graph.input_ids()[0], Tensor::from(indices.to_vec()).into())];
            graph.run(inputs, graph.output_ids(), None, None)
        };

        let mut outputs = run(&[2, -3]).unwrap();
        let output: Tensor<f32> = Value::try_into(outputs.remove(0)).unwrap();
        assert_eq!(output, Tensor::from([[5., 6.], [1., 2.]]));

        // Invalid indices are not passed to the GPU.
        for invalid in [3, -4] {
            let err = run(&[0, invalid]).unwrap_err().to_string();
            assert!(err.contains("invalid index"), "unexpected error {err}");
        }
    }

    /// Test an operator that uses integers which were computed by the GPU.
    #[test]
    fn test_computed_gather_indices() {
        for device in devices() {
            check_computed_gather_indices(device);
        }
    }

    fn check_computed_gather_indices(device: Arc<dyn Device>) {
        let n = Dimension::Symbolic("n".to_string());
        let scores = Expr::value_with_info(
            "scores",
            ValueType::Tensor(DataType::Float),
            &[n.clone(), Dimension::Fixed(3)],
        );
        let indices = scores.apply(
            ops::ArgMax {
                axis: -1,
                keep_dims: false,
            },
            &[],
            &[OutputMeta::Meta((DataType::Int32, vec![n.clone()]))],
        );
        let weights = Expr::constant(Tensor::from([[1f32, 2.], [3., 4.], [5., 6.]]));
        let rows = weights.apply(
            ops::Gather { axis: 0 },
            &[indices],
            &[OutputMeta::Meta((
                DataType::Float,
                vec![n, Dimension::Fixed(2)],
            ))],
        );
        let graph = Expr::make_graph([scores], [rows]);
        // This fails if the GPU can't run an operator.
        let executor = GpuExecutor::new_for_testing(device, &graph).unwrap();
        graph.set_accelerator(Arc::new(executor));

        let scores = Tensor::from([[0f32, 1., 2.], [2., 1., 0.]]);
        let inputs = vec![(graph.input_ids()[0], scores.into())];
        let mut outputs = graph.run(inputs, graph.output_ids(), None, None).unwrap();
        let output: Tensor<f32> = Value::try_into(outputs.remove(0)).unwrap();
        assert_eq!(output, Tensor::from([[5., 6.], [1., 2.]]));
    }

    #[test]
    fn test_requires_heavy_operator() {
        for device in devices() {
            check_requires_heavy_operator(device);
        }
    }

    fn check_requires_heavy_operator(device: Arc<dyn Device>) {
        let n = Dimension::Symbolic("n".to_string());
        for (cols, expected) in [(4, false), (1024, true)] {
            let x = Expr::value_with_info(
                "x",
                ValueType::Tensor(DataType::Float),
                &[n.clone(), Dimension::Fixed(64)],
            );
            let weights = Expr::constant(Tensor::<f32>::zeros(&[64, cols]));
            let output = x.binary(ops::MatMul {}, weights);
            let graph = Expr::make_graph([x], [output]);
            let executor =
                GpuExecutor::new(|| Some(device.clone()), &graph, &mut Default::default()).unwrap();
            assert_eq!(executor.is_some(), expected);
        }
    }

    /// A device which has run out of memory.
    #[derive(Debug)]
    struct FullDevice;

    const OUT_OF_MEMORY: &str = "out of memory";

    // Safety: This doesn't create any buffers.
    unsafe impl Device for FullDevice {
        fn name(&self) -> String {
            "FullDevice".to_string()
        }

        fn kernel_format(&self) -> KernelFormat {
            KernelFormat::Recorded
        }

        fn row_group_size(&self, _row_len: usize) -> usize {
            1
        }

        fn min_subgroup_size(&self) -> usize {
            1
        }

        fn compile(&self, _kernel: &CachedKernel) -> Result<(), GpuError> {
            Err(GpuError::Framework(OUT_OF_MEMORY.to_string()))
        }

        fn alloc(&self, _byte_len: usize) -> Result<Arc<dyn Buffer>, GpuError> {
            Err(GpuError::Framework(OUT_OF_MEMORY.to_string()))
        }

        fn alloc_with_data(&self, data: &[u8]) -> Result<Arc<dyn Buffer>, GpuError> {
            self.alloc(data.len())
        }

        fn commands(&self) -> Result<Box<dyn Commands + '_>, GpuError> {
            Err(GpuError::Framework(OUT_OF_MEMORY.to_string()))
        }
    }

    #[test]
    fn test_device_unavailable_or_full() {
        let x = Expr::value_with_info(
            "x",
            ValueType::Tensor(DataType::Float),
            &[Dimension::Symbolic("n".to_string()), Dimension::Fixed(64)],
        );
        let weights = Expr::constant(Tensor::<f32>::zeros(&[64, 1024]));
        let output = x.binary(ops::MatMul {}, weights);
        let graph = Expr::make_graph([x], [output]);

        // The CPU is used if there is no GPU.
        assert!(
            GpuExecutor::new(|| None, &graph, &mut Default::default())
                .unwrap()
                .is_none()
        );

        // The CPU is not used if there is a GPU, but the weights don't fit.
        let err = GpuExecutor::new(
            || Some(Arc::new(FullDevice)),
            &graph,
            &mut Default::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains(OUT_OF_MEMORY));
    }

    /// Test that an activation doesn't overwrite its input if that is still needed.
    #[test]
    fn test_activation_input_is_used_later() {
        for device in devices() {
            check_activation_input_is_used_later(device);
        }
    }

    fn check_activation_input_is_used_later(device: Arc<dyn Device>) {
        let mut graph = Graph::new();
        let shape = |shape: &[usize]| Some(shape.iter().copied().map(Dimension::Fixed).collect());
        let mut value = |name, dims: &[usize]| {
            let dtype = Some(ValueType::Tensor(DataType::Float));
            graph.add_value(Some(name), shape(dims), dtype).unwrap()
        };
        let x = value("x", &[3, 64]);
        let product = value("product", &[3, 64]);
        let flat = value("flat", &[192]);
        let flat_relu = value("flat_relu", &[192]);
        let relu = value("relu", &[3, 64]);
        let sum = value("sum", &[3, 64]);

        let mut rng = XorShiftRng::new(1234);
        let weights = Tensor::from_simple_fn(&[64, 64], || rng.next_f32() - 0.5);
        let weights = graph
            .add_constant(Some("weights"), weights.into_arc())
            .unwrap();
        let flat_shape = graph
            .add_constant(Some("flat_shape"), Tensor::from([192i32]).into_arc())
            .unwrap();
        let mut add_op = |name, op: Arc<dyn Operator + Send + Sync>, inputs: &[NodeId], output| {
            let inputs: Vec<_> = inputs.iter().copied().map(Some).collect();
            graph
                .add_op(Some(name), op, &inputs, &[Some(output)])
                .unwrap();
        };
        add_op(
            "matmul_op",
            Arc::new(ops::MatMul {}),
            &[x, weights],
            product,
        );
        // `flat` is only used once, but has the same buffer as `product`.
        let reshape = ops::Reshape { allow_zero: false };
        add_op(
            "reshape_op",
            Arc::new(reshape),
            &[product, flat_shape],
            flat,
        );
        add_op("flat_relu_op", Arc::new(ops::Relu {}), &[flat], flat_relu);
        add_op("relu_op", Arc::new(ops::Relu {}), &[product], relu);
        add_op("sum_op", Arc::new(ops::Add {}), &[relu, product], sum);

        let executor = Arc::new(GpuExecutor::new_for_testing(device, &graph).unwrap());
        let input = Tensor::from_simple_fn(&[3, 64], || rng.next_f32() - 0.5);
        let run = |outputs: &[NodeId]| {
            graph
                .run(vec![(x, input.view().into())], outputs, None, None)
                .unwrap()
        };
        let outputs = [
            vec![relu],
            vec![relu, product],
            vec![flat_relu],
            vec![flat_relu, product],
            vec![flat_relu, sum],
            vec![flat_relu, flat],
        ];
        let expected = outputs.each_ref().map(|outputs| run(outputs));
        graph.set_accelerator(executor);
        for (outputs, expected) in outputs.iter().zip(expected) {
            let actual = run(outputs);
            for (actual, expected) in actual.into_iter().zip(expected) {
                let actual: Tensor<f32> = actual.try_into().unwrap();
                let expected: Tensor<f32> = expected.try_into().unwrap();
                expect_equal_with_tolerance(&actual, &expected, 1e-4, 0.).unwrap();
            }
        }
    }

    /// Test a graph which moves values between the GPU and CPU.
    #[test]
    fn test_mixed_graph() {
        for device in devices() {
            check_mixed_graph(device);
        }
    }

    fn check_mixed_graph(device: Arc<dyn Device>) {
        let mut graph = Graph::new();
        let float = Some(ValueType::Tensor(DataType::Float));
        let int = Some(ValueType::Tensor(DataType::Int32));
        let n = Dimension::Symbolic("n".to_string());
        let shape = |cols| Some(vec![n.clone(), Dimension::Fixed(cols)]);
        let value = |graph: &mut Graph, name, shape, dtype| {
            graph.add_value(Some(name), shape, dtype).unwrap()
        };
        let x = value(&mut graph, "x", shape(64), float);
        let scaled = value(&mut graph, "scaled", shape(64), float);
        let hidden = value(&mut graph, "hidden", shape(1024), float);
        let dims = value(&mut graph, "dims", Some(vec![Dimension::Fixed(2)]), int);
        let scattered = value(&mut graph, "scattered", shape(1024), float);
        let branch = value(&mut graph, "branch", shape(1024), float);
        let sum = value(&mut graph, "sum", shape(1024), float);

        let half = graph
            .add_constant(Some("half"), Tensor::from(0.5f32).into_arc())
            .unwrap();
        let weights = Tensor::<f32>::rand(&[64, 1024], &mut XorShiftRng::new(1234));
        let weights = graph
            .add_constant(Some("weights"), weights.into_arc())
            .unwrap();
        let cond = graph
            .add_constant(Some("cond"), Tensor::from(1i32).into_arc())
            .unwrap();
        let indices = graph
            .add_constant(Some("indices"), Tensor::from([[2i32, 0]]).into_arc())
            .unwrap();
        let updates = graph
            .add_constant(Some("updates"), Tensor::from([[0.5f32, 2.]]).into_arc())
            .unwrap();
        let subgraph = || {
            let mut subgraph = Graph::new();
            let hidden = subgraph.add_value(Some("hidden"), None, None).unwrap();
            let (_, output) = subgraph
                .add_simple_op("neg", ops::Neg {}, &[hidden])
                .unwrap();
            subgraph.set_captures(&[hidden]);
            subgraph.set_output_ids(&[output]);
            subgraph
        };
        let if_op = ops::If {
            then_branch: subgraph(),
            else_branch: subgraph(),
        };

        let mut add_op = |name, op: Arc<dyn Operator + Send + Sync>, inputs: &[NodeId], output| {
            let inputs: Vec<_> = inputs.iter().copied().map(Some).collect();
            graph
                .add_op(Some(name), op, &inputs, &[Some(output)])
                .unwrap()
        };
        let scale_op = add_op("scale", Arc::new(ops::Mul {}), &[x, half], scaled);
        let matmul_op = add_op(
            "matmul",
            Arc::new(ops::MatMul {}),
            &[scaled, weights],
            hidden,
        );
        let shape_op = ops::Shape {
            start: None,
            end: None,
        };
        add_op("shape", Arc::new(shape_op), &[hidden], dims);
        // These operators run on the CPU.
        let scatter_op = ops::ScatterElements {
            axis: 0,
            reduction: Some(ops::ScatterReduction::Add),
        };
        add_op(
            "scatter",
            Arc::new(scatter_op),
            &[hidden, indices, updates],
            scattered,
        );
        add_op("if", Arc::new(if_op), &[cond], branch);
        let add_id = add_op("add", Arc::new(ops::Add {}), &[scattered, branch], sum);
        graph.set_input_ids(&[x]);
        graph.set_output_ids(&[sum, dims]);

        let executor = GpuExecutor::new(|| Some(device), &graph, &mut Default::default())
            .unwrap()
            .unwrap();
        let support = |op_id| executor.ops.get(&op_id).map(|op| op.support);
        // This computes the input for a heavy operator.
        assert_eq!(support(scale_op), Some(OpSupport::Heavy));
        assert_eq!(support(matmul_op), Some(OpSupport::Heavy));
        assert_eq!(support(add_id), Some(OpSupport::Light));
        assert_eq!(executor.ops.len(), 3);
        let executor = Arc::new(executor);

        let input = Tensor::<f32>::rand(&[3, 64], &mut XorShiftRng::new(5678));
        let run = |outputs: &[NodeId]| {
            graph
                .run(vec![(x, input.view().into())], outputs, None, None)
                .unwrap()
        };
        // `hidden` and `scaled` are intermediate values.
        let outputs = [sum, dims, hidden, scaled];
        let expected = run(&outputs);
        graph.set_accelerator(executor);
        for _ in 0..2 {
            let actual = run(&outputs);
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.into_iter().zip(&expected) {
                match (actual, expected) {
                    (Value::FloatTensor(actual), Value::FloatTensor(expected)) => {
                        expect_equal_with_tolerance(&actual, expected, 1e-4, 0.).unwrap();
                    }
                    (actual, expected) => assert_eq!(&actual, expected),
                }
            }
        }
    }
}
