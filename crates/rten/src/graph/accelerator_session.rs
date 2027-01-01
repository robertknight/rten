//! Running operators in a graph on an accelerator.

use std::time::Duration;

use rten_tensor::TensorView;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::{Graph, Node, NodeId, OperatorNode, RunError, RunOptions};
use crate::accel::{AcceleratorRun, HostValues, IsLastUse, RunOpError};
use crate::buffer_pool::BufferPool;
use crate::timing::{Device, GpuUsage, Instant, Profiler, TimingRecord};
use crate::value::{DataType, Value, ValueMeta, ValueType, ValueView};

/// Name used in profiles for time spent on accelerated operators, other than the
/// time that the accelerator spent running them.
///
/// This includes submitting operators and copying values.
pub const ACCELERATOR_OVERHEAD: &str = "AcceleratorOverhead";

/// IDs, types and shapes of an operator's inputs.
type InputMeta = Vec<(Option<NodeId>, Option<ValueMeta>)>;

/// Profiling data for operators that are run by an accelerator.
#[derive(Default)]
struct AcceleratorProfile<'g> {
    /// Inputs of each operator that was run.
    input_meta: FxHashMap<NodeId, InputMeta>,

    /// Time that the accelerator spent running each operator.
    op_times: Vec<(NodeId, Duration)>,

    /// Time that the CPU spent submitting operators, waiting for them and
    /// copying values.
    host_time: Duration,

    /// The reason for each time that the CPU waited for the accelerator. See
    /// [`GpuUsage::waits`].
    waits: Vec<&'g str>,
}

/// Runs operators on a graph's accelerator during one run of the graph.
///
/// This connects an [`AcceleratorRun`] to the code which runs the graph. It stores
/// profiling data and prints verbose logs for the accelerated operators.
pub struct AcceleratorSession<'g> {
    graph: &'g Graph,
    run: Box<dyn AcceleratorRun + 'g>,

    /// Set if the run is being profiled.
    profile: Option<AcceleratorProfile<'g>>,

    /// Print details of each operator.
    verbose: bool,

    /// Record the types and shapes of operators' inputs.
    collect_input_meta: bool,
}

impl<'g> AcceleratorSession<'g> {
    /// Start using the graph's accelerator, if it has one.
    pub fn start(
        graph: &'g Graph,
        opts: &RunOptions,
        profile: bool,
    ) -> Result<Option<Self>, RunError> {
        let Some(accelerator) = graph.accelerator.get() else {
            return Ok(None);
        };
        let run = accelerator
            .start_run(profile)
            .map_err(|err| RunError::accelerator_error(None, err))?;
        Ok(Some(AcceleratorSession {
            graph,
            run,
            profile: profile.then(AcceleratorProfile::default),
            verbose: opts.verbose,
            collect_input_meta: opts.timing_by_shape || opts.verbose,
        }))
    }

    /// Run an operator, if the accelerator supports it and it is worthwhile.
    ///
    /// `step` is the operator's position in the plan.
    pub fn run_op(
        &mut self,
        step: usize,
        op_id: NodeId,
        op_node: &OperatorNode,
        host_values: &HostValues,
        is_last_use: &IsLastUse,
        pool: &BufferPool,
    ) -> Result<(), RunOpError> {
        let start = self.profile.is_some().then(Instant::now);
        let input_meta = if self.collect_input_meta {
            self.input_meta(op_node, host_values)
        } else {
            Vec::new()
        };

        self.run
            .run_op(op_id, op_node, host_values, is_last_use, pool)?;

        if self.verbose {
            let op_times = self.run.take_timings()?;
            let elapsed = op_times.iter().map(|(_, time)| *time).sum();
            let output_shapes: Vec<Vec<usize>> = op_node
                .output_ids()
                .iter()
                .map(|id| {
                    id.and_then(|id| self.run.dtype_and_shape(id))
                        .map(|(_, shape)| shape.to_vec())
                        .unwrap_or_default()
                })
                .collect();
            self.graph
                .print_op_timing(step, op_node, &output_shapes, elapsed, &input_meta);
            if let Some(profile) = &mut self.profile {
                profile.op_times.extend(op_times);
            }
        }
        if let (Some(profile), Some(start)) = (&mut self.profile, start) {
            profile.input_meta.insert(op_id, input_meta);
            profile.host_time += Instant::now() - start;
        }
        Ok(())
    }

    fn input_meta(&self, op_node: &OperatorNode, host_values: &HostValues) -> InputMeta {
        op_node
            .input_ids()
            .iter()
            .map(|&id| {
                let meta = id.and_then(|id| match self.run.dtype_and_shape(id) {
                    Some((dtype, shape)) => Some(ValueMeta {
                        dtype: ValueType::Tensor(dtype),
                        shape: shape.to_vec(),
                    }),
                    None => host_values(id).map(|value| value.to_meta()),
                });
                (id, meta)
            })
            .collect()
    }

    /// Copy values that the CPU needs to run an operator, and which are only
    /// available on the accelerator.
    pub fn read_inputs(
        &mut self,
        op_node: &'g OperatorNode,
        host_values: &HostValues,
        pool: &BufferPool,
    ) -> Result<Vec<(NodeId, Value)>, RunError> {
        // `shape_only_input` is used instead for these operators.
        if op_node.operator().uses_only_shape() {
            return Ok(Vec::new());
        }

        let mut ids: SmallVec<NodeId, 4> = SmallVec::new();
        for id in self.graph.operator_dependencies(op_node) {
            if matches!(self.graph.get_node(id), Some(Node::Value(_)))
                && host_values(id).is_none()
                && !ids.contains(&id)
            {
                ids.push(id);
            }
        }
        self.read(&ids, op_node.operator().name(), pool)
    }

    /// Return a value to use in place of an operator's input, if the input is on the
    /// accelerator and the operator only uses its shape.
    ///
    /// All of its elements are zero.
    pub fn shape_only_input(
        &self,
        op_node: &OperatorNode,
        id: NodeId,
    ) -> Option<ValueView<'static>> {
        if !op_node.operator().uses_only_shape() {
            return None;
        }
        let (dtype, shape) = self.run.dtype_and_shape(id)?;
        Some(match dtype {
            DataType::Float => broadcast_scalar(&[0f32], shape).into(),
            DataType::Int32 => broadcast_scalar(&[0i32], shape).into(),
            DataType::Int8 => broadcast_scalar(&[0i8], shape).into(),
            DataType::UInt8 => broadcast_scalar(&[0u8], shape).into(),
        })
    }

    /// Remove a value which is no longer needed, if it is on the accelerator.
    pub fn remove(&mut self, id: NodeId) {
        self.run.remove(id);
    }

    /// Copy the graph's outputs to the CPU, and add the time spent on operators to
    /// `profiler`.
    ///
    /// IDs of outputs which are not on the accelerator are ignored.
    pub fn finish(
        mut self,
        output_ids: &[NodeId],
        is_subgraph: bool,
        pool: &BufferPool,
        profiler: Option<&mut Profiler<'g>>,
    ) -> Result<Vec<(NodeId, Value)>, RunError> {
        let reason = if is_subgraph {
            "subgraph outputs"
        } else {
            "model outputs"
        };
        let outputs = self.read(output_ids, reason, pool)?;

        if let Some(profiler) = profiler
            && let Some(mut profile) = self.profile
        {
            let op_times = self
                .run
                .take_timings()
                .map_err(|err| RunError::accelerator_error(None, err))?;
            profile.op_times.extend(op_times);
            profile.add_records(self.graph, profiler);
        }
        Ok(outputs)
    }

    /// Copy values to the CPU, ignoring those which are not on the accelerator.
    ///
    /// `reason` describes what the values are needed for. See [`GpuUsage::waits`].
    fn read(
        &mut self,
        ids: &[NodeId],
        reason: &'g str,
        pool: &BufferPool,
    ) -> Result<Vec<(NodeId, Value)>, RunError> {
        let start = Instant::now();
        let values = self
            .run
            .read(ids, pool)
            .map_err(|err| RunError::accelerator_error(None, err))?;
        if let Some(profile) = &mut self.profile {
            profile.host_time += Instant::now() - start;
            if !values.is_empty() {
                profile.waits.push(reason);
            }
        }
        Ok(values)
    }
}

/// Return a view with a given shape, in which all elements refer to `value`.
fn broadcast_scalar<T>(value: &'static [T; 1], shape: &[usize]) -> TensorView<'static, T> {
    TensorView::from_data(&[][..], value.as_slice()).broadcast(shape)
}

impl<'g> AcceleratorProfile<'g> {
    /// Add records for each operator, and for the overhead of using the accelerator.
    fn add_records(mut self, graph: &'g Graph, profiler: &mut Profiler<'g>) {
        profiler.add_gpu_usage(GpuUsage {
            ops: self
                .input_meta
                .keys()
                .filter_map(|id| graph.get_node(*id)?.as_operator())
                .map(|op_node| op_node.operator().name())
                .collect(),
            waits: self.waits,
        });

        let accelerator_time: Duration = self.op_times.iter().map(|(_, time)| *time).sum();
        for (op_id, elapsed) in self.op_times {
            if let Some(Node::Operator(op_node)) = graph.get_node(op_id) {
                profiler.add_record(TimingRecord {
                    name: op_node.operator().name(),
                    input_meta: self.input_meta.remove(&op_id).unwrap_or_default(),
                    elapsed,
                    node_name: op_node.name().unwrap_or(""),
                    device: Some(Device::Gpu),
                });
            }
        }
        profiler.add_record(TimingRecord {
            name: ACCELERATOR_OVERHEAD,
            input_meta: Vec::new(),
            // The accelerator can run operators at the same time as the CPU, in which
            // case it may be busy for longer than this.
            elapsed: self.host_time.saturating_sub(accelerator_time),
            node_name: "",
            device: None,
        });
    }
}
