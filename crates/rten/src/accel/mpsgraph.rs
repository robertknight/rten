//! Accelerator which runs operators using Apple's MPSGraph framework.
//!
//! MPSGraph compiles a whole graph before running it, and decides whether to run each part
//! on the GPU or the Apple Neural Engine (ANE). Therefore operators are recorded when a
//! model is run. When the CPU needs one of the results, the operators recorded so far are
//! compiled into a program, which is run and kept in case the same operators are recorded
//! again.
//!
//! The shapes of values are fixed when a program is compiled, so changing the size of a
//! model's inputs requires compiling new programs.
//!
//! These environment variables are intended for experiments:
//!
//! - `RTEN_MPSGRAPH_HALF` uses half precision instead of single precision. This is often
//!   faster, as MPSGraph only seems to use the ANE for half precision graphs (M3 Pro, macOS
//!   27.3). However, if the ANE fails when running a graph, MPSGraph ends the process. This
//!   happens with the Kokoro text-to-speech model, for some input lengths.
//! - `RTEN_MPSGRAPH_GPU_ONLY` prevents the ANE from being used.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use rten_mpsgraph::{Device, Graph as MpsGraph, Options, Precision, Program, Var, Weight};
use rten_tensor::Tensor;
use rten_tensor::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use super::support::{OpSupport, promote_light_ops};
use super::{Accelerator, AcceleratorError, AcceleratorRun, HostValues, IsLastUse, RunOpError};
use crate::buffer_pool::BufferPool;
use crate::env::env_flag;
use crate::graph::{Graph, NodeId, OperatorNode, TypedConstant};
use crate::timing::Instant;
use crate::value::{DataType, Value};

mod operators;
use operators::{Recording, check_op};

/// Maximum number of compiled programs to keep for each graph.
///
/// This must be at least the number of programs used by each run of the graph, otherwise
/// every run has to compile them all again.
const MAX_PROGRAMS: usize = 64;

impl From<rten_mpsgraph::Error> for AcceleratorError {
    fn from(err: rten_mpsgraph::Error) -> Self {
        AcceleratorError(format!("MPSGraph error: {err}"))
    }
}

/// Return true if debug info should be printed.
fn debug_enabled() -> bool {
    env_flag("RTEN_ACCEL_DEBUG", false)
}

/// A program and the graph that it was compiled from.
struct CompiledProgram {
    graph: MpsGraph,
    outputs: Vec<Var>,
    program: Program,
}

/// Runs operators in a graph using MPSGraph.
struct MpsGraphExecutor {
    device: Device,
    options: Options,

    /// Operators which are supported.
    ops: FxHashMap<NodeId, OpSupport>,

    /// Constants used by the operators. The keys are node IDs.
    weights: FxHashMap<u32, Weight>,
    weight_ids: FxHashSet<NodeId>,

    /// Programs which are not in use, with the most recently used last.
    programs: Mutex<Vec<CompiledProgram>>,

    /// Run operators even if this is not worthwhile.
    always_use: bool,
}

impl std::fmt::Debug for MpsGraphExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MpsGraphExecutor")
            .field("n_ops", &self.ops.len())
            .finish_non_exhaustive()
    }
}

/// Return the operators in a graph which are supported.
fn supported_ops(graph: &Graph, precision: Precision) -> FxHashMap<NodeId, OpSupport> {
    let mut ops = FxHashMap::default();
    for (op_id, node) in graph.iter() {
        let Some(op_node) = node.as_operator() else {
            continue;
        };
        match check_op(graph, op_node, precision) {
            Ok(support) => {
                ops.insert(op_id, support);
            }
            Err(err) if debug_enabled() => {
                eprintln!("MPSGraph: {} unsupported: {err}", op_node.operator().name());
            }
            Err(_) => {}
        }
    }
    promote_light_ops(graph, &mut ops, |support| support);
    ops
}

impl MpsGraphExecutor {
    /// Create an executor which runs `ops` from a graph.
    ///
    /// The graph's nodes must not change afterwards.
    fn new(
        graph: &Graph,
        ops: FxHashMap<NodeId, OpSupport>,
        options: Options,
    ) -> Result<MpsGraphExecutor, AcceleratorError> {
        let mut weights = FxHashMap::default();
        let mut weight_ids = FxHashSet::default();
        let input_ids = ops
            .keys()
            .filter_map(|id| graph.get_node(*id)?.as_operator())
            .flat_map(|op_node| op_node.input_ids().iter().flatten());
        for id in input_ids {
            let constant = graph.get_node(*id).and_then(|node| node.as_constant());
            let Some(value) = constant.and_then(TypedConstant::<f32>::as_typed_view) else {
                continue;
            };
            if weight_ids.insert(*id) {
                let weight = Weight::new(value.to_contiguous().data(), options.precision);
                weights.insert(id.as_u32(), weight);
            }
        }
        Ok(MpsGraphExecutor {
            device: Device::new()?,
            options,
            ops,
            weights,
            weight_ids,
            programs: Mutex::new(Vec::new()),
            always_use: false,
        })
    }

    /// Get a compiled program, compiling it if there isn't one available.
    fn take_program(
        &self,
        graph: MpsGraph,
        outputs: Vec<Var>,
    ) -> Result<CompiledProgram, AcceleratorError> {
        {
            let mut programs = self.programs.lock().unwrap();
            let index = programs
                .iter()
                .position(|program| program.outputs == outputs && program.graph == graph);
            if let Some(index) = index {
                return Ok(programs.remove(index));
            }
        }
        let start = Instant::now();
        let weights = |key| self.weights.get(&key).cloned();
        let program = Program::compile(&self.device, &graph, &outputs, &weights, self.options)?;
        if debug_enabled() {
            eprintln!(
                "MPSGraph: compiled program in {:.1?}",
                Instant::now() - start
            );
        }
        Ok(CompiledProgram {
            graph,
            outputs,
            program,
        })
    }

    /// Make a program available to use again.
    fn return_program(&self, program: CompiledProgram) {
        let mut programs = self.programs.lock().unwrap();
        programs.push(program);
        let removed = (programs.len() > MAX_PROGRAMS).then(|| programs.remove(0));
        // Release the lock before unloading the program.
        drop(programs);
        drop(removed);
    }
}

impl Accelerator for MpsGraphExecutor {
    fn start_run(&self, _profile: bool) -> Result<Box<dyn AcceleratorRun + '_>, AcceleratorError> {
        Ok(Box::new(MpsGraphRun {
            executor: self,
            recording: Recording::new(self.options.precision),
            results: FxHashMap::default(),
            debug: debug_enabled(),
        }))
    }
}

struct MpsGraphRun<'a> {
    executor: &'a MpsGraphExecutor,

    /// Operators which have not been run yet.
    recording: Recording,

    /// Results of programs, which are in the CPU's memory but haven't been read.
    results: FxHashMap<NodeId, Tensor<f32>>,

    debug: bool,
}

impl MpsGraphRun<'_> {
    /// Run the operators which have been recorded.
    fn flush(&mut self, pool: &BufferPool) -> Result<(), AcceleratorError> {
        let precision = self.executor.options.precision;
        let recorded = std::mem::replace(&mut self.recording, Recording::new(precision)).finish();

        // Values which are no longer needed have been removed from the recording.
        if recorded.outputs.is_empty() {
            return Ok(());
        }
        let (ids, outputs): (Vec<NodeId>, Vec<Var>) = recorded.outputs.into_iter().unzip();
        let mut compiled = self.executor.take_program(recorded.graph, outputs)?;
        let start = Instant::now();
        for (index, input) in recorded.inputs.iter().enumerate() {
            compiled
                .program
                .set_input(index, input.to_contiguous().data());
        }
        compiled.program.run()?;
        for (index, (id, output)) in ids.iter().zip(&compiled.outputs).enumerate() {
            let mut data = pool.alloc(output.len());
            data.resize(output.len(), 0.);
            compiled.program.read_output(index, &mut data);
            self.results
                .insert(*id, Tensor::from_data(output.shape(), data));
        }
        self.executor.return_program(compiled);

        if self.debug {
            eprintln!(
                "MPSGraph: ran {} operators in {:.1?}, with {} inputs and {} outputs",
                recorded.n_ops,
                Instant::now() - start,
                recorded.inputs.len(),
                ids.len()
            );
        }
        Ok(())
    }
}

impl AcceleratorRun for MpsGraphRun<'_> {
    fn run_op(
        &mut self,
        op_id: NodeId,
        op_node: &OperatorNode,
        host_values: &HostValues,
        _is_last_use: &IsLastUse,
        _pool: &BufferPool,
    ) -> Result<(), RunOpError> {
        let Some(support) = self.executor.ops.get(&op_id) else {
            return Err(RunOpError::unsupported("operator not supported"));
        };

        // Don't start a new program for a small amount of work.
        let worthwhile = *support == OpSupport::Heavy
            || self.executor.always_use
            || op_node
                .input_ids()
                .iter()
                .flatten()
                .any(|id| self.recording.output(*id).is_some());
        if !worthwhile {
            return Err(RunOpError::NotWorthwhile);
        }

        let results = &self.results;
        let host_values = |id: NodeId| {
            let result = results.get(&id).map(|value| value.view().into());
            result.or_else(|| host_values(id))
        };
        self.recording
            .record(op_node, &self.executor.weight_ids, &host_values)
    }

    fn dtype_and_shape(&self, id: NodeId) -> Option<(DataType, &[usize])> {
        let shape = match self.recording.output(id) {
            Some(output) => output.shape(),
            None => self.results.get(&id)?.shape(),
        };
        Some((DataType::Float, shape))
    }

    fn read(
        &mut self,
        ids: &[NodeId],
        pool: &BufferPool,
    ) -> Result<Vec<(NodeId, Value)>, AcceleratorError> {
        if ids.iter().any(|id| self.recording.output(*id).is_some()) {
            self.flush(pool)?;
        }
        Ok(ids
            .iter()
            .filter_map(|id| Some((*id, self.results.remove(id)?.into())))
            .collect())
    }

    /// Return no timings, as only the total time for each program is known.
    fn take_timings(&mut self) -> Result<Vec<(NodeId, Duration)>, AcceleratorError> {
        Ok(Vec::new())
    }

    fn remove(&mut self, id: NodeId) {
        self.recording.remove_output(id);
        self.results.remove(&id);
    }
}

/// Run operators in `graph` using MPSGraph where possible.
pub fn accelerate_graph(graph: &mut Graph) -> Result<(), AcceleratorError> {
    let options = Options {
        precision: if env_flag("RTEN_MPSGRAPH_HALF", false) {
            Precision::Half
        } else {
            Precision::Single
        },
        gpu_only: env_flag("RTEN_MPSGRAPH_GPU_ONLY", false),
    };
    let ops = supported_ops(graph, options.precision);
    if ops.values().any(|op| *op == OpSupport::Heavy) {
        let executor = MpsGraphExecutor::new(graph, ops, options)?;
        graph.set_accelerator(Some(Arc::new(executor)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rten_mpsgraph::{Options, Precision};

    use super::{MpsGraphExecutor, supported_ops};
    use crate::accel::test_ops::{
        check_invalid_op_case, check_op_case, invalid_op_cases, op_cases,
    };
    use crate::graph::Graph;

    fn executor(graph: &Graph, precision: Precision) -> Arc<MpsGraphExecutor> {
        let options = Options {
            precision,
            gpu_only: false,
        };
        let ops = supported_ops(graph, options.precision);
        let mut executor = MpsGraphExecutor::new(graph, ops, options).unwrap();
        executor.always_use = true;
        Arc::new(executor)
    }

    #[test]
    fn test_ops() {
        for (precision, tolerance) in [(Precision::Single, 1e-4), (Precision::Half, 0.02)] {
            for case in op_cases() {
                check_op_case(executor(&case.graph, precision), case, tolerance);
            }
        }
    }

    #[test]
    fn test_invalid_ops() {
        for case in invalid_op_cases() {
            check_invalid_op_case(executor(&case.graph, Precision::Half), case);
        }
    }
}
