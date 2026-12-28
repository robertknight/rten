//! Decides which operators are worth running on an accelerator.

use rten_tensor::Layout;
use rustc_hash::FxHashMap;

use super::RunOpError;
use super::gpu::GpuOp;
use crate::graph::{Constant, Graph, NodeId};

/// Matrix multiplications with at least this many weights are worth running on an
/// accelerator.
pub const MIN_HEAVY_WEIGHTS: usize = 1 << 16;

/// Convolutions with at least this many weights are worth running on an accelerator.
///
/// This is smaller than [`MIN_HEAVY_WEIGHTS`] because each weight is usually used many
/// more times.
pub const MIN_HEAVY_CONV_WEIGHTS: usize = 1 << 14;

/// Describes when it is worthwhile to run an operator on an accelerator.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum OpSupport {
    /// The operator is only worth running on the accelerator if one of its inputs is
    /// already there.
    Light,

    /// The operator does enough work to make moving its inputs to the accelerator
    /// worthwhile.
    Heavy,
}

impl OpSupport {
    /// Return `Heavy` if an operator has at least `min_weights` constant weights.
    pub fn from_weights(weights: Option<&Constant>, min_weights: usize) -> OpSupport {
        if weights.is_some_and(|weights| weights.layout().len() >= min_weights) {
            OpSupport::Heavy
        } else {
            OpSupport::Light
        }
    }
}

/// Convert the size of a 1D or 2D input to 2D. 1D inputs are treated as images with a height
/// of one.
pub fn to_2d(sizes: &[usize]) -> Result<[usize; 2], RunOpError> {
    match *sizes {
        [x] => Ok([1, x]),
        [y, x] => Ok([y, x]),
        _ => Err(RunOpError::unsupported("unsupported number of dimensions")),
    }
}

/// Mark light operators as worth running on an accelerator if they compute an input of an
/// operator which is.
///
/// Running these on the CPU would only move the point where data is copied to the
/// accelerator. This excludes operators whose outputs are also needed by the CPU, which
/// includes sizes and other parameters that it reads when running an operator on the accelerator.
///
/// `ops` contains the operators which the accelerator supports.
pub fn promote_light_ops(graph: &Graph, ops: &mut FxHashMap<NodeId, GpuOp>) {
    let mut queue: Vec<NodeId> = ops
        .iter()
        .filter_map(|(id, op)| (op.support == OpSupport::Heavy).then_some(*id))
        .collect();
    while let Some(op_id) = queue.pop() {
        let Some(op_node) = graph.get_node(op_id).and_then(|node| node.as_operator()) else {
            continue;
        };
        for input_id in op_node.input_ids().iter().flatten() {
            let Some((source_id, source_node)) = graph.get_source_node(*input_id) else {
                continue;
            };
            let used_by_cpu = source_node
                .output_ids()
                .iter()
                .flatten()
                .flat_map(|id| graph.get_consumers(*id).unwrap_or_default())
                .any(|consumer_id| {
                    if let Some(consumer) = ops.get(consumer_id) {
                        return consumer
                            .cpu_inputs
                            .iter()
                            .any(|id| source_node.output_ids().contains(&Some(*id)));
                    }
                    let only_uses_shape = graph
                        .get_node(*consumer_id)
                        .and_then(|node| node.as_operator())
                        .is_some_and(|op_node| op_node.operator().uses_only_shape());
                    !only_uses_shape
                });
            if let Some(source) = ops.get_mut(&source_id)
                && source.support == OpSupport::Light
                && !used_by_cpu
            {
                source.support = OpSupport::Heavy;
                queue.push(source_id);
            }
        }
    }
}
