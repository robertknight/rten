//! Decides which operators are worth running on an accelerator.

use rustc_hash::FxHashMap;

use crate::graph::{Graph, NodeId};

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

/// Mark light operators as worth running on an accelerator if they compute an input of an
/// operator which is.
///
/// Running these on the CPU would only move the point where data is copied to the
/// accelerator. This excludes operators whose outputs are also needed by the CPU.
///
/// `ops` contains the operators which the accelerator supports, and `support` returns the
/// field to update for each one.
pub fn promote_light_ops<T>(
    graph: &Graph,
    ops: &mut FxHashMap<NodeId, T>,
    support: impl Fn(&mut T) -> &mut OpSupport,
) {
    let mut queue: Vec<NodeId> = ops
        .iter_mut()
        .filter_map(|(id, op)| (*support(op) == OpSupport::Heavy).then_some(*id))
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
                    let only_uses_shape = graph
                        .get_node(*consumer_id)
                        .and_then(|node| node.as_operator())
                        .is_some_and(|op_node| op_node.operator().uses_only_shape());
                    !only_uses_shape && !ops.contains_key(consumer_id)
                });
            if let Some(source) = ops.get_mut(&source_id).map(&support)
                && *source == OpSupport::Light
                && !used_by_cpu
            {
                *source = OpSupport::Heavy;
                queue.push(source_id);
            }
        }
    }
}
