//! Support for running operators on accelerators such as GPUs.
//!
//! An [`Accelerator`] has its own implementations of some of the operators in a
//! graph. When a graph is run, each operator is run by the accelerator if
//! possible, or the CPU otherwise. The accelerator stores the outputs of
//! operators that it runs in its own memory. They are copied to the CPU's memory
//! only when they are needed by an operator which runs on the CPU, or are
//! outputs of the graph.
//!
//! The environment variable `RTEN_ACCEL_DEBUG` enables printing information
//! about which operators are accelerated. Setting `RTEN_ACCEL_VERIFY` runs each
//! accelerated operator on the CPU as well, and prints the largest difference
//! between the results.

use std::fmt;
use std::time::Duration;

use crate::buffer_pool::BufferPool;
use crate::graph::{NodeId, OperatorNode};
use crate::value::{Value, ValueView};

#[cfg(feature = "gpu")]
// This is unused if no backends are enabled.
#[cfg_attr(
    not(any(feature = "cuda", feature = "metal", feature = "vulkan")),
    allow(dead_code)
)]
pub mod gpu;
#[cfg(all(test, feature = "gpu"))]
mod test_ops;

/// Errors running operators on an accelerator.
#[derive(Clone, Debug, PartialEq)]
#[allow(unused)] // Unused if no accelerators are enabled
pub enum AcceleratorError {
    /// The accelerator doesn't support an operator, or its inputs are invalid.
    ///
    /// The operator should be run on the CPU instead. If the inputs are invalid, this
    /// reports the same error as when no accelerator is used.
    Unsupported(String),

    /// The accelerator failed. For example, it ran out of memory.
    Failed(String),
}

impl AcceleratorError {
    #[allow(unused)] // Unused if no accelerators are enabled
    pub fn unsupported(details: impl Into<String>) -> Self {
        Self::Unsupported(details.into())
    }
}

impl fmt::Display for AcceleratorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(details) | Self::Failed(details) => details.fmt(f),
        }
    }
}

impl std::error::Error for AcceleratorError {}

/// Function which returns a value that is in the CPU's memory, or `None` if it
/// is only available on the accelerator.
pub type HostValues<'a> = dyn Fn(NodeId) -> Option<ValueView<'a>> + 'a;

/// Runs operators from a particular graph on an accelerator.
pub trait Accelerator: fmt::Debug + Send + Sync {
    /// Prepare to run the graph.
    ///
    /// If `profile` is true, the time taken by each operator is recorded. See
    /// [`AcceleratorRun::take_timings`].
    fn start_run(&self, profile: bool) -> Result<Box<dyn AcceleratorRun + '_>, AcceleratorError>;
}

/// The state of an accelerator during one run of a graph.
///
/// This stores the values that are in the accelerator's memory. Operators can
/// run asynchronously, in which case errors may be reported by a later call.
pub trait AcceleratorRun {
    /// Run an operator, if the accelerator supports it and it is worthwhile.
    ///
    /// Returns true if the operator was run and its outputs have been stored, or
    /// false if it should be run on the CPU. Fails if the accelerator does.
    fn run_op(
        &mut self,
        op_id: NodeId,
        op_node: &OperatorNode,
        host_values: &HostValues,
        pool: &BufferPool,
    ) -> Result<bool, AcceleratorError>;

    /// Return the shape of a value, if it is in the accelerator's memory.
    fn shape(&self, id: NodeId) -> Option<&[usize]>;

    /// Copy values to the CPU's memory.
    ///
    /// IDs of values which are not in the accelerator's memory are ignored.
    fn read(
        &mut self,
        ids: &[NodeId],
        pool: &BufferPool,
    ) -> Result<Vec<(NodeId, Value)>, AcceleratorError>;

    /// Wait for operators to complete, and return the time that the accelerator
    /// spent on each one that was run since the last call.
    fn take_timings(&mut self) -> Result<Vec<(NodeId, Duration)>, AcceleratorError>;

    /// Remove a value which is no longer needed, if it is in the accelerator's
    /// memory.
    fn remove(&mut self, id: NodeId);
}
