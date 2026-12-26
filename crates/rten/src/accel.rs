//! Support for running operators on accelerators such as GPUs and NPUs.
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
//! operator that is accelerated by a GPU on the CPU as well, and prints the
//! largest difference between the results.

use std::borrow::Cow;
use std::fmt;
use std::time::Duration;

use crate::buffer_pool::BufferPool;
use crate::env::env_flag;
use crate::graph::{NodeId, OperatorNode};
use crate::operator::OpError;
use crate::value::{DataType, Value, ValueView};

#[cfg(all(feature = "ane", target_os = "macos", target_arch = "aarch64"))]
mod ane;
#[cfg(any(feature = "ane", feature = "gpu", feature = "mpsgraph"))]
mod backend;
#[cfg(any(feature = "ane", feature = "gpu", feature = "mpsgraph"))]
pub use backend::{Backend, BackendOptions, accelerate_graph};
#[cfg(any(
    feature = "gpu",
    all(
        any(feature = "ane", feature = "mpsgraph"),
        target_os = "macos",
        target_arch = "aarch64"
    )
))]
mod einsum;
#[cfg(feature = "gpu")]
// This is unused if no backends are enabled.
#[cfg_attr(
    not(any(
        feature = "cuda",
        feature = "cutile",
        feature = "metal",
        feature = "vulkan"
    )),
    allow(dead_code)
)]
mod gpu;
#[cfg(all(feature = "mpsgraph", target_os = "macos", target_arch = "aarch64"))]
mod mpsgraph;
#[cfg(all(
    any(feature = "ane", feature = "mpsgraph"),
    target_os = "macos",
    target_arch = "aarch64"
))]
mod recording;
#[cfg(any(
    feature = "gpu",
    all(
        any(feature = "ane", feature = "mpsgraph"),
        target_os = "macos",
        target_arch = "aarch64"
    )
))]
mod support;
#[cfg(all(
    test,
    any(
        feature = "gpu",
        all(feature = "mpsgraph", target_os = "macos", target_arch = "aarch64")
    )
))]
mod test_ops;

/// Return true if debug info should be printed.
#[allow(unused)] // Unused if no accelerators are enabled
fn debug_enabled() -> bool {
    env_flag("RTEN_ACCEL_DEBUG", false)
}

/// A failure of an accelerator. For example, it ran out of memory.
#[derive(Clone, Debug, PartialEq)]
pub struct AcceleratorError(pub String);

impl fmt::Display for AcceleratorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for AcceleratorError {}

/// Reasons why an accelerator did not run an operator.
#[derive(Clone, Debug, PartialEq)]
#[allow(unused)] // Unused if no accelerators are enabled
pub enum RunOpError {
    /// The accelerator doesn't support the operator, or its inputs are invalid.
    ///
    /// The CPU should run it instead. If the inputs are invalid, this reports the same
    /// error as when no accelerator is used.
    Unsupported(Cow<'static, str>),

    /// The accelerator supports the operator, but running it on the CPU is expected to
    /// be faster.
    NotWorthwhile,

    /// The accelerator failed, so the run can't continue.
    Failed(AcceleratorError),
}

impl RunOpError {
    #[allow(unused)] // Unused if no accelerators are enabled
    pub fn unsupported(details: impl Into<Cow<'static, str>>) -> Self {
        Self::Unsupported(details.into())
    }
}

impl fmt::Display for RunOpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(details) => details.fmt(f),
            Self::NotWorthwhile => write!(f, "not worthwhile"),
            Self::Failed(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for RunOpError {}

impl From<AcceleratorError> for RunOpError {
    fn from(err: AcceleratorError) -> Self {
        Self::Failed(err)
    }
}

/// Convert an error from checking an operator's inputs.
///
/// The CPU then runs the operator, and reports the error if the inputs are invalid.
impl From<OpError> for RunOpError {
    fn from(err: OpError) -> Self {
        Self::Unsupported(err.to_string().into())
    }
}

/// Function which returns a value that is in the CPU's memory, or `None` if it
/// is only available on the accelerator.
pub type HostValues<'a> = dyn Fn(NodeId) -> Option<ValueView<'a>> + 'a;

/// Function which returns true if an operator is the last one to use a value.
pub type IsLastUse<'a> = dyn Fn(NodeId) -> bool + 'a;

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
    /// Run an operator and store its outputs, if the accelerator supports it and it is
    /// worthwhile.
    ///
    /// The operator can overwrite inputs in the accelerator's memory for which
    /// `is_last_use` returns true.
    fn run_op(
        &mut self,
        op_id: NodeId,
        op_node: &OperatorNode,
        host_values: &HostValues,
        is_last_use: &IsLastUse,
        pool: &BufferPool,
    ) -> Result<(), RunOpError>;

    /// Return the type and shape of a tensor, if it is in the accelerator's memory.
    fn dtype_and_shape(&self, id: NodeId) -> Option<(DataType, &[usize])>;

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
