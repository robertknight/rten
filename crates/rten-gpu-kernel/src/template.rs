//! Descriptions of kernels that have several variants.

use std::fmt;
use std::hash::Hash;

use crate::args::inputs::Slots;
use crate::args::params::Fields;
use crate::args::{Inputs, ParamStruct};
use crate::recorder::{KernelBuilder, Stored};

/// A template for a kernel.
///
/// The fields of the type are the template's arguments. Each combination of values that is used is
/// recorded and compiled separately, so use [`Params`](Self::Params) instead for anything that can
/// be supplied when launching the kernel.
pub trait KernelTemplate: Clone + fmt::Debug + Eq + Hash + Send + 'static {
    /// Name of the function in the kernel's source. This must be a valid
    /// [`Identifier`](crate::args::Identifier).
    const NAME: &'static str;

    /// Inputs of the kernel. Define these using [`inputs!`](crate::inputs), or use
    /// [`NoInputs`](crate::NoInputs).
    type Inputs: Inputs;

    /// Parameters of the kernel. Define these using [`params!`](crate::params).
    type Params: ParamStruct;

    /// Whether to use more threads for long rows, if the kernel processes rows.
    ///
    /// This reduces the number of rows which are processed at the same time, so that they stay
    /// in the cache if the kernel reads them several times. Backends can ignore this.
    const SPLIT_ROWS: bool = false;

    /// Record the operations in the kernel. `inputs` and `p` contain the kernel's inputs and
    /// parameters.
    ///
    /// If a variant doesn't load an input, it can be launched without it.
    ///
    /// The kernel should write every element of its output. Any elements not written by the kernel
    /// will have whatever value they had before the kernel ran.
    fn record<'r>(
        &self,
        k: KernelBuilder<'r>,
        inputs: Slots<Self::Inputs>,
        p: Fields<Self::Params>,
    ) -> Stored<'r>;
}
