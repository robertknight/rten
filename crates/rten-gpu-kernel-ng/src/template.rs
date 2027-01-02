//! Descriptions of kernels that have several variants.

use std::fmt;
use std::hash::Hash;

use crate::args::{Fields, Inputs, Params, Slots};
use crate::builder::Builder;

/// A template for a kernel.
///
/// The fields of the type are the template's arguments. Each combination of values that is used is
/// recorded and compiled separately, so use [`Params`](Self::Params) instead for anything that can
/// be supplied when launching the kernel.
///
/// Values can't be used in a different kernel than the one which created them:
///
/// ```compile_fail,E0521
/// use std::cell::Cell;
///
/// use rten_gpu_kernel_ng::{Builder, Expr, KernelTemplate, Fields, params};
///
/// thread_local! {
///     static OTHER_LEN: Cell<Option<Expr<'static, u32>>> = Cell::new(None);
/// }
///
/// params! {
///     struct LenParams {
///         len: u32,
///     }
/// }
///
/// #[derive(Clone, Debug, PartialEq, Eq, Hash)]
/// struct SaveLen;
///
/// impl KernelTemplate for SaveLen {
///     const NAME: &'static str = "save_len";
///     type Inputs = ();
///     type Params = LenParams;
///
///     fn record<'k>(&self, k: Builder<'k>, _: (), p: Fields<'k, LenParams>) {
///         OTHER_LEN.set(Some(p.len));
///     }
/// }
/// ```
pub trait KernelTemplate: Clone + fmt::Debug + Eq + Hash + Send + 'static {
    /// Name of the function in the generated code.
    const NAME: &'static str;

    /// Inputs of the kernel. Define these using [`inputs!`](crate::inputs), or use `()` if there
    /// aren't any.
    type Inputs: Inputs;

    /// Parameters of the kernel. Define these using [`params!`](crate::params), or use `()` if there
    /// aren't any.
    type Params: Params;

    /// Record the statements in the kernel. `inputs` and `p` contain the kernel's inputs and
    /// parameters.
    ///
    /// This must declare one output, after the inputs. Inputs which are not declared must be missing
    /// when this variant is launched.
    ///
    /// The kernel should store every element of its output. The others keep whatever value the
    /// memory had before.
    fn record<'k>(&self, k: Builder<'k>, inputs: Slots<Self::Inputs>, p: Fields<'k, Self::Params>);
}
