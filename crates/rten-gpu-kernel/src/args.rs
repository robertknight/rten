//! Inputs and parameters that are passed to kernels.
//!
//! [`inputs!`](crate::inputs) and [`params!`](crate::params) define structs which implement the
//! traits in this module.

pub(crate) mod identifier;
pub(crate) mod inputs;
pub(crate) mod params;

pub use identifier::Identifier;
pub use inputs::{InputSlot, InputValues, Inputs};
pub use params::{ParamPosition, ParamStruct, ParamType, Params};
