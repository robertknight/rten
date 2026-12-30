//! Translates recorded kernels to the formats that backends compile.

pub(crate) mod source;
#[cfg(feature = "spirv")]
pub(crate) mod spirv;
