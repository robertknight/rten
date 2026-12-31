use std::fmt;

/// Errors running operations on the GPU.
#[derive(Clone, Debug, PartialEq)]
pub enum GpuError {
    /// The shapes or other arguments of an operation are invalid.
    InvalidArgument(&'static str),

    /// The operation is valid, but not supported.
    Unsupported(&'static str),

    /// The backend's framework reported an error or is not available.
    Framework(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(details) => write!(f, "invalid argument: {details}"),
            Self::Unsupported(details) => write!(f, "unsupported: {details}"),
            Self::Framework(details) => write!(f, "GPU error: {details}"),
        }
    }
}

impl std::error::Error for GpuError {}
