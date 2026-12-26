use std::error::Error;
use std::fmt::{Display, Formatter};

#[cfg(any(feature = "ane", feature = "gpu", feature = "mpsgraph"))]
use crate::accel::AcceleratorError;
use crate::graph::DuplicateNodeName;
use crate::optimize::OptimizeError;
use crate::value::oversized_dim;

/// Errors that occur when loading a model.
#[derive(Debug)]
pub struct LoadError {
    inner: LoadErrorImpl,
    node: Option<String>,
}

impl LoadError {
    pub(crate) fn new(kind: LoadErrorImpl) -> Self {
        Self {
            inner: kind,
            node: None,
        }
    }

    pub(crate) fn for_node(node: Option<&str>, kind: LoadErrorImpl) -> Self {
        Self {
            inner: kind,
            node: node.map(|n| n.to_string()),
        }
    }

    /// The name of the graph node that this error relates to.
    ///
    /// This can be `None` if the error is not about a specific node, or if that
    /// node doesn't have a name.
    pub fn node(&self) -> Option<&str> {
        self.node.as_deref()
    }

    /// Return the category of error.
    pub fn kind(&self) -> LoadErrorKind {
        self.inner.kind()
    }
}

impl From<DuplicateNodeName> for LoadError {
    fn from(err: DuplicateNodeName) -> Self {
        Self::for_node(
            Some(err.name()),
            LoadErrorImpl::GraphError("duplicate node name".into()),
        )
    }
}

impl Display for LoadError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        if let Some(node) = self.node.as_deref() {
            write!(f, "in node \"{}\": {}", node, self.inner)
        } else {
            self.inner.fmt(f)
        }
    }
}

impl Error for LoadError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.inner.source()
    }
}

impl From<LoadErrorImpl> for LoadError {
    fn from(val: LoadErrorImpl) -> Self {
        Self::new(val)
    }
}

/// Categories of error when loading a model.
///
/// See [`LoadError::kind`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum LoadErrorKind {
    /// An I/O error occurred reading the model file.
    IoError,

    /// An error occurred parsing the model file.
    ParseError,

    /// Failed to deserialize an operator.
    OperatorInvalid,

    /// There was a problem with the graph structure.
    GraphError,

    /// A problem occurred while optimizing the model.
    OptimizeError,

    /// Strict shape inference is enabled and shape inference failed.
    ShapeInferenceFailed,

    /// The model file type was unrecognized.
    UnknownFileType,

    /// There was a problem loading weights from an external file.
    ExternalDataError,

    /// The model file type is recognized, but support for this format was not
    /// enabled when the `rten` crate was built.
    FormatNotEnabled,

    /// Failed to prepare an accelerator, such as a GPU, to run the model.
    ///
    /// For example, there was not enough memory for the weights. This is not used if
    /// no accelerator is available, as the model runs on the CPU instead.
    AcceleratorError,
}

/// The internal implementation of [`LoadError`].
#[derive(Debug)]
pub(crate) enum LoadErrorImpl {
    /// An error occurred reading the file from disk.
    ReadFailed(std::io::Error),

    /// There was a problem with the file's header.
    #[cfg(feature = "rten_format")]
    InvalidHeader(Box<dyn Error + Send + Sync>),

    /// An error occurred parsing the data describing the model structure.
    ParseFailed(Box<dyn Error + Send + Sync>),

    /// An error occurred deserializing an operator.
    OperatorInvalid(Box<dyn Error + Send + Sync>),

    /// An error occurred while traversing the model's graph to instantiate
    /// nodes and connections.
    GraphError(Box<dyn Error + Send + Sync>),

    /// An error occurred while optimizing the graph.
    OptimizeError(Box<OptimizeError>),

    /// The file type of the model could not be determined.
    UnknownFileType,

    /// An error occurred reading tensor data stored externally.
    #[cfg(feature = "onnx_format")]
    ExternalDataError(Box<dyn Error + Send + Sync>),

    /// The model file type is supported by RTen, but the necessary crate
    /// features were not enabled.
    #[allow(unused)]
    FormatNotEnabled,

    /// Preparing to run the graph on an accelerator failed.
    #[cfg(any(feature = "ane", feature = "gpu", feature = "mpsgraph"))]
    AcceleratorError(AcceleratorError),
}

impl LoadErrorImpl {
    fn kind(&self) -> LoadErrorKind {
        type Kind = LoadErrorKind;

        match self {
            Self::ReadFailed(_) => Kind::IoError,
            #[cfg(feature = "rten_format")]
            Self::InvalidHeader(_) => Kind::ParseError,
            Self::ParseFailed(_) => Kind::ParseError,
            Self::OperatorInvalid(_) => Kind::OperatorInvalid,
            Self::GraphError(_) => Kind::GraphError,
            Self::OptimizeError(err) => match **err {
                OptimizeError::RunError(_) | OptimizeError::DuplicateNodeName(_) => {
                    Kind::OptimizeError
                }
                OptimizeError::InferShapesError(_) => Kind::ShapeInferenceFailed,
            },
            Self::UnknownFileType => Kind::UnknownFileType,
            #[cfg(feature = "onnx_format")]
            Self::ExternalDataError(_) => Kind::ExternalDataError,
            Self::FormatNotEnabled => Kind::FormatNotEnabled,
            #[cfg(any(feature = "ane", feature = "gpu", feature = "mpsgraph"))]
            Self::AcceleratorError(_) => Kind::AcceleratorError,
        }
    }

    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::ReadFailed(err) => Some(err),
            #[cfg(feature = "rten_format")]
            Self::InvalidHeader(err) => Some(err.as_ref()),
            Self::ParseFailed(err) => Some(err.as_ref()),
            Self::OperatorInvalid(err) => Some(err.as_ref()),
            Self::GraphError(err) => Some(err.as_ref()),
            Self::OptimizeError(err) => Some(err),
            Self::UnknownFileType => None,
            #[cfg(feature = "onnx_format")]
            Self::ExternalDataError(err) => Some(err.as_ref()),
            Self::FormatNotEnabled => None,
            #[cfg(any(feature = "ane", feature = "gpu", feature = "mpsgraph"))]
            Self::AcceleratorError(err) => Some(err),
        }
    }
}

impl Display for LoadErrorImpl {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ReadFailed(e) => write!(f, "read error: {e}"),
            #[cfg(feature = "rten_format")]
            Self::InvalidHeader(e) => write!(f, "invalid header: {e}"),
            Self::ParseFailed(e) => write!(f, "parse error: {e}"),
            Self::OperatorInvalid(e) => write!(f, "operator error: {e}"),
            Self::GraphError(e) => write!(f, "graph error: {e}"),
            Self::OptimizeError(err) => match &**err {
                OptimizeError::InferShapesError(e) => write!(f, "shape inference failed: {e}"),
                e => write!(f, "graph optimization error: {e}"),
            },
            Self::UnknownFileType => write!(f, "unknown model file type"),
            #[cfg(feature = "onnx_format")]
            Self::ExternalDataError(e) => write!(f, "external data error: {e}"),
            Self::FormatNotEnabled => {
                write!(f, "rten was built without support for this model format")
            }
            #[cfg(any(feature = "ane", feature = "gpu", feature = "mpsgraph"))]
            Self::AcceleratorError(e) => write!(f, "accelerator error: {e}"),
        }
    }
}

/// Create a [`LoadError`] that relates to a specific graph node.
macro_rules! load_error {
    ($kind:ident, $node_name:expr, $format_str:literal, $($arg:tt)*) => {{
        let err = format!($format_str, $($arg)*);
        LoadError::for_node($node_name, LoadErrorImpl::$kind(err.into()))
    }};

    ($kind:ident, $node_name:expr, $err:expr) => {{
        LoadError::for_node($node_name, LoadErrorImpl::$kind($err.into()))
    }}
}

pub(crate) use load_error;

/// Check that the dimension sizes of a node's shape do not exceed
/// [`MAX_DIM_SIZE`](crate::value::MAX_DIM_SIZE).
pub(crate) fn check_dim_sizes(node_name: Option<&str>, shape: &[usize]) -> Result<(), LoadError> {
    match oversized_dim(shape) {
        Some(size) => Err(load_error!(
            GraphError,
            node_name,
            "dimension size {} exceeds i32::MAX",
            size
        )),
        None => Ok(()),
    }
}
