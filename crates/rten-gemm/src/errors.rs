use std::error::Error;
use std::fmt;
use std::fmt::Display;

/// Errors with matrix multiplication inputs.
#[derive(Clone, Debug, PartialEq)]
pub enum GemmError {
    /// Number of LHS and RHS batch inputs do not match.
    BatchSizeMismatch,
    /// Number of columns in LHS does not match rows of RHS.
    KSizeMismatch,
    /// Bias vector length does not match the corresponding output matrix size.
    WrongBiasSize,
    /// Quantization parameter size does not match corresponding input size.
    WrongQuantParamSize,
    /// Quantization parameters were provided for a pre-packed input.
    ///
    /// Quantization parameters for pre-packed inputs must be provided when
    /// the input is packed.
    QuantParamsWithPackedInput,
    /// The buffer provided for the output is too short.
    OutputSizeMismatch,
    /// The data was packed with a kernel that uses a different layout than
    /// the current kernel.
    PackedDataKernelMismatch,
    /// The data was packed with different cache blocking parameters than are
    /// currently being used.
    PackedDataBlockingMismatch,
    /// Block-quantized inputs are not supported for this data type.
    BlockQuantizedInputNotSupported,
    /// Quantization element size is not supported.
    QuantBitsNotSupported,
    /// An im2col plan could not be created for the image and parameters, or
    /// is incompatible with the image or GEMM executor it is used with.
    InvalidIm2Col,
}

impl Display for GemmError {
    fn fmt(&self, fmt: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::BatchSizeMismatch => {
                write!(fmt, "batches of `a` and `b` matrices must have same length")
            }
            Self::KSizeMismatch => {
                write!(fmt, "columns of matrix `a` must match rows of matrix `b`")
            }
            Self::WrongBiasSize => write!(fmt, "bias vector length is incorrect"),
            Self::WrongQuantParamSize => {
                write!(fmt, "quantization parameter size does not match input")
            }
            Self::QuantParamsWithPackedInput => {
                write!(fmt, "quantization parameters provided for pre-packed input")
            }
            Self::OutputSizeMismatch => write!(fmt, "output buffer has wrong length"),
            Self::PackedDataKernelMismatch => {
                write!(fmt, "matrix was packed with a different kernel")
            }
            Self::PackedDataBlockingMismatch => {
                write!(fmt, "matrix was packed with a different blocking size")
            }
            Self::BlockQuantizedInputNotSupported => {
                write!(fmt, "block-quantized inputs not supported for data type")
            }
            Self::QuantBitsNotSupported => {
                write!(
                    fmt,
                    "quantized input has an unsupported number of bits per element"
                )
            }
            Self::InvalidIm2Col => write!(fmt, "im2col plan is invalid or incompatible"),
        }
    }
}

impl Error for GemmError {}

/// Errors with block-quantized inputs.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum BlockQuantizedError {
    /// The block size is unsupported.
    UnsupportedBlockSize,
    /// The number of bits per element is unsupported.
    UnsupportedElementSize,
    /// The shape of the scales does not match the quantized data.
    ScalesShapeMismatch,
}

impl Display for BlockQuantizedError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::UnsupportedBlockSize => write!(f, "block size is unsupported"),
            Self::UnsupportedElementSize => write!(f, "unsupported bits-per-element"),
            Self::ScalesShapeMismatch => write!(f, "scales shape does not match quantized data"),
        }
    }
}

impl Error for BlockQuantizedError {}
