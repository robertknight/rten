//! Definitions of operations on rows, which are shared by all backends.

/// Operations which reduce a sequence of elements to one.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ReduceOp {
    Mean,
    Sum,
    /// Square root of the sum of squares.
    L2,
    Max,
}

impl ReduceOp {
    pub(crate) const ALL: [ReduceOp; 4] = [Self::Mean, Self::Sum, Self::L2, Self::Max];

    /// Return the value that identifies this operation in kernels.
    pub(crate) fn code(self) -> i32 {
        self as i32
    }
}

/// Variants of layer normalization.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct LayerNormOp {
    pub has_scale: bool,
    pub has_bias: bool,

    /// Divide by the root mean square instead of subtracting the mean and dividing
    /// by the standard deviation.
    pub rms: bool,

    /// The scale and bias have an element for each channel instead of each element in a row.
    pub is_instance_norm: bool,
}

impl LayerNormOp {
    /// Return all variants except those for instance normalization.
    #[cfg(any(test, feature = "testing"))]
    pub fn all() -> [LayerNormOp; 8] {
        std::array::from_fn(|code| Self::from_code(code as i32))
    }

    /// Return the variant that is identified by a value returned by [`code`](Self::code).
    pub fn from_code(code: i32) -> LayerNormOp {
        LayerNormOp {
            has_bias: code & 1 != 0,
            has_scale: code & 2 != 0,
            rms: code & 4 != 0,
            is_instance_norm: code & 8 != 0,
        }
    }

    /// Return the value that identifies this variant in kernels.
    pub fn code(self) -> i32 {
        self.has_bias as i32
            | (self.has_scale as i32) << 1
            | (self.rms as i32) << 2
            | (self.is_instance_norm as i32) << 3
    }
}

/// Variants of softmax.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct SoftmaxOp {
    /// Add the second input to the first.
    pub has_bias: bool,

    /// Return zeros for rows where all inputs are negative infinity, instead of NaNs.
    pub flush_nans: bool,

    /// Return the logarithm of the result.
    pub log: bool,
}

impl SoftmaxOp {
    #[cfg(any(test, feature = "testing"))]
    pub fn all() -> [SoftmaxOp; 8] {
        std::array::from_fn(|code| Self::from_code(code as i32))
    }

    /// Return the variant that is identified by a value returned by [`code`](Self::code).
    pub fn from_code(code: i32) -> SoftmaxOp {
        SoftmaxOp {
            has_bias: code & 1 != 0,
            flush_nans: code & 2 != 0,
            log: code & 4 != 0,
        }
    }

    /// Return the value that identifies this variant in kernels.
    pub fn code(self) -> i32 {
        self.has_bias as i32 | (self.flush_nans as i32) << 1 | (self.log as i32) << 2
    }
}
