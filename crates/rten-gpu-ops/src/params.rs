//! Parameters which are used by several kernels.

use rten_gpu::params;

use crate::elementwise::N_ARGS;
use crate::kernels::MAX_DIMS;

params! {
    /// Shape or strides of a tensor, innermost first. Shapes are padded at the end
    /// with ones.
    ///
    /// This is a struct because arrays can't be passed to functions in all languages.
    pub(crate) struct Dims {
        pub dims: [u32; MAX_DIMS],
    }

    /// Parameters for kernels which apply a sliding window to an image.
    pub struct WindowParams {
        pub in_channels: u32,
        pub out_channels: u32,
        pub in_h: u32,
        pub in_w: u32,
        pub out_h: u32,
        pub out_w: u32,
        pub kernel_h: u32,
        pub kernel_w: u32,
        pub stride_y: u32,
        pub stride_x: u32,
        pub dilation_y: u32,
        pub dilation_x: u32,
        pub pad_top: u32,
        pub pad_left: u32,

        /// Arguments of the activation, for shared kernels that support one.
        pub args: [f32; N_ARGS],
    }

    /// Parameters for a batch of matrix multiplications.
    ///
    /// Strides are in units of elements.
    pub struct MatMulParams {
        pub alpha: f32,
        pub rows: u32,
        pub cols: u32,
        pub depth: u32,

        /// Offset between rows and columns of `a`.
        pub a_strides: [u32; 2],

        /// Offset between rows and columns of `b`.
        pub b_strides: [u32; 2],

        /// Shape and strides of batch dimensions, innermost first.
        pub batch_shape: [u32; MAX_DIMS - 2],
        pub a_batch_strides: [u32; MAX_DIMS - 2],
        pub b_batch_strides: [u32; MAX_DIMS - 2],
    }

    /// Parameters for attention.
    ///
    /// Strides are in units of elements.
    pub struct AttentionParams {
        /// Multiplier for `q @ k`.
        pub scale: f32,

        /// Multiplier for the output.
        pub out_scale: f32,

        /// Number of rows in `q` and the output.
        pub rows: u32,

        /// Number of columns in `k` and rows in `v`.
        pub keys: u32,

        /// Number of columns in `q` and `v`, and rows in `k`.
        pub depth: u32,

        /// Offset between rows and columns.
        pub q_strides: [u32; 2],
        pub k_strides: [u32; 2],
        pub v_strides: [u32; 2],
        pub bias_strides: [u32; 2],

        /// Shape and strides of batch dimensions, innermost first.
        pub batch_shape: [u32; MAX_DIMS - 2],
        pub q_batch_strides: [u32; MAX_DIMS - 2],
        pub k_batch_strides: [u32; MAX_DIMS - 2],
        pub v_batch_strides: [u32; MAX_DIMS - 2],
        pub bias_batch_strides: [u32; MAX_DIMS - 2],
    }
}

impl From<[u32; MAX_DIMS]> for Dims {
    fn from(dims: [u32; MAX_DIMS]) -> Dims {
        Dims { dims }
    }
}

impl MatMulParams {
    /// Return flags which are set if elements in each row of `a` (1) and `b` (2)
    /// are contiguous.
    pub fn contiguous_rows(&self) -> i32 {
        (self.a_strides[1] == 1) as i32 | ((self.b_strides[1] == 1) as i32) << 1
    }

    /// Return the total number of matrices in the batch.
    pub fn batch_size(&self) -> usize {
        self.batch_shape.iter().map(|size| *size as usize).product()
    }
}

impl AttentionParams {
    /// Return the total number of matrices in the batch.
    pub fn batch_size(&self) -> usize {
        self.batch_shape.iter().map(|size| *size as usize).product()
    }

    /// Return true if the rows or the columns of each of `q`, `k` and `v` are contiguous.
    pub fn has_contiguous_inputs(&self) -> bool {
        [self.q_strides, self.k_strides, self.v_strides]
            .iter()
            .all(|strides| strides.contains(&1))
    }
}
