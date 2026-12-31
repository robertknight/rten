//! Parameters which are used by several kernels.

use rten_gpu::GpuError;
use rten_gpu_kernel::params;

use crate::options::Window;
use crate::shape::{MAX_BATCH_DIMS, to_u32};

params! {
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
        pub batch_shape: [u32; MAX_BATCH_DIMS],
        pub a_batch_strides: [u32; MAX_BATCH_DIMS],
        pub b_batch_strides: [u32; MAX_BATCH_DIMS],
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
        pub batch_shape: [u32; MAX_BATCH_DIMS],
        pub q_batch_strides: [u32; MAX_BATCH_DIMS],
        pub k_batch_strides: [u32; MAX_BATCH_DIMS],
        pub v_batch_strides: [u32; MAX_BATCH_DIMS],
        pub bias_batch_strides: [u32; MAX_BATCH_DIMS],
    }
}

impl MatMulParams {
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

impl WindowParams {
    pub fn new(
        [in_channels, in_h, in_w]: [usize; 3],
        out_channels: usize,
        kernel_size: [usize; 2],
        window: &Window,
    ) -> Result<WindowParams, GpuError> {
        // Kernels can divide by the strides.
        if window.strides.contains(&0) {
            return Err(GpuError::InvalidArgument("stride is zero"));
        }
        // Kernels calculate offsets within each image as 32-bit integers.
        to_u32(in_channels * in_h * in_w)?;
        to_u32(window.out_size.iter().product())?;
        Ok(WindowParams {
            in_channels: to_u32(in_channels)?,
            out_channels: to_u32(out_channels)?,
            in_h: to_u32(in_h)?,
            in_w: to_u32(in_w)?,
            out_h: to_u32(window.out_size[0])?,
            out_w: to_u32(window.out_size[1])?,
            kernel_h: to_u32(kernel_size[0])?,
            kernel_w: to_u32(kernel_size[1])?,
            stride_y: to_u32(window.strides[0])?,
            stride_x: to_u32(window.strides[1])?,
            dilation_y: to_u32(window.dilations[0])?,
            dilation_x: to_u32(window.dilations[1])?,
            pad_top: to_u32(window.pad_start[0])?,
            pad_left: to_u32(window.pad_start[1])?,
        })
    }
}
