//! Window positions and image shapes for kernels which use the old kernel language.

use rten_gpu_kernel::{Fields, Param, Recorder, Size, Varying};

use super::params::WindowParams;

/// The height and width of images.
type ImageSize = [Size; 2];

/// Return the sizes and strides of the rows and columns of an image.
pub(super) fn image_dims([height, width]: ImageSize) -> [[Size; 2]; 2] {
    [[height, width], [width, 1.into()]]
}

/// Return the position of an element of a window in an input image.
///
/// `params` contains the stride, dilation and padding. See [`window_y`] and [`window_x`]. This wraps
/// if the position is less than zero.
pub(super) fn window_position<'r>(
    r: &'r Recorder,
    out: Varying<'r, u32>,
    kernel: Varying<'r, u32>,
    params: [Param<u32>; 3],
) -> Varying<'r, u32> {
    let [stride, dilation, padding] = params.map(|param| r.param(param));
    out * stride + kernel * dilation - padding
}

/// Return the parameters for [`window_position`] in the Y dimension.
pub(super) fn window_y(p: Fields<WindowParams>) -> [Param<u32>; 3] {
    [p.stride_y, p.dilation_y, p.pad_top]
}

/// Return the parameters for [`window_position`] in the X dimension.
pub(super) fn window_x(p: Fields<WindowParams>) -> [Param<u32>; 3] {
    [p.stride_x, p.dilation_x, p.pad_left]
}
