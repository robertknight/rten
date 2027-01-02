//! Kernels for each operation.
//!
//! Each kernel is a [`KernelTemplate`](rten_gpu_kernel_ng::KernelTemplate), except for those in
//! [`matmul`], [`recurrent`], [`sort`] and [`winograd`] which still use the
//! one from [`rten_gpu_kernel`]. In [`positions`], the output depends on the positions of elements.

pub(crate) mod batch_norm;
pub(crate) mod convert;
pub(crate) mod depthwise_conv;
mod dims;
pub(crate) mod elementwise;
pub(crate) mod fill;
pub(crate) mod gather;
pub(crate) mod images;
pub(crate) mod layer_norm;
mod math;
pub(crate) mod matmul;
pub(crate) mod old_elementwise;
pub(crate) mod old_images;
pub(crate) mod params;
pub(crate) mod positions;
pub(crate) mod recurrent;
pub(crate) mod reduce;
pub(crate) mod scatter;
pub(crate) mod select;
pub(crate) mod softmax;
pub(crate) mod sort;
#[cfg(test)]
pub(crate) mod variants;
pub(crate) mod winograd;

/// Return all combinations of values for some flags.
#[cfg(test)]
fn all_flags<const N: usize>() -> impl Iterator<Item = [bool; N]> {
    (0..1 << N).map(|bits| std::array::from_fn(|i| bits & (1 << i) != 0))
}
