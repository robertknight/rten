//! Kernels for each operation.
//!
//! Each kernel is a [`KernelTemplate`](rten_gpu_kernel::KernelTemplate), except for [`layer_norm`],
//! [`reduce`] and [`softmax`] which use the one from [`rten_gpu_kernel_ng`]. They are grouped by how they
//! compute the output: [`rows`] has the kernels where a group of threads computes each row, and in
//! [`positions`] the output depends on the positions of elements.

pub(crate) mod convert;
pub(crate) mod elementwise;
pub(crate) mod images;
pub(crate) mod layer_norm;
pub(crate) mod matmul;
pub(crate) mod params;
pub(crate) mod positions;
pub(crate) mod recurrent;
pub(crate) mod reduce;
pub(crate) mod rows;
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
