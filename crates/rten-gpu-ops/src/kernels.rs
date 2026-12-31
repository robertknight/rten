//! Kernels for each operation.

pub(crate) mod convert;
pub(crate) mod elementwise;
pub(crate) mod images;
pub(crate) mod matmul;
pub(crate) mod params;
pub(crate) mod positions;
pub(crate) mod recurrent;
pub(crate) mod rows;
pub(crate) mod sort;
#[cfg(test)]
pub(crate) mod variants;
pub(crate) mod winograd;

/// Return all combinations of values for some flags.
#[cfg(test)]
fn all_flags<const N: usize>() -> impl Iterator<Item = [bool; N]> {
    (0..1 << N).map(|bits| std::array::from_fn(|i| bits & (1 << i) != 0))
}
