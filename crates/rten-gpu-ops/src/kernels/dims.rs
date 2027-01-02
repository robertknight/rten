//! Positions in tensors with more dimensions than a grid of threads.
//!
//! Shapes, strides and positions are innermost first.

use rten_gpu_kernel_ng::{Builder, Expr};

use crate::shape::MAX_DIMS;

/// Declare the position of each thread in a tensor.
///
/// The kernel must be launched with [`elementwise_grid`](crate::shape::elementwise_grid).
pub(super) fn tensor_position<'k>(
    k: Builder<'k>,
    shape: [Expr<'k, u32>; MAX_DIMS],
) -> [Expr<'k, u32>; MAX_DIMS] {
    // Threads have three dimensions. The last one contains all of the outer dimensions.
    let [x, y, outer] = k.thread_position(["x", "y", "outer"]);
    let z = k.let_("z", outer % shape[2]);
    let w = k.let_("w", outer / shape[2] % shape[3]);
    let rest = k.let_("rest", outer / shape[2] / shape[3]);
    let v = k.let_("v", rest % shape[4]);
    let u = k.let_("u", rest / shape[4]);
    [x, y, z, w, v, u]
}

/// Return the index of the element at a position in a tensor.
pub(super) fn element_index<'k>(
    position: [Expr<'k, u32>; MAX_DIMS],
    strides: [Expr<'k, u32>; MAX_DIMS],
) -> Expr<'k, u32> {
    (std::iter::zip(position, strides))
        .map(|(position, stride)| position * stride)
        .reduce(|sum, offset| sum + offset)
        .expect("should have at least one dimension")
}

/// Convert an index to a position in a dimension. Negative indices are relative to the end.
///
/// The result is outside of the dimension if the index is out of range.
pub(super) fn resolve_index<'k>(index: Expr<'k, i32>, size: Expr<'k, u32>) -> Expr<'k, i32> {
    index.less_than(0).select(index + size.to_i32(), index)
}

/// Convert a position that can be outside of a dimension to an index which is always inside.
///
/// Returns the index, and a condition which is true if the position is inside the dimension. This
/// declares variables for the position and the index, whose names start with `name`.
///
/// Launches fail if the size is zero.
pub(super) fn clamp_position<'k>(
    k: Builder<'k>,
    name: &str,
    position: Expr<'k, i32>,
    size: Expr<'k, u32>,
) -> (Expr<'k, u32>, Expr<'k, bool>) {
    let position = k.let_unique(&format!("{name}_position"), position);
    let index = k.let_unique(name, position.clamp_index(size));
    // Clamping changes positions which are outside of the dimension.
    (index, index.to_i32().equals(position))
}
