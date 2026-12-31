//! Functions which convert the shapes and strides of tensors to the parameters of kernels.

use rten_gpu::{DimVec, GpuError, Grid, Tensor};

/// Maximum number of dimensions in elementwise operations, after merging adjacent ones where
/// possible.
pub const MAX_DIMS: usize = 6;

/// Maximum number of batch dimensions in matrix multiplications and attention, after merging
/// adjacent ones where possible.
pub const MAX_BATCH_DIMS: usize = 3;

/// Convert a size or offset for use by kernels, which use 32-bit integers.
pub(crate) fn to_u32(value: usize) -> Result<u32, GpuError> {
    u32::try_from(value).map_err(|_| GpuError::Unsupported("tensor is too large"))
}

/// Split a shape into the last `n_dims` dimensions and the ones before them.
pub(crate) fn split_last_dims(
    shape: &[usize],
    n_dims: usize,
) -> Result<(&[usize], &[usize]), GpuError> {
    let n_outer = shape
        .len()
        .checked_sub(n_dims)
        .ok_or(GpuError::InvalidArgument("input has too few dimensions"))?;
    Ok(shape.split_at(n_outer))
}

/// Split sizes or strides into an array for the last `N` dimensions and the ones before them.
pub(crate) fn split_last_array<const N: usize>(
    dims: &[usize],
) -> Result<(&[usize], [usize; N]), GpuError> {
    let (outer, last) = dims
        .split_last_chunk()
        .ok_or(GpuError::InvalidArgument("input has too few dimensions"))?;
    Ok((outer, *last))
}

/// Return the shape that results from broadcasting two shapes together.
pub(crate) fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>, GpuError> {
    let ndim = a.len().max(b.len());
    let size = |shape: &[usize], dim: usize| {
        let n_pad = ndim - shape.len();
        if dim < n_pad { 1 } else { shape[dim - n_pad] }
    };
    (0..ndim)
        .map(|dim| match (size(a, dim), size(b, dim)) {
            (a, b) if a == b => Ok(a),
            (1, b) => Ok(b),
            (a, 1) => Ok(a),
            _ => Err(GpuError::InvalidArgument("shapes can't be broadcast")),
        })
        .collect()
}

/// Merge adjacent dimensions which can be iterated over as if they were one, and
/// convert the result to kernel parameters.
///
/// `strides` contains the strides of each tensor that is accessed. The returned
/// shape and strides have the innermost dimension first, and are padded to `N`
/// dimensions.
pub(crate) fn merge_dims<const N: usize, const T: usize>(
    shape: &[usize],
    strides: [&[usize]; T],
) -> Result<([u32; N], [[u32; N]; T]), GpuError> {
    // Size and strides of each dimension.
    let mut merged: Vec<(usize, [usize; T])> = Vec::new();
    for dim in (0..shape.len()).rev() {
        let size = shape[dim];
        if size == 1 {
            continue;
        }
        let dim_strides = strides.map(|strides| strides[dim]);
        if let Some((inner_size, inner_strides)) = merged.last_mut()
            && (0..T).all(|i| dim_strides[i] == inner_strides[i] * *inner_size)
        {
            *inner_size *= size;
        } else {
            merged.push((size, dim_strides));
        }
    }
    if merged.len() > N {
        return Err(GpuError::Unsupported("too many dimensions"));
    }

    let mut out_shape = [1; N];
    let mut out_strides = [[0; N]; T];
    for (dim, (size, strides)) in merged.into_iter().enumerate() {
        out_shape[dim] = to_u32(size)?;
        for (out, stride) in out_strides.iter_mut().zip(strides) {
            out[dim] = to_u32(stride)?;
        }
    }
    Ok((out_shape, out_strides))
}

/// Return the strides of the last two dimensions of a tensor and the ones before them, after
/// broadcasting it to have the given batch dimensions.
pub(crate) fn matrix_strides(
    x: &Tensor,
    batch_shape: &[usize],
) -> Result<([u32; 2], DimVec), GpuError> {
    let (_, matrix_shape) = split_last_dims(x.shape(), 2)?;
    let mut strides = x.broadcast_strides(&[batch_shape, matrix_shape].concat())?;
    let [row_stride, col_stride] = [0, 1].map(|dim| strides[batch_shape.len() + dim]);
    strides.truncate(batch_shape.len());
    Ok(([to_u32(row_stride)?, to_u32(col_stride)?], strides))
}

/// Convert the sizes or strides of `N` dimensions to kernel parameters.
///
/// Panics if `sizes` has fewer than `N` elements.
pub(crate) fn innermost_first<const N: usize>(sizes: &[usize]) -> Result<[u32; N], GpuError> {
    let mut result = [0; N];
    for (i, value) in result.iter_mut().enumerate() {
        *value = to_u32(sizes[N - 1 - i])?;
    }
    Ok(result)
}

/// Return the size of the grid for an elementwise operation.
pub(crate) fn elementwise_grid(shape: &[u32; MAX_DIMS]) -> Grid {
    let [x, y, rest @ ..] = shape.map(|size| size as usize);
    Grid::Elements([x, y, rest.iter().product()])
}
