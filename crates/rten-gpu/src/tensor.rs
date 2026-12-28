use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use smallvec::SmallVec;

use crate::GpuError;
use crate::device::{Buffer, BufferSlice};

/// Identifies the type of elements in a [`Tensor`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum DataType {
    Float32,
    Int32,
}

impl DataType {
    /// Return the size of an element in bytes.
    pub(crate) const fn size(self) -> usize {
        match self {
            Self::Float32 | Self::Int32 => 4,
        }
    }
}

/// Types of element that can be stored in a [`Tensor`].
///
/// # Safety
///
/// Must be a type without padding, for which all bit patterns are valid. It must have
/// the same size as `DTYPE`.
pub unsafe trait Element: Copy {
    const DTYPE: DataType;
}

unsafe impl Element for f32 {
    const DTYPE: DataType = DataType::Float32;
}

unsafe impl Element for i32 {
    const DTYPE: DataType = DataType::Int32;
}

pub(crate) fn as_bytes<T: Element>(data: &[T]) -> &[u8] {
    // Safety: `data` is valid for this many bytes, and `Element` types don't
    // contain padding.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), size_of_val(data)) }
}

/// Tracks whether a group of operations, which an encoder waits for together, has
/// completed.
#[derive(Clone, Debug, Default)]
pub(crate) struct Batch(Arc<AtomicBool>);

impl Batch {
    /// Record that all of the operations completed successfully.
    pub fn set_complete(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn is_complete(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    pub fn is_same(&self, other: &Batch) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// A strided view of a buffer which the GPU can access.
///
/// Cloning a tensor or changing its layout doesn't copy the elements.
#[derive(Clone, Debug)]
pub struct Tensor {
    buffer: Arc<dyn Buffer>,

    /// Operations which write to the buffer, or `None` if it was initialized when it
    /// was created.
    batch: Option<Batch>,

    dtype: DataType,

    /// Offset of the first element.
    offset: usize,
    shape: DimVec,
    strides: DimVec,
}

/// Sizes or strides of dimensions. These are stored inline for most tensors.
pub(crate) type DimVec = SmallVec<usize, 5>;

/// Return the number of elements in a tensor, or `None` if its size in bytes could
/// exceed `isize::MAX`.
///
/// This is the same for all data types, so it assumes the largest size of element.
pub(crate) fn checked_len(shape: &[usize]) -> Option<usize> {
    const MAX_LEN: usize = isize::MAX as usize / DataType::Float32.size();
    shape
        .iter()
        .try_fold(1usize, |len, size| len.checked_mul(*size))
        .filter(|len| *len <= MAX_LEN)
}

/// Return the strides of a tensor whose elements are contiguous.
fn contiguous_strides(shape: &[usize]) -> DimVec {
    (0..shape.len())
        .map(|dim| shape[dim + 1..].iter().product())
        .collect()
}

impl Tensor {
    /// Create a tensor which uses the start of a buffer.
    ///
    /// `batch` contains the operations which write to the buffer, if it is not
    /// already initialized.
    ///
    /// Panics if the buffer is too small.
    pub(crate) fn from_buffer(
        buffer: Arc<dyn Buffer>,
        dtype: DataType,
        shape: &[usize],
        batch: Option<Batch>,
    ) -> Tensor {
        assert!(checked_len(shape).is_some_and(|len| len * dtype.size() <= buffer.byte_len()));
        Tensor {
            buffer,
            batch,
            dtype,
            offset: 0,
            shape: shape.into(),
            strides: contiguous_strides(shape),
        }
    }

    /// Return the type of the elements.
    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    /// Return the size of each dimension.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Return the offset between adjacent elements in each dimension.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Return the number of elements.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return the largest index of an element, relative to the first one.
    pub(crate) fn max_index(&self) -> usize {
        self.shape
            .iter()
            .zip(&self.strides)
            .map(|(size, stride)| size.saturating_sub(1) * stride)
            .sum()
    }

    /// Return the distance from the first element to the end of the last one, in elements.
    fn extent(&self) -> usize {
        if self.is_empty() {
            0
        } else {
            self.max_index() + 1
        }
    }

    /// Return true if the parts of buffers between the first and last elements of two tensors
    /// overlap.
    pub(crate) fn overlaps(&self, other: &Tensor) -> bool {
        self.shares_buffer(other)
            && self.offset < other.offset + other.extent()
            && other.offset < self.offset + self.extent()
    }

    /// Return true if elements are stored in row-major order without gaps.
    pub fn is_contiguous(&self) -> bool {
        let mut expected = 1;
        self.shape
            .iter()
            .zip(&self.strides)
            .rev()
            .all(|(&size, &stride)| {
                let matches = size == 1 || stride == expected;
                expected *= size;
                matches
            })
    }

    /// Return the size of a dimension.
    fn size(&self, dim: usize) -> Result<usize, GpuError> {
        self.shape
            .get(dim)
            .copied()
            .ok_or(GpuError::InvalidArgument("dimension is out of range"))
    }

    /// Reorder dimensions.
    ///
    /// Fails if `perm` is not a permutation of the tensor's dimensions.
    pub fn permute(&self, perm: &[usize]) -> Result<Tensor, GpuError> {
        if perm.len() != self.ndim() || !(0..self.ndim()).all(|dim| perm.contains(&dim)) {
            return Err(GpuError::InvalidArgument("invalid permutation"));
        }
        Ok(Tensor {
            shape: perm.iter().map(|&dim| self.shape[dim]).collect(),
            strides: perm.iter().map(|&dim| self.strides[dim]).collect(),
            ..self.clone()
        })
    }

    /// Select elements `start..end` of a dimension.
    ///
    /// Fails if the range is out of bounds.
    pub fn slice(&self, dim: usize, start: usize, end: usize) -> Result<Tensor, GpuError> {
        if start > end || end > self.size(dim)? {
            return Err(GpuError::InvalidArgument("slice is out of range"));
        }
        let mut result = self.clone();
        // Keep the offset inside the buffer if the result is empty.
        if start < end {
            result.offset += start * self.strides[dim];
        }
        result.shape[dim] = end - start;
        Ok(result)
    }

    /// Select every `step`-th element of a dimension, starting with the first.
    ///
    /// Fails if `step` is zero.
    pub fn step_by(&self, dim: usize, step: usize) -> Result<Tensor, GpuError> {
        if step == 0 {
            return Err(GpuError::InvalidArgument("step is zero"));
        }
        let mut result = self.clone();
        result.shape[dim] = self.size(dim)?.div_ceil(step);
        result.strides[dim] *= step;
        Ok(result)
    }

    /// Replace a dimension with several whose sizes have the same product.
    ///
    /// Fails if the product is different.
    pub fn split_dim(&self, dim: usize, sizes: &[usize]) -> Result<Tensor, GpuError> {
        if Some(self.size(dim)?) != checked_len(sizes) {
            return Err(GpuError::InvalidArgument("sizes don't match dimension"));
        }
        let strides = contiguous_strides(sizes)
            .into_iter()
            .map(|stride| stride * self.strides[dim]);
        let mut result = self.clone();
        result.shape.splice(dim..=dim, sizes.iter().copied());
        result.strides.splice(dim..=dim, strides);
        Ok(result)
    }

    /// Repeat dimensions of size one, and add leading dimensions, to match
    /// `shape`.
    pub fn broadcast(&self, shape: &[usize]) -> Result<Tensor, GpuError> {
        Ok(Tensor {
            shape: shape.into(),
            strides: self.broadcast_strides(shape)?,
            ..self.clone()
        })
    }

    /// Change the shape by adding and removing dimensions of size one.
    pub(crate) fn replace_unit_dims(&self, shape: &[usize]) -> Result<Tensor, GpuError> {
        let mut dims = self
            .shape
            .iter()
            .zip(&self.strides)
            .filter(|(size, _)| **size != 1);
        let mut strides = DimVec::with_capacity(shape.len());
        for &size in shape {
            strides.push(match size {
                1 => 0,
                _ => match dims.next() {
                    Some((&dim_size, &stride)) if dim_size == size => stride,
                    _ => return Err(GpuError::InvalidArgument("shapes don't match")),
                },
            });
        }
        if dims.next().is_some() {
            return Err(GpuError::InvalidArgument("shapes don't match"));
        }
        Ok(Tensor {
            shape: shape.into(),
            strides,
            ..self.clone()
        })
    }

    /// Remove a dimension of size one.
    ///
    /// Fails if the dimension has a different size.
    pub fn squeeze(&self, dim: usize) -> Result<Tensor, GpuError> {
        if self.size(dim)? != 1 {
            return Err(GpuError::InvalidArgument("size of dimension is not one"));
        }
        let mut result = self.clone();
        result.shape.remove(dim);
        result.strides.remove(dim);
        Ok(result)
    }

    /// Insert a dimension of size one.
    ///
    /// Fails if `dim` is greater than the number of dimensions.
    pub fn unsqueeze(&self, dim: usize) -> Result<Tensor, GpuError> {
        if dim > self.ndim() {
            return Err(GpuError::InvalidArgument("dimension is out of range"));
        }
        let mut result = self.clone();
        result.shape.insert(dim, 1);
        result.strides.insert(dim, 0);
        Ok(result)
    }

    /// Change the shape of a contiguous tensor.
    ///
    /// Panics if the tensor is not contiguous or the number of elements would
    /// change.
    pub(crate) fn with_shape(&self, shape: &[usize]) -> Tensor {
        assert!(self.is_contiguous() && Some(self.len()) == checked_len(shape));
        Tensor {
            shape: shape.into(),
            strides: contiguous_strides(shape),
            ..self.clone()
        }
    }

    /// Return the strides to use when broadcasting this tensor to `shape`.
    pub(crate) fn broadcast_strides(&self, shape: &[usize]) -> Result<DimVec, GpuError> {
        const ERROR: GpuError = GpuError::InvalidArgument("shapes can't be broadcast");
        if checked_len(shape).is_none() {
            return Err(GpuError::Unsupported("tensor is too large"));
        }
        let n_pad = shape.len().checked_sub(self.ndim()).ok_or(ERROR)?;
        let mut strides = DimVec::from_iter(std::iter::repeat_n(0, n_pad));
        for (dim, &size) in self.shape.iter().enumerate() {
            strides.push(if size == shape[n_pad + dim] {
                self.strides[dim]
            } else if size == 1 {
                0
            } else {
                return Err(ERROR);
            });
        }
        Ok(strides)
    }

    /// Return true if two tensors use the same buffer. Their elements may not overlap.
    pub fn shares_buffer(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.buffer, &other.buffer)
    }

    /// Return true if two tensors contain the same elements of a buffer, in the same order.
    ///
    /// Their shapes can be different. This returns false if either is not contiguous.
    pub(crate) fn has_same_data(&self, other: &Tensor) -> bool {
        self.shares_buffer(other)
            && self.offset == other.offset
            && self.len() == other.len()
            && self.is_contiguous()
            && other.is_contiguous()
    }

    pub(crate) fn buffer(&self) -> &Arc<dyn Buffer> {
        &self.buffer
    }

    /// Return the operations which write to this tensor, if they have not completed.
    pub(crate) fn pending_batch(&self) -> Option<&Batch> {
        self.batch.as_ref().filter(|batch| !batch.is_complete())
    }

    /// Return the tensor's buffer, starting from the first element.
    pub(crate) fn data(&self) -> BufferSlice<'_> {
        BufferSlice {
            buffer: self.buffer.as_ref(),
            byte_offset: self.offset * self.dtype.size(),
            byte_len: self.extent() * self.dtype.size(),
        }
    }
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
