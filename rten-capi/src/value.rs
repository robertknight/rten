use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr;

use rten::{Value, ValueType, ValueView};
use rten_base::byte_cast::{FromByteArray, cast_slice, cast_uninit_mut_slice};
use rten_tensor::prelude::*;
use rten_tensor::{Tensor, TensorView};

use crate::error::{Error, RtenError, RtenStatus, try_call};
use crate::ffi::{check_not_null, required, slice_arg};
use crate::{ElementType, RtenDataType, RtenDataTypeOrUnknown};

/// Kind of value.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub enum RtenValueKind {
    /// A kind of value not supported by the C API.
    Undefined = 0,
    Tensor = 1,
    Sequence = 2,
}

/// A tensor or sequence passed to or returned from the C API.
///
/// Values are immutable once created, and may be used from several threads
/// at once.
//
// `'a` is the lifetime of caller-owned data borrowed by the value. Values
// which own their data are `RtenValue<'static>`.
pub struct RtenValue<'a> {
    inner: ValueInner<'a>,
}

enum ValueInner<'a> {
    /// A value owned by rten. Tensors are always contiguous.
    Owned(Value),

    /// A contiguous tensor whose data is owned by the caller.
    Borrowed {
        dtype: ElementType,
        shape: Vec<usize>,

        /// Bytes of `product(shape)` elements, aligned for `dtype`.
        data: &'a [u8],
    },
}

/// Dispatch on the element type of an owned tensor value. Evaluates to
/// `$none` for other kinds of value.
macro_rules! map_tensor {
    ($value:expr, $tensor:ident => $expr:expr, $none:expr) => {
        match $value {
            Value::FloatTensor($tensor) => $expr,
            Value::Int32Tensor($tensor) => $expr,
            Value::Int8Tensor($tensor) => $expr,
            Value::UInt8Tensor($tensor) => $expr,
            _ => $none,
        }
    };
}

impl RtenValue<'static> {
    fn owned(value: Value) -> Self {
        RtenValue {
            inner: ValueInner::Owned(value),
        }
    }

    /// Wrap a value returned by a model run.
    pub(crate) fn from_output(value: Value) -> Self {
        let value = match value {
            Value::FloatTensor(t) => t.into_contiguous().into_inner().into(),
            Value::Int32Tensor(t) => t.into_contiguous().into_inner().into(),
            Value::Int8Tensor(t) => t.into_contiguous().into_inner().into(),
            Value::UInt8Tensor(t) => t.into_contiguous().into_inner().into(),
            other => other,
        };
        Self::owned(value)
    }
}

impl RtenValue<'_> {
    /// Return a view of this value to pass as a model input.
    pub(crate) fn as_value_view(&self) -> ValueView<'_> {
        match &self.inner {
            ValueInner::Owned(value) => value.as_view(),
            ValueInner::Borrowed { dtype, shape, data } => match dtype {
                ElementType::Float32 => borrowed_view::<f32>(shape, data).into(),
                ElementType::Int32 => borrowed_view::<i32>(shape, data).into(),
                ElementType::Int8 => borrowed_view::<i8>(shape, data).into(),
                ElementType::UInt8 => borrowed_view::<u8>(shape, data).into(),
            },
        }
    }

    fn kind(&self) -> RtenValueKind {
        match &self.inner {
            ValueInner::Owned(value) => match value.dtype() {
                ValueType::Tensor(_) => RtenValueKind::Tensor,
                ValueType::Sequence(_) => RtenValueKind::Sequence,
                _ => RtenValueKind::Undefined,
            },
            ValueInner::Borrowed { .. } => RtenValueKind::Tensor,
        }
    }

    fn dtype(&self) -> Option<ElementType> {
        match &self.inner {
            ValueInner::Owned(value) => ElementType::from_value_type(value.dtype()),
            ValueInner::Borrowed { dtype, .. } => Some(*dtype),
        }
    }

    fn shape(&self) -> Option<&[usize]> {
        match &self.inner {
            ValueInner::Owned(value) => map_tensor!(value, t => Some(t.shape()), None),
            ValueInner::Borrowed { shape, .. } => Some(shape),
        }
    }

    fn len(&self) -> usize {
        match &self.inner {
            ValueInner::Owned(value) => map_tensor!(value, t => t.len(), 0),
            ValueInner::Borrowed { shape, .. } => shape.iter().product(),
        }
    }

    fn data(&self) -> *const c_void {
        if self.len() == 0 {
            return ptr::null();
        }
        match &self.inner {
            ValueInner::Owned(value) => {
                map_tensor!(value, t => t.data_ptr() as *const c_void, ptr::null())
            }
            ValueInner::Borrowed { data, .. } => data.as_ptr() as *const c_void,
        }
    }
}

/// Create a view of a tensor with a given shape from the bytes of its
/// elements.
///
/// Panics if `data` is not aligned for `T` or its length does not match
/// `shape`.
fn borrowed_view<'a, T: FromByteArray>(shape: &[usize], data: &'a [u8]) -> TensorView<'a, T> {
    let elems = cast_slice(data).expect("data should be aligned");
    TensorView::from_data(shape, elems)
}

/// Create a tensor by copying the bytes of its elements from `data`, which
/// need not be aligned.
///
/// Panics if the length of `data` does not match `shape`.
fn copy_tensor<T: FromByteArray>(shape: &[usize], data: &[u8]) -> Tensor<T> {
    let len = shape.iter().product();
    let mut elems = Vec::<T>::with_capacity(len);
    cast_uninit_mut_slice(&mut elems.spare_capacity_mut()[..len])
        .expect("bytes have no alignment requirement")
        .write_copy_of_slice(data);
    // Safety: The first `len` elements were initialized by the copy.
    unsafe { elems.set_len(len) };
    Tensor::from_data(shape, elems)
}

/// Validated arguments for creating a tensor.
struct TensorArgs {
    dtype: ElementType,
    shape: Vec<usize>,
    len: usize,
}

/// Validate the arguments for creating a tensor from caller-provided data.
fn check_tensor_args(
    dtype: RtenDataTypeOrUnknown,
    shape: &[usize],
    data: *const c_void,
    data_len: usize,
) -> Result<TensorArgs, Error> {
    let dtype = ElementType::from_c(dtype)
        .ok_or_else(|| Error::invalid_argument(format!("unknown dtype {dtype}")))?;
    let len = shape
        .iter()
        .try_fold(1usize, |len, &size| len.checked_mul(size))
        .ok_or_else(|| Error::invalid_argument("tensor size overflows"))?;
    let expected_len = len
        .checked_mul(dtype.size())
        .ok_or_else(|| Error::invalid_argument("tensor size overflows"))?;
    if data_len != expected_len {
        return Err(Error::invalid_argument(format!(
            "data length {data_len} does not match expected length {expected_len} for shape {shape:?}"
        )));
    }
    if len > 0 {
        check_not_null(data, "data")?;
    }
    Ok(TensorArgs {
        dtype,
        shape: shape.to_vec(),
        len,
    })
}

/// Create a tensor from a given shape and data.
///
/// `dtype` specifies the element type. `shape` is an array of dimension sizes
/// of length `ndim`. It may be NULL if `ndim` is zero. `data` is a buffer of
/// elements of length `data_len`, which must equal the product of the dimension
/// sizes in `shape` times the element size of `dtype`. `data` may be NULL if
/// the tensor is empty.
///
/// The elements in `data` are copied so input may be freed or modified after
/// the value is created.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rten_value_new_copy(
    dtype: RtenDataTypeOrUnknown,
    shape: *const usize,
    ndim: usize,
    data: *const c_void,
    data_len: usize,
    out: Option<&mut MaybeUninit<Box<RtenValue<'static>>>>,
    err: Option<&mut MaybeUninit<Box<RtenError>>>,
) -> RtenStatus {
    try_call(err, || {
        let out = required(out, "out")?;
        let shape = unsafe { slice_arg(shape, ndim, "shape")? };
        let TensorArgs { dtype, shape, .. } = check_tensor_args(dtype, shape, data, data_len)?;

        // Safety: The caller must provide `data_len` readable bytes at `data`.
        let data = unsafe { slice_arg(data as *const u8, data_len, "data")? };
        let value: Value = match dtype {
            ElementType::Float32 => copy_tensor::<f32>(&shape, data).into(),
            ElementType::Int32 => copy_tensor::<i32>(&shape, data).into(),
            ElementType::Int8 => copy_tensor::<i8>(&shape, data).into(),
            ElementType::UInt8 => copy_tensor::<u8>(&shape, data).into(),
        };
        out.write(Box::new(RtenValue::owned(value)));
        Ok(())
    })
}

/// Create a tensor from a given shape and data.
///
/// This is like `rten_value_new_copy` except that the returned value references
/// `data` instead of copying it. The caller must not free or modify `data` for
/// as long as the returned value exists. `data` must be aligned to the element
/// size of `dtype`.
///
/// Other arguments are as for `rten_value_new_copy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rten_value_new_borrowed<'a>(
    dtype: RtenDataTypeOrUnknown,
    shape: *const usize,
    ndim: usize,
    data: *const c_void,
    data_len: usize,
    out: Option<&mut MaybeUninit<Box<RtenValue<'a>>>>,
    err: Option<&mut MaybeUninit<Box<RtenError>>>,
) -> RtenStatus {
    try_call(err, || {
        let out = required(out, "out")?;
        let shape = unsafe { slice_arg(shape, ndim, "shape")? };
        let TensorArgs { dtype, shape, len } = check_tensor_args(dtype, shape, data, data_len)?;

        // Safety: The caller must keep `data_len` bytes at `data` alive and
        // unmodified for as long as the value exists.
        let data = unsafe { slice_arg(data as *const u8, data_len, "data")? };
        if len > 0 && !(data.as_ptr() as usize).is_multiple_of(dtype.size()) {
            return Err(Error::invalid_argument(format!(
                "data is not aligned to {} bytes",
                dtype.size()
            )));
        }
        let value = RtenValue {
            inner: ValueInner::Borrowed { dtype, shape, data },
        };
        out.write(Box::new(value));
        Ok(())
    })
}

/// Free a value.
#[unsafe(no_mangle)]
pub extern "C" fn rten_value_free(value: Option<Box<RtenValue<'_>>>) {
    drop(value);
}

/// Return the kind of value (tensor or sequence).
#[unsafe(no_mangle)]
pub extern "C" fn rten_value_kind(value: &RtenValue) -> RtenValueKind {
    value.kind()
}

/// Return the element type of a tensor, or `RTEN_DATA_TYPE_UNDEFINED` for
/// other kinds of value.
#[unsafe(no_mangle)]
pub extern "C" fn rten_value_dtype(value: &RtenValue) -> RtenDataType {
    value
        .dtype()
        .map_or(RtenDataType::Undefined, ElementType::to_c)
}

/// Return the number of dimensions of a tensor, or 0 for other kinds of
/// value.
#[unsafe(no_mangle)]
pub extern "C" fn rten_value_ndim(value: &RtenValue) -> usize {
    value.shape().map(|s| s.len()).unwrap_or(0)
}

/// Return a pointer to `ndim` dimension sizes of a tensor, or NULL for other
/// kinds of value. Valid until the value is freed.
#[unsafe(no_mangle)]
pub extern "C" fn rten_value_shape(value: &RtenValue) -> *const usize {
    value.shape().map(|s| s.as_ptr()).unwrap_or(ptr::null())
}

/// Return the number of elements in a tensor (product of the shape), or 0
/// for other kinds of value.
#[unsafe(no_mangle)]
pub extern "C" fn rten_value_len(value: &RtenValue) -> usize {
    value.len()
}

/// Return a pointer to the tensor's contiguous element data, or NULL for an
/// empty tensor or other kinds of value. Valid until the value is freed.
#[unsafe(no_mangle)]
pub extern "C" fn rten_value_data(value: &RtenValue) -> *const c_void {
    value.data()
}
