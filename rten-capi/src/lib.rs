//! C API for the [RTen](https://github.com/robertknight/rten) machine
//! learning runtime.
//!
//! The C header `include/rten.h` is generated from this crate by cbindgen.

// Safety requirements are covered by the conventions in the header preamble.
#![allow(clippy::missing_safety_doc)]

use std::ffi::{CStr, c_char};
use std::sync::{Arc, OnceLock};

use rten::{DataType, ThreadPool, ValueType};

mod error;
mod ffi;
mod model;
mod value;

pub use error::{RtenError, RtenStatus, rten_error_free, rten_error_message, rten_error_status};
pub use model::{
    RtenDim, RtenModel, RtenModelOptions, RtenRunOptions, rten_model_free, rten_model_input_count,
    rten_model_input_name, rten_model_load_buffer, rten_model_load_file, rten_model_load_mmap,
    rten_model_node_dtype, rten_model_node_shape, rten_model_options_free, rten_model_options_new,
    rten_model_options_set_optimize, rten_model_options_set_prepack_weights,
    rten_model_output_count, rten_model_output_name, rten_model_run, rten_run_options_free,
    rten_run_options_new,
};
pub use value::{
    RtenValue, RtenValueKind, rten_value_data, rten_value_dtype, rten_value_free, rten_value_kind,
    rten_value_len, rten_value_ndim, rten_value_new_borrowed, rten_value_new_copy,
    rten_value_shape,
};

/// Element type of a tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub enum RtenDataType {
    /// Not a tensor, or an element type not supported by the C API.
    Undefined = 0,
    Float32 = 1,
    Int32 = 2,
    Int8 = 3,
    Uint8 = 4,
}

/// An RtenDataType enum value. This type is used when this enum is passed as
/// an argument.
pub type RtenDataTypeOrUnknown = i32;

/// Tensor element types supported by the C API.
///
/// This is [`RtenDataType`] without `Undefined`, so that code can match
/// exhaustively on it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ElementType {
    Float32,
    Int32,
    Int8,
    UInt8,
}

impl ElementType {
    const ALL: [Self; 4] = [Self::Float32, Self::Int32, Self::Int8, Self::UInt8];

    /// Convert an `RtenDataType` value passed to the API to an element type.
    fn from_c(dtype: RtenDataTypeOrUnknown) -> Option<Self> {
        Self::ALL.into_iter().find(|ty| ty.to_c() as i32 == dtype)
    }

    fn to_c(self) -> RtenDataType {
        match self {
            Self::Float32 => RtenDataType::Float32,
            Self::Int32 => RtenDataType::Int32,
            Self::Int8 => RtenDataType::Int8,
            Self::UInt8 => RtenDataType::Uint8,
        }
    }

    /// Return the element type of a tensor value type, or `None` for other
    /// value types or element types not supported by the C API.
    fn from_value_type(value_type: ValueType) -> Option<Self> {
        match value_type {
            ValueType::Tensor(DataType::Float) => Some(Self::Float32),
            ValueType::Tensor(DataType::Int32) => Some(Self::Int32),
            ValueType::Tensor(DataType::Int8) => Some(Self::Int8),
            ValueType::Tensor(DataType::UInt8) => Some(Self::UInt8),
            _ => None,
        }
    }

    fn to_rten(self) -> DataType {
        match self {
            Self::Float32 => DataType::Float,
            Self::Int32 => DataType::Int32,
            Self::Int8 => DataType::Int8,
            Self::UInt8 => DataType::UInt8,
        }
    }

    /// Return the size of an element in bytes. This is also its alignment.
    fn size(self) -> usize {
        self.to_rten().size() as usize
    }
}

/// Return the version of the rten C API library, e.g. "1.2.3". Static
/// string.
#[unsafe(no_mangle)]
pub extern "C" fn rten_version() -> &'static c_char {
    const VERSION: &CStr =
        match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
            Ok(version) => version,
            Err(_) => panic!("version contains NUL"),
        };
    ffi::c_str_ref(VERSION)
}

/// Thread pool used for model runs.
///
/// This is initialized by [`rten_set_num_threads`], or on the first model
/// run. `None` means use rten's default global thread pool.
static THREAD_POOL: OnceLock<Option<Arc<ThreadPool>>> = OnceLock::new();

/// Return the thread pool to use for a model run, or `None` to use rten's
/// global thread pool.
fn run_thread_pool() -> Option<Arc<ThreadPool>> {
    THREAD_POOL.get_or_init(|| None).clone()
}

/// Set the number of threads used to run models. Must be called at most once,
/// before the first model run; later calls return `RTEN_STATUS_UNSUPPORTED`.
///
/// Pass 0 to use rten's default thread pool, whose size is based on the
/// number of physical (performance) cores and can be overridden with the
/// `RTEN_NUM_THREADS` environment variable.
#[unsafe(no_mangle)]
pub extern "C" fn rten_set_num_threads(n_threads: usize) -> RtenStatus {
    if THREAD_POOL.get().is_some() {
        return RtenStatus::Unsupported;
    }
    let pool = (n_threads > 0).then(|| Arc::new(ThreadPool::with_num_threads(n_threads)));
    match THREAD_POOL.set(pool) {
        Ok(()) => RtenStatus::Ok,
        Err(_) => RtenStatus::Unsupported,
    }
}

#[cfg(test)]
mod tests;
