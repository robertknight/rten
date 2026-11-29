use std::ffi::{CString, c_char};
use std::mem::MaybeUninit;

use crate::ffi::c_str_ref;

/// Status code returned by fallible functions.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub enum RtenStatus {
    /// The operation succeeded.
    Ok = 0,

    /// An argument was invalid (e.g. NULL pointer, shape/length mismatch).
    InvalidArgument = 1,

    /// Model file could not be read or parsed.
    LoadFailed = 2,

    /// A named node was not found in the model, or its dtype or shape is
    /// unknown.
    NotFound = 3,

    /// Model execution failed (e.g. input shape/dtype mismatch, op error).
    RunFailed = 4,

    /// Operation is not supported in the current state.
    Unsupported = 5,

    /// An output buffer provided by the caller was too small.
    BufferTooSmall = 6,
}

/// Error returned by a fallible function, with a status code and message.
pub struct RtenError {
    status: RtenStatus,
    message: CString,
}

/// Error produced by the implementation of an API function.
#[derive(Debug)]
pub(crate) struct Error {
    status: RtenStatus,
    message: String,
}

impl Error {
    pub fn new(status: RtenStatus, message: impl Into<String>) -> Self {
        Error {
            status,
            message: message.into(),
        }
    }

    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::new(RtenStatus::InvalidArgument, message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(RtenStatus::NotFound, message)
    }
}

/// Run the body of a fallible API function.
///
/// Converts an error from `f` into a status code. If `err` is provided, an
/// error is also allocated and written to it.
pub(crate) fn try_call(
    err: Option<&mut MaybeUninit<Box<RtenError>>>,
    f: impl FnOnce() -> Result<(), Error>,
) -> RtenStatus {
    let error = match f() {
        Ok(()) => return RtenStatus::Ok,
        Err(error) => error,
    };
    let status = error.status;
    if let Some(err) = err {
        let message = CString::new(error.message.replace('\0', "")).expect("NULs removed");
        err.write(Box::new(RtenError { status, message }));
    }
    status
}

/// Return the error's status code.
#[unsafe(no_mangle)]
pub extern "C" fn rten_error_status(err: &RtenError) -> RtenStatus {
    err.status
}

/// Return a human-readable error message. Valid until the error is freed.
#[unsafe(no_mangle)]
pub extern "C" fn rten_error_message(err: &RtenError) -> &c_char {
    c_str_ref(&err.message)
}

/// Free an error.
#[unsafe(no_mangle)]
pub extern "C" fn rten_error_free(err: Option<Box<RtenError>>) {
    drop(err);
}
