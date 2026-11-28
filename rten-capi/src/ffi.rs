//! Helpers for handling pointer arguments of API functions.

use std::ffi::{CStr, c_char};
use std::mem::MaybeUninit;

use crate::error::Error;

/// Return a reference to the first character of a C string.
///
/// API functions return strings as `&c_char` rather than `*const c_char`, so
/// that the signature ties the string's lifetime to the object that owns it.
pub fn c_str_ref(s: &CStr) -> &c_char {
    // Safety: `as_ptr` returns a non-null pointer to the first character,
    // which is valid for as long as `s`.
    unsafe { &*s.as_ptr() }
}

/// Return an error if `ptr` is null.
pub fn check_not_null<T>(ptr: *const T, name: &str) -> Result<(), Error> {
    if ptr.is_null() {
        Err(Error::invalid_argument(format!("`{name}` is NULL")))
    } else {
        Ok(())
    }
}

/// Return the value of an optional argument, or an error if it is NULL.
pub fn required<T>(arg: Option<T>, name: &str) -> Result<T, Error> {
    arg.ok_or_else(|| Error::invalid_argument(format!("`{name}` is NULL")))
}

/// Convert a NUL-terminated C string argument to a `&str`.
pub unsafe fn str_arg<'a>(s: *const c_char, name: &str) -> Result<&'a str, Error> {
    check_not_null(s, name)?;
    unsafe { CStr::from_ptr(s) }
        .to_str()
        .map_err(|_| Error::invalid_argument(format!("`{name}` is not valid UTF-8")))
}

/// Create a slice from a C pointer and length, allowing a null pointer if
/// `len` is zero.
pub unsafe fn slice_arg<'a, T>(ptr: *const T, len: usize, name: &str) -> Result<&'a [T], Error> {
    if len == 0 {
        return Ok(&[]);
    }
    check_not_null(ptr, name)?;
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// Create a slice of possibly uninitialized elements from a C pointer and
/// length, allowing a null pointer if `len` is zero.
pub unsafe fn slice_arg_mut<'a, T>(
    ptr: *mut MaybeUninit<T>,
    len: usize,
    name: &str,
) -> Result<&'a mut [MaybeUninit<T>], Error> {
    if len == 0 {
        return Ok(&mut []);
    }
    check_not_null(ptr, name)?;
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}
