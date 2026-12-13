//! Functions for reading system info on macOS.

/// Error code returned by `sysctlbyname`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SysctlError(i32);

/// Read system info on macOS via the `sysctlbyname` API.
///
/// See the output of `sysctl -a` on the command line for available settings.
///
/// See also [Apple's documentation](https://developer.apple.com/documentation/kernel/1387446-sysctlbyname).
pub fn sysctl_int(name: &std::ffi::CStr) -> Result<i64, SysctlError> {
    use std::os::raw::{c_char, c_int, c_void};

    #[link(name = "c")]
    unsafe extern "C" {
        /// See https://developer.apple.com/documentation/kernel/1387446-sysctlbyname.
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> c_int;
    }

    // Use i64 for the return type per example in Apple's docs.
    let mut result = 0i64;
    let mut size = std::mem::size_of::<i64>();

    let sysctl_ret = unsafe {
        sysctlbyname(
            name.as_ptr(),
            &mut result as *mut i64 as *mut c_void,
            &mut size,
            std::ptr::null(),
            0,
        )
    };

    if sysctl_ret != 0 {
        return Err(SysctlError(sysctl_ret));
    }
    Ok(result)
}

/// Read a system configuration integer value and interpret it as a boolean.
pub fn sysctl_bool(name: &std::ffi::CStr) -> Result<bool, SysctlError> {
    sysctl_int(name).map(|val| val == 1)
}
