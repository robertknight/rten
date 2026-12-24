//! Bindings to the private `e5rt` API, which is part of macOS's Espresso framework.
//!
//! Functions return zero if they succeed. Those which create an object return it via their
//! first argument. Those which release an object take a pointer to it, and set it to null.
//!
//! Most of the signatures come from the header in [ANEForge][aneforge]. Those for
//! `e5rt_get_last_error_message`, `e5rt_io_port_retain_tensor_desc` and
//! `e5rt_tensor_desc_get_size` were found by disassembling the framework.
//!
//! [aneforge]: https://github.com/sbryngelson/ANEForge

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::OnceLock;

use crate::Error;

pub type Obj = *mut c_void;

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = 0x4;

const ESPRESSO_PATH: &CStr = c"/System/Library/PrivateFrameworks/Espresso.framework/Espresso";

/// Value for `set_compute_device_types_mask` which only allows the ANE to be used.
pub const DEVICE_ANE: u64 = 0x4;

/// Type of buffer which is in the CPU's memory.
pub const BUFFER_TYPE_CPU: u32 = 0;

macro_rules! api {
    ($($name:ident($($arg:ty),*);)*) => {
        /// Functions in the Espresso framework.
        pub struct Api {
            pub e5rt_get_last_error_message: unsafe extern "C" fn() -> *const c_char,
            $(pub $name: unsafe extern "C" fn($($arg),*) -> i64,)*
        }

        impl Api {
            fn load() -> Result<Api, Error> {
                // Safety: The path is a valid C string. The framework is never unloaded.
                let handle = unsafe { dlopen(ESPRESSO_PATH.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
                if handle.is_null() {
                    return Err(Error("unable to load Espresso framework".to_string()));
                }
                let symbol = |name: &str| {
                    let c_name = CString::new(name).unwrap();
                    // Safety: `handle` and `c_name` are valid.
                    let ptr = unsafe { dlsym(handle, c_name.as_ptr()) };
                    if ptr.is_null() {
                        return Err(Error(format!("Espresso framework is missing {name}")));
                    }
                    Ok(ptr)
                };
                // Safety: The functions have the expected signatures, at least in the
                // versions of macOS that this was tested with.
                unsafe {
                    Ok(Api {
                        e5rt_get_last_error_message: std::mem::transmute::<
                            *mut c_void,
                            unsafe extern "C" fn() -> *const c_char,
                        >(symbol("e5rt_get_last_error_message")?),
                        $($name: std::mem::transmute::<
                            *mut c_void,
                            unsafe extern "C" fn($($arg),*) -> i64,
                        >(symbol(stringify!($name))?),)*
                    })
                }
            }
        }
    };
}

api! {
    e5rt_e5_compiler_config_options_create(*mut Obj);
    e5rt_e5_compiler_config_options_release(*mut Obj);
    e5rt_e5_compiler_config_options_set_cache_bundle_location(Obj, *const c_char);

    e5rt_e5_compiler_create_with_config(*mut Obj, Obj);
    e5rt_e5_compiler_release(*mut Obj);
    e5rt_e5_compiler_compile(Obj, *const c_char, Obj, *mut Obj);

    e5rt_e5_compiler_options_create(*mut Obj);
    e5rt_e5_compiler_options_release(*mut Obj);
    e5rt_e5_compiler_options_set_compute_device_types_mask(Obj, u64);
    e5rt_e5_compiler_options_set_segmenter(Obj, *const c_char);

    e5rt_program_library_release(*mut Obj);
    e5rt_program_library_retain_program_function(Obj, *const c_char, *mut Obj);
    e5rt_program_function_release(*mut Obj);

    e5rt_precompiled_compute_op_create_options_create_with_program_function(*mut Obj, Obj);
    e5rt_precompiled_compute_op_create_options_release(*mut Obj);
    e5rt_precompiled_compute_op_create_options_set_operation_name(Obj, *const c_char);
    e5rt_precompiled_compute_op_create_options_set_allocate_intermediate_buffers(Obj, c_int);

    e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options(*mut Obj, Obj);
    e5rt_execution_stream_operation_release(*mut Obj);
    e5rt_execution_stream_operation_retain_input_port(Obj, *const c_char, *mut Obj);
    e5rt_execution_stream_operation_retain_output_port(Obj, *const c_char, *mut Obj);

    e5rt_io_port_release(*mut Obj);
    e5rt_io_port_bind_buffer_object(Obj, Obj);
    e5rt_io_port_retain_tensor_desc(Obj, *mut Obj);
    e5rt_tensor_desc_get_size(Obj, *mut usize);
    e5rt_tensor_desc_release(*mut Obj);

    e5rt_buffer_object_alloc(*mut Obj, u64, u32);
    e5rt_buffer_object_release(*mut Obj);
    e5rt_buffer_object_get_data_ptr(Obj, *mut *mut c_void);

    e5rt_execution_stream_create(*mut Obj);
    e5rt_execution_stream_release(*mut Obj);
    e5rt_execution_stream_encode_operation(Obj, Obj);
    e5rt_execution_stream_execute_sync(Obj);
}

impl Api {
    /// Return the API, loading it if this is the first use.
    pub fn get() -> Result<&'static Api, Error> {
        static API: OnceLock<Result<Api, Error>> = OnceLock::new();
        API.get_or_init(Api::load).as_ref().map_err(Error::clone)
    }

    /// Convert the code returned by the last function called by this thread to a result.
    pub fn check(&self, func: &str, code: i64) -> Result<(), Error> {
        if code == 0 {
            return Ok(());
        }
        // Safety: This returns null, or a string which is valid until this thread calls
        // another function.
        let message = unsafe {
            let message = (self.e5rt_get_last_error_message)();
            if message.is_null() {
                "unknown error".into()
            } else {
                CStr::from_ptr(message).to_string_lossy()
            }
        };
        Err(Error(format!("{func} failed with code {code}: {message}")))
    }
}

/// Call a function in an [`Api`] and convert the code that it returns to a result.
macro_rules! call {
    ($api:expr, $func:ident($($arg:expr),* $(,)?)) => {
        $api.check(stringify!($func), ($api.$func)($($arg),*))
    };
}
pub(crate) use call;
