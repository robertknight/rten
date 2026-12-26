//! Compiles and runs programs.

use std::ffi::{CStr, CString, c_void};
use std::fmt;
use std::path::Path;
use std::ptr;

use crate::Error;
use crate::e5rt::{Api, BUFFER_TYPE_CPU, DEVICE_ANE, Obj, call};
use crate::mil::Var;

const FUNCTION_NAME: &CStr = c"main";

/// Return true if programs can be compiled and run on this system.
pub fn is_available() -> bool {
    Api::get().is_ok()
}

/// An object which is released when dropped.
struct Handle {
    obj: Obj,
    release: unsafe extern "C" fn(*mut Obj) -> i64,
}

impl Handle {
    /// Create an object by calling a function which stores it in the pointer that it is
    /// given.
    ///
    /// # Safety
    ///
    /// `release` must be the function which releases this type of object.
    unsafe fn new(
        release: unsafe extern "C" fn(*mut Obj) -> i64,
        create: impl FnOnce(*mut Obj) -> Result<(), Error>,
    ) -> Result<Handle, Error> {
        let mut obj = ptr::null_mut();
        create(&mut obj)?;
        if obj.is_null() {
            return Err(Error("object was not created".to_string()));
        }
        Ok(Handle { obj, release })
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // Safety: `obj` is valid and `release` is the function for this type of object.
        unsafe {
            (self.release)(&mut self.obj);
        }
    }
}

/// An input or output of a program, and the buffer which contains its value.
struct Port {
    data: *mut u16,
    len: usize,
    _port: Handle,
    _buffer: Handle,
}

/// A program which has been compiled for the ANE.
pub struct Program {
    // Fields are dropped in order, so each comes before those that it uses.
    stream: Handle,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
    _operation: Handle,
    _options: Handle,
    _function: Handle,
    _library: Handle,
    api: &'static Api,
}

// Safety: The objects aren't associated with a specific thread. This doesn't implement
// `Sync`, so they are only used by one thread at a time.
unsafe impl Send for Program {}

impl fmt::Debug for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Program")
            .field("n_inputs", &self.inputs.len())
            .field("n_outputs", &self.outputs.len())
            .finish_non_exhaustive()
    }
}

impl Program {
    /// Compile the program in the file at `path`.
    ///
    /// `inputs` and `outputs` are the program's inputs and outputs. The compiled program
    /// is stored in `cache_dir`, which must not be modified until this is dropped.
    ///
    /// Fails if the ANE doesn't support all of the program's operations.
    pub fn compile(
        path: &Path,
        cache_dir: &Path,
        inputs: &[Var],
        outputs: &[Var],
    ) -> Result<Program, Error> {
        let api = Api::get()?;
        let library = compile_library(api, path, cache_dir)?;

        // Safety: All objects are valid and have the expected types.
        unsafe {
            let function = Handle::new(api.e5rt_program_function_release, |out| {
                call!(
                    api,
                    e5rt_program_library_retain_program_function(
                        library.obj,
                        FUNCTION_NAME.as_ptr(),
                        out
                    )
                )
            })?;
            let options = Handle::new(
                api.e5rt_precompiled_compute_op_create_options_release,
                |out| {
                    call!(
                        api,
                        e5rt_precompiled_compute_op_create_options_create_with_program_function(
                            out,
                            function.obj
                        )
                    )
                },
            )?;
            call!(
                api,
                e5rt_precompiled_compute_op_create_options_set_operation_name(
                    options.obj,
                    FUNCTION_NAME.as_ptr()
                )
            )?;
            call!(
                api,
                e5rt_precompiled_compute_op_create_options_set_allocate_intermediate_buffers(
                    options.obj,
                    1
                )
            )?;
            let operation = Handle::new(api.e5rt_execution_stream_operation_release, |out| {
                call!(
                    api,
                    e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options(
                        out,
                        options.obj
                    )
                )
            })?;

            let inputs = inputs
                .iter()
                .map(|var| create_port(api, &operation, var, true))
                .collect::<Result<Vec<_>, _>>()?;
            let outputs = outputs
                .iter()
                .map(|var| create_port(api, &operation, var, false))
                .collect::<Result<Vec<_>, _>>()?;

            let stream = Handle::new(api.e5rt_execution_stream_release, |out| {
                call!(api, e5rt_execution_stream_create(out))
            })?;
            call!(
                api,
                e5rt_execution_stream_encode_operation(stream.obj, operation.obj)
            )?;

            Ok(Program {
                stream,
                inputs,
                outputs,
                _operation: operation,
                _options: options,
                _function: function,
                _library: library,
                api,
            })
        }
    }

    /// Return the elements of an input, as half precision floats.
    pub fn input_mut(&mut self, index: usize) -> &mut [u16] {
        let port = &self.inputs[index];
        // Safety: The buffer has at least `len` initialized elements. It isn't used by the
        // ANE, because `run` waits for it to finish.
        unsafe { std::slice::from_raw_parts_mut(port.data, port.len) }
    }

    /// Return the elements of an output, as half precision floats.
    pub fn output(&self, index: usize) -> &[u16] {
        let port = &self.outputs[index];
        // Safety: As for `input_mut`.
        unsafe { std::slice::from_raw_parts(port.data, port.len) }
    }

    /// Run the program and wait for it to finish.
    pub fn run(&mut self) -> Result<(), Error> {
        // Safety: The program has been encoded in the stream, and memory is bound to all
        // of its inputs and outputs.
        unsafe {
            call!(
                self.api,
                e5rt_execution_stream_execute_sync(self.stream.obj)
            )
        }
    }
}

fn compile_library(api: &Api, path: &Path, cache_dir: &Path) -> Result<Handle, Error> {
    let c_path = |path: &Path| {
        CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|_| Error("path contains a null byte".to_string()))
    };
    let (path, cache_dir) = (c_path(path)?, c_path(cache_dir)?);

    // Safety: All objects and strings are valid and have the expected types.
    unsafe {
        let config = Handle::new(api.e5rt_e5_compiler_config_options_release, |out| {
            call!(api, e5rt_e5_compiler_config_options_create(out))
        })?;
        call!(
            api,
            e5rt_e5_compiler_config_options_set_cache_bundle_location(
                config.obj,
                cache_dir.as_ptr()
            )
        )?;
        let compiler = Handle::new(api.e5rt_e5_compiler_release, |out| {
            call!(api, e5rt_e5_compiler_create_with_config(out, config.obj))
        })?;
        let options = Handle::new(api.e5rt_e5_compiler_options_release, |out| {
            call!(api, e5rt_e5_compiler_options_create(out))
        })?;
        call!(
            api,
            e5rt_e5_compiler_options_set_compute_device_types_mask(options.obj, DEVICE_ANE)
        )?;
        call!(
            api,
            e5rt_e5_compiler_options_set_segmenter(options.obj, c"graph".as_ptr())
        )?;
        Handle::new(api.e5rt_program_library_release, |out| {
            call!(
                api,
                e5rt_e5_compiler_compile(compiler.obj, path.as_ptr(), options.obj, out)
            )
        })
    }
}

/// Allocate memory for an input or output of an operation.
///
/// # Safety
///
/// `operation` must be an operation.
unsafe fn create_port(
    api: &Api,
    operation: &Handle,
    var: &Var,
    is_input: bool,
) -> Result<Port, Error> {
    let name = CString::new(var.name()).expect("names shouldn't contain null bytes");

    // Safety: All objects are valid and have the expected types.
    unsafe {
        let port = Handle::new(api.e5rt_io_port_release, |out| {
            if is_input {
                call!(
                    api,
                    e5rt_execution_stream_operation_retain_input_port(
                        operation.obj,
                        name.as_ptr(),
                        out
                    )
                )
            } else {
                call!(
                    api,
                    e5rt_execution_stream_operation_retain_output_port(
                        operation.obj,
                        name.as_ptr(),
                        out
                    )
                )
            }
        })?;

        // Check that the ANE uses the amount of memory that we expect.
        let desc = Handle::new(api.e5rt_tensor_desc_release, |out| {
            call!(api, e5rt_io_port_retain_tensor_desc(port.obj, out))
        })?;
        let mut size = 0;
        call!(api, e5rt_tensor_desc_get_size(desc.obj, &mut size))?;
        if size != var.len() * size_of::<u16>() {
            return Err(Error(format!(
                "size of {} is {size} bytes, but its shape is {:?}",
                var.name(),
                var.shape()
            )));
        }

        let alloc_size = size.next_multiple_of(64) as u64;
        let buffer = Handle::new(api.e5rt_buffer_object_release, |out| {
            call!(
                api,
                e5rt_buffer_object_alloc(out, alloc_size, BUFFER_TYPE_CPU)
            )
        })?;
        let mut data: *mut c_void = ptr::null_mut();
        call!(api, e5rt_buffer_object_get_data_ptr(buffer.obj, &mut data))?;
        if data.is_null() {
            return Err(Error("buffer is not accessible".to_string()));
        }
        ptr::write_bytes(data.cast::<u8>(), 0, size);
        call!(api, e5rt_io_port_bind_buffer_object(port.obj, buffer.obj))?;

        Ok(Port {
            data: data.cast(),
            len: var.len(),
            _port: port,
            _buffer: buffer,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::Program;
    use crate::mil::{Builder, bool_arg};
    use crate::weights::{WeightsLayout, WeightsWriter};
    use rten_base::f16::{f16_to_f32, f32_to_f16};

    /// A directory which is deleted when dropped.
    struct TestDir(PathBuf);

    impl TestDir {
        fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("rten-ane-test-{}-{name}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn test_program() {
        let dir = TestDir::new("program");
        let mut weights =
            WeightsWriter::new(fs::File::create(dir.0.join("weights.bin")).unwrap(), 2).unwrap();
        weights.add(&[5.; 3]).unwrap();
        weights.add(&[1., 0., 2., 0., -1., 0.]).unwrap();
        weights.finish().unwrap();
        let mut layout = WeightsLayout::new();
        layout.add(3);
        let offset = layout.add(6);

        let mut builder = Builder::new();
        let x = builder.input(&[2, 3]);
        let y = builder.weight(offset, &[2, 3]);
        let product = builder.op(
            "matmul",
            &[2, 2],
            &[
                ("transpose_x", &bool_arg(false)),
                ("transpose_y", &bool_arg(true)),
                ("x", x.name()),
                ("y", y.name()),
            ],
        );
        let relu = builder.op("relu", &[2, 2], &[("x", product.name())]);
        let outputs = [product, relu];
        let path = dir.0.join("model.mil");
        fs::write(&path, builder.build(&outputs)).unwrap();
        let mut program = Program::compile(&path, &dir.0.join("cache"), &[x], &outputs).unwrap();

        // Run more than once to check that inputs can be changed.
        for scale in [1., -2.] {
            let x = [1., 2., 3., 4., 5., 6.].map(|x| x * scale);
            f32_to_f16(&x, program.input_mut(0));
            program.run().unwrap();
            let outputs = [0, 1].map(|index| {
                let mut output = [0.; 4];
                f16_to_f32(program.output(index), &mut output);
                output
            });
            let expected = [7., -2., 16., -5.].map(|x| x * scale);
            assert_eq!(outputs, [expected, expected.map(|x| x.max(0.))]);
        }
    }

    #[test]
    fn test_compile_error() {
        let dir = TestDir::new("compile_error");
        let mut builder = Builder::new();
        let x = builder.input(&[2, 3]);
        let y = builder.op("not_an_op", &[2, 3], &[("x", x.name())]);
        let path = dir.0.join("model.mil");
        fs::write(&path, builder.build(std::slice::from_ref(&y))).unwrap();
        let err = Program::compile(&path, &dir.0.join("cache"), &[x], &[y]).unwrap_err();
        assert!(err.0.contains("not_an_op"), "unexpected error: {err}");
    }
}
