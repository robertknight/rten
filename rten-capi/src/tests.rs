use std::ffi::{CStr, c_char, c_void};
use std::mem::MaybeUninit;
use std::ptr;

use rten_onnx::onnx;

use super::*;

/// Dimension of an ONNX value: a fixed size or symbolic name.
enum Dim {
    Fixed(i64),
    Symbolic(&'static str),
}

fn value_info(name: &str, dtype: onnx::DataType, shape: &[Dim]) -> onnx::ValueInfoProto {
    let dim = shape
        .iter()
        .map(|dim| match dim {
            Dim::Fixed(size) => onnx::Dimension {
                dim_value: Some(*size),
                dim_param: None,
            },
            Dim::Symbolic(name) => onnx::Dimension {
                dim_value: None,
                dim_param: Some(name.to_string()),
            },
        })
        .collect();
    let mut value = onnx::ValueInfoProto {
        name: Some(name.to_string()),
        ..Default::default()
    };
    let tensor_type = value
        .r#type
        .get_or_insert_default()
        .tensor_type
        .get_or_insert_default();
    tensor_type.elem_type = Some(dtype);
    tensor_type.shape = Some(onnx::TensorShapeProto { dim });
    value
}

/// Create an ONNX model computing `c = a + b` for float tensors of shape
/// `[batch, 3]`.
fn add_model_buffer() -> Vec<u8> {
    let shape = [Dim::Symbolic("batch"), Dim::Fixed(3)];

    let add = onnx::NodeProto {
        op_type: Some("Add".to_string()),
        input: vec!["a".to_string(), "b".to_string()],
        output: vec!["c".to_string()],
        ..Default::default()
    };

    let mut graph = onnx::GraphProto::default();
    graph.node.push(add);
    graph
        .input
        .push(value_info("a", onnx::DataType::FLOAT, &shape));
    graph
        .input
        .push(value_info("b", onnx::DataType::FLOAT, &shape));
    graph
        .output
        .push(value_info("c", onnx::DataType::FLOAT, &shape));

    let mut model = onnx::ModelProto {
        ir_version: Some(10),
        graph: Some(graph),
        ..Default::default()
    };
    model.opset_import.push(onnx::OperatorSetIdProto {
        domain: Some(String::new()),
        version: Some(18),
    });
    model.write_buf().unwrap()
}

/// An out-param slot, initialized to NULL so tests can check whether a
/// value was written to it.
struct Out<T>(MaybeUninit<Box<T>>);

impl<T> Out<T> {
    fn new() -> Self {
        Out(MaybeUninit::zeroed())
    }

    fn arg(&mut self) -> Option<&mut MaybeUninit<Box<T>>> {
        Some(&mut self.0)
    }

    fn ptr(&mut self) -> *mut MaybeUninit<Box<T>> {
        &mut self.0
    }

    /// Take the value written to the slot, if any.
    fn take(self) -> Option<Box<T>> {
        // Safety: The slot is either still NULL or holds a value written by
        // the API, and `Option<Box<T>>` represents NULL as `None`.
        unsafe { self.0.as_ptr().cast::<Option<Box<T>>>().read() }
    }
}

fn load_model(buf: &[u8]) -> Box<RtenModel> {
    let mut model = Out::new();
    let status = unsafe {
        rten_model_load_buffer(
            buf.as_ptr() as *const c_void,
            buf.len(),
            None,
            model.arg(),
            None,
        )
    };
    assert_eq!(status, RtenStatus::Ok);
    model.take().unwrap()
}

/// Return the status and message of an error written to `err`.
fn take_error(err: Out<RtenError>) -> (RtenStatus, String) {
    let err = err.take().expect("error should be set");
    let status = rten_error_status(&err);
    let message = unsafe { c_str(Some(rten_error_message(&err))) }
        .unwrap()
        .to_string();
    rten_error_free(Some(err));
    (status, message)
}

/// Convert a C string returned by the API to a `&str`.
unsafe fn c_str(s: Option<&c_char>) -> Option<&str> {
    s.map(|s| unsafe { CStr::from_ptr(s) }.to_str().unwrap())
}

/// Create a tensor using `rten_value_new_copy` or `rten_value_new_borrowed`.
///
/// Returns the status and the value or error written to the out-params.
/// When `borrow` is true, `data` must outlive the value.
unsafe fn new_value<'a>(
    borrow: bool,
    dtype: RtenDataTypeOrUnknown,
    shape: *const usize,
    ndim: usize,
    data: *const c_void,
    data_len: usize,
) -> (
    RtenStatus,
    Option<Box<RtenValue<'a>>>,
    Option<Box<RtenError>>,
) {
    let mut err = Out::new();
    if borrow {
        let mut value = Out::new();
        let status = unsafe {
            rten_value_new_borrowed(dtype, shape, ndim, data, data_len, value.arg(), err.arg())
        };
        (status, value.take(), err.take())
    } else {
        let mut value = Out::new();
        let status = unsafe {
            rten_value_new_copy(dtype, shape, ndim, data, data_len, value.arg(), err.arg())
        };
        (status, value.take(), err.take())
    }
}

fn new_f32_tensor<'a>(shape: &[usize], data: &'a [f32], borrow: bool) -> Box<RtenValue<'a>> {
    let (status, value, _) = unsafe {
        new_value(
            borrow,
            RtenDataType::Float32 as i32,
            shape.as_ptr(),
            shape.len(),
            data.as_ptr() as *const c_void,
            size_of_val(data),
        )
    };
    assert_eq!(status, RtenStatus::Ok);
    value.unwrap()
}

#[test]
fn test_load_invalid_model() {
    let buf = b"not a model";
    let mut model = Out::new();
    let mut err = Out::new();
    let status = unsafe {
        rten_model_load_buffer(
            buf.as_ptr() as *const c_void,
            buf.len(),
            None,
            model.arg(),
            err.arg(),
        )
    };
    assert_eq!(status, RtenStatus::LoadFailed);
    assert!(model.take().is_none());
    let (err_status, message) = take_error(err);
    assert_eq!(err_status, RtenStatus::LoadFailed);
    assert!(!message.is_empty());
}

#[test]
fn test_load_file_with_options() {
    let path = std::env::temp_dir().join(format!("rten-capi-test-{}.onnx", std::process::id()));
    std::fs::write(&path, add_model_buffer()).unwrap();
    let c_path = std::ffi::CString::new(path.to_str().unwrap()).unwrap();

    let mut opts = rten_model_options_new();
    rten_model_options_set_optimize(&mut opts, 0);
    rten_model_options_set_prepack_weights(&mut opts, 1);

    for load in [rten_model_load_file, rten_model_load_mmap] {
        let mut model = Out::new();
        let status = unsafe { load(c_path.as_ptr(), Some(&opts), model.arg(), None) };
        assert_eq!(status, RtenStatus::Ok);
        let model = model.take().unwrap();
        assert_eq!(rten_model_input_count(&model), 2);
        rten_model_free(Some(model));
    }

    rten_model_options_free(Some(opts));
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn test_model_inputs_and_outputs() {
    let model = load_model(&add_model_buffer());

    assert_eq!(rten_model_input_count(&model), 2);
    assert_eq!(rten_model_output_count(&model), 1);
    unsafe {
        assert_eq!(c_str(rten_model_input_name(&model, 0)), Some("a"));
        assert_eq!(c_str(rten_model_input_name(&model, 1)), Some("b"));
        assert_eq!(c_str(rten_model_output_name(&model, 0)), Some("c"));
    }

    // Index out of range.
    assert!(rten_model_input_name(&model, 2).is_none());
    assert!(rten_model_output_name(&model, 1).is_none());
}

#[test]
fn test_model_node_dtype() {
    let model = load_model(&add_model_buffer());

    let mut dtype = MaybeUninit::uninit();
    let status = unsafe { rten_model_node_dtype(Some(&model), c"a".as_ptr(), Some(&mut dtype)) };
    assert_eq!(status, RtenStatus::Ok);
    assert_eq!(unsafe { dtype.assume_init() }, RtenDataType::Float32);

    let status =
        unsafe { rten_model_node_dtype(Some(&model), c"missing".as_ptr(), Some(&mut dtype)) };
    assert_eq!(status, RtenStatus::NotFound);
}

/// Call `rten_model_node_shape` for `name` with a buffer of `capacity` dims,
/// or a NULL buffer if `capacity` is `None`.
///
/// Returns the status, the number of dims reported and the contents of the
/// buffer.
fn node_shape<'a>(
    model: &'a RtenModel,
    name: &CStr,
    capacity: Option<usize>,
) -> (RtenStatus, usize, Vec<RtenDim<'a>>) {
    let mut dims: Vec<MaybeUninit<RtenDim>> = (0..capacity.unwrap_or(0))
        .map(|_| {
            MaybeUninit::new(RtenDim {
                size: 0,
                name: None,
            })
        })
        .collect();
    let mut ndim = 0;
    let status = unsafe {
        rten_model_node_shape(
            Some(model),
            name.as_ptr(),
            if capacity.is_some() {
                dims.as_mut_ptr()
            } else {
                ptr::null_mut()
            },
            capacity.unwrap_or(0),
            Some(&mut ndim),
        )
    };
    // Safety: All dims were initialized above.
    let dims = dims
        .into_iter()
        .map(|d| unsafe { d.assume_init() })
        .collect();
    (status, ndim, dims)
}

#[test]
fn test_model_node_shape() {
    let model = load_model(&add_model_buffer());

    // Query rank without a buffer.
    let (status, ndim, _) = node_shape(&model, c"a", None);
    assert_eq!(status, RtenStatus::Ok);
    assert_eq!(ndim, 2);

    // Buffers with space for exactly the rank, and more.
    for capacity in [2, 3] {
        let (status, ndim, dims) = node_shape(&model, c"a", Some(capacity));
        assert_eq!(status, RtenStatus::Ok);
        assert_eq!(ndim, 2);
        assert_eq!(dims[0].size, -1);
        assert_eq!(unsafe { c_str(dims[0].name) }, Some("batch"));
        assert_eq!(dims[1].size, 3);
        assert!(dims[1].name.is_none());
    }

    // Buffers smaller than the rank, including an empty non-NULL buffer.
    // Nothing is written to the buffer, but the rank is reported.
    for capacity in [0, 1] {
        let (status, ndim, dims) = node_shape(&model, c"a", Some(capacity));
        assert_eq!(status, RtenStatus::BufferTooSmall);
        assert_eq!(ndim, 2);
        assert!(dims.iter().all(|d| d.size == 0));
    }

    // NULL buffer with non-zero capacity.
    let mut ndim = 0;
    let status = unsafe {
        rten_model_node_shape(
            Some(&model),
            c"a".as_ptr(),
            ptr::null_mut(),
            2,
            Some(&mut ndim),
        )
    };
    assert_eq!(status, RtenStatus::InvalidArgument);

    let (status, _, _) = node_shape(&model, c"missing", None);
    assert_eq!(status, RtenStatus::NotFound);
}

#[test]
fn test_run() {
    let model = load_model(&add_model_buffer());

    let shape = [2, 3];
    let a_data = [1., 2., 3., 4., 5., 6.];
    let b_data = [10., 20., 30., 40., 50., 60.];

    let run_opts = rten_run_options_new();

    // Run once with copied inputs and default options, and once with
    // borrowed inputs and explicit options.
    for borrow in [false, true] {
        let a = new_f32_tensor(&shape, &a_data, borrow);
        let b = new_f32_tensor(&shape, &b_data, borrow);

        let input_names = [c"a".as_ptr(), c"b".as_ptr()];
        let inputs = [Some(&*a), Some(&*b)];
        let output_names = [c"c".as_ptr()];
        let mut output = Out::new();
        let status = unsafe {
            rten_model_run(
                Some(&model),
                input_names.as_ptr(),
                inputs.as_ptr(),
                2,
                output_names.as_ptr(),
                output.ptr(),
                1,
                borrow.then_some(&*run_opts),
                None,
            )
        };
        assert_eq!(status, RtenStatus::Ok);
        let output = output.take().unwrap();

        assert_eq!(rten_value_kind(&output), RtenValueKind::Tensor);
        assert_eq!(rten_value_dtype(&output), RtenDataType::Float32);
        assert_eq!(rten_value_ndim(&output), 2);
        assert_eq!(rten_value_len(&output), 6);
        unsafe {
            let out_shape = std::slice::from_raw_parts(rten_value_shape(&output), 2);
            assert_eq!(out_shape, [2, 3]);
            let data = std::slice::from_raw_parts(rten_value_data(&output) as *const f32, 6);
            assert_eq!(data, [11., 22., 33., 44., 55., 66.]);
        }

        rten_value_free(Some(output));
        rten_value_free(Some(a));
        rten_value_free(Some(b));
    }

    rten_run_options_free(Some(run_opts));
}

#[test]
fn test_run_errors() {
    let model = load_model(&add_model_buffer());

    let a = new_f32_tensor(&[2, 3], &[0.; 6], false);
    let wrong_shape = new_f32_tensor(&[2, 4], &[0.; 8], false);
    let (a, wrong_shape) = (&*a, &*wrong_shape);

    struct Case<'a> {
        input_names: [&'static CStr; 2],
        inputs: [Option<&'a RtenValue<'a>>; 2],
        output_name: &'static CStr,
        expected_status: RtenStatus,
    }

    let cases = [
        // Unknown input name.
        Case {
            input_names: [c"a", c"missing"],
            inputs: [Some(a), Some(a)],
            output_name: c"c",
            expected_status: RtenStatus::NotFound,
        },
        // Unknown output name.
        Case {
            input_names: [c"a", c"b"],
            inputs: [Some(a), Some(a)],
            output_name: c"missing",
            expected_status: RtenStatus::NotFound,
        },
        // Input shape does not match model.
        Case {
            input_names: [c"a", c"b"],
            inputs: [Some(a), Some(wrong_shape)],
            output_name: c"c",
            expected_status: RtenStatus::RunFailed,
        },
        // Null input value.
        Case {
            input_names: [c"a", c"b"],
            inputs: [Some(a), None],
            output_name: c"c",
            expected_status: RtenStatus::InvalidArgument,
        },
    ];

    for (i, case) in cases.into_iter().enumerate() {
        let input_names = case.input_names.map(|name| name.as_ptr());
        let output_names = [case.output_name.as_ptr()];
        let mut output = Out::new();
        let mut err = Out::new();
        let status = unsafe {
            rten_model_run(
                Some(&model),
                input_names.as_ptr(),
                case.inputs.as_ptr(),
                2,
                output_names.as_ptr(),
                output.ptr(),
                1,
                None,
                err.arg(),
            )
        };
        assert_eq!(status, case.expected_status, "case {i}");
        assert!(output.take().is_none(), "case {i}");
        let (err_status, _message) = take_error(err);
        assert_eq!(err_status, case.expected_status);
    }
}

#[test]
fn test_value_new_errors() {
    let data = [0f32; 7];
    let data_ptr = data.as_ptr() as *const c_void;

    #[derive(Debug)]
    struct Case {
        dtype: RtenDataTypeOrUnknown,
        shape: &'static [usize],
        data: *const c_void,
        data_len: usize,
    }

    let cases = [
        // Unknown dtype.
        Case {
            dtype: 42,
            shape: &[2],
            data: data_ptr,
            data_len: 8,
        },
        // Undefined dtype.
        Case {
            dtype: RtenDataType::Undefined as i32,
            shape: &[2],
            data: data_ptr,
            data_len: 8,
        },
        // Data length does not match shape.
        Case {
            dtype: RtenDataType::Float32 as i32,
            shape: &[2, 3],
            data: data_ptr,
            data_len: 20,
        },
        // Null data with non-zero length.
        Case {
            dtype: RtenDataType::Float32 as i32,
            shape: &[2],
            data: ptr::null(),
            data_len: 8,
        },
        // Size overflows.
        Case {
            dtype: RtenDataType::Float32 as i32,
            shape: &[usize::MAX, 2],
            data: data_ptr,
            data_len: 8,
        },
    ];

    for case in cases {
        for borrow in [false, true] {
            let (status, value, err) = unsafe {
                new_value(
                    borrow,
                    case.dtype,
                    case.shape.as_ptr(),
                    case.shape.len(),
                    case.data,
                    case.data_len,
                )
            };
            assert_eq!(status, RtenStatus::InvalidArgument, "{:?}", case);
            assert!(value.is_none());
            assert!(err.is_some());
        }
    }
}

#[test]
fn test_value_borrowed_requires_alignment() {
    // Write `[1.5, -2.0]` one byte past the start of an aligned buffer.
    let mut data = [0f32; 3];
    let bytes: &mut [u8] = rten_base::byte_cast::cast_mut_slice(&mut data).unwrap();
    bytes[1..5].copy_from_slice(&1.5f32.to_ne_bytes());
    bytes[5..9].copy_from_slice(&(-2.0f32).to_ne_bytes());
    let misaligned = unsafe { (data.as_ptr() as *const u8).add(1) } as *const c_void;
    let shape = [2];

    let (status, value, _) = unsafe {
        new_value(
            true,
            RtenDataType::Float32 as i32,
            shape.as_ptr(),
            1,
            misaligned,
            8,
        )
    };
    assert_eq!(status, RtenStatus::InvalidArgument);
    assert!(value.is_none());

    // Copying does not require aligned data.
    let (status, value, _) = unsafe {
        new_value(
            false,
            RtenDataType::Float32 as i32,
            shape.as_ptr(),
            1,
            misaligned,
            8,
        )
    };
    assert_eq!(status, RtenStatus::Ok);
    let value = value.unwrap();
    let elems = unsafe { std::slice::from_raw_parts(rten_value_data(&value) as *const f32, 2) };
    assert_eq!(elems, [1.5, -2.0]);
}

#[test]
fn test_value_scalar_and_empty() {
    // Scalar with null shape.
    let scalar = 5i32;
    let (status, value, _) = unsafe {
        new_value(
            false,
            RtenDataType::Int32 as i32,
            ptr::null(),
            0,
            &scalar as *const i32 as *const c_void,
            4,
        )
    };
    assert_eq!(status, RtenStatus::Ok);
    let value = value.unwrap();
    assert_eq!(rten_value_ndim(&value), 0);
    assert_eq!(rten_value_len(&value), 1);
    assert_eq!(unsafe { *(rten_value_data(&value) as *const i32) }, 5);

    // Empty tensors with null data.
    let shape = [0, 4];
    for dtype in [RtenDataType::Float32, RtenDataType::Uint8] {
        for borrow in [false, true] {
            let (status, value, _) =
                unsafe { new_value(borrow, dtype as i32, shape.as_ptr(), 2, ptr::null(), 0) };
            assert_eq!(status, RtenStatus::Ok, "{dtype:?}");
            let value = value.unwrap();
            assert_eq!(rten_value_len(&value), 0);
            assert!(rten_value_data(&value).is_null());
        }
    }
}
