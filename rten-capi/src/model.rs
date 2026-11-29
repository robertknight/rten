use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_void};
use std::mem::MaybeUninit;
use std::sync::Mutex;

use rten::{Dimension, Model, ModelOptions, NodeId, NodeInfo, RunOptions, ValueOrView};

use crate::error::{Error, RtenError, RtenStatus, try_call};
use crate::ffi::{c_str_ref, required, slice_arg, slice_arg_mut, str_arg};
use crate::value::RtenValue;
use crate::{ElementType, RtenDataType, run_thread_pool};

/// Options for loading a model.
///
/// Options may be used by several concurrent model loads, but must not be
/// modified while a load is using them.
pub struct RtenModelOptions {
    opts: ModelOptions,
}

/// Options for running a model.
///
/// Options may be used by several concurrent model runs, but must not be
/// modified while a run is using them.
pub struct RtenRunOptions {
    opts: RunOptions,
}

/// A loaded model.
///
/// A model is immutable after loading. It may be run concurrently from
/// multiple threads.
pub struct RtenModel {
    model: Model,

    /// Names of model inputs, or `None` for unnamed inputs.
    input_names: Vec<Option<CString>>,

    /// Names of model outputs, or `None` for unnamed outputs.
    output_names: Vec<Option<CString>>,

    /// Interned names of symbolic dimensions, returned via [`RtenDim`].
    ///
    /// Entries are never removed, so pointers to the strings remain valid
    /// until the model is freed.
    dim_names: Mutex<HashMap<String, CString>>,
}

impl RtenModel {
    fn new(model: Model) -> Self {
        let names = |ids: &[NodeId]| {
            ids.iter()
                .map(|&id| {
                    model
                        .node_info(id)
                        .and_then(|info| info.name())
                        .and_then(|name| CString::new(name).ok())
                })
                .collect()
        };
        RtenModel {
            input_names: names(model.input_ids()),
            output_names: names(model.output_ids()),
            model,
            dim_names: Mutex::new(HashMap::new()),
        }
    }

    /// Return a NUL-terminated copy of `name` which remains valid until the
    /// model is freed.
    fn intern_dim_name(&self, name: &str) -> &c_char {
        let mut dim_names = self
            .dim_names
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let c_name = match dim_names.get(name) {
            Some(c_name) => c_name.as_ptr(),
            None => dim_names
                .entry(name.to_string())
                .or_insert(CString::new(name).unwrap_or_default())
                .as_ptr(),
        };
        // Safety: Entries are never removed from `dim_names`, and moving a
        // `CString` within the map does not move the string data, so the
        // string remains valid for as long as `self`.
        unsafe { &*c_name }
    }

    fn find_node(&self, name: &str) -> Result<NodeId, Error> {
        self.model
            .find_node(name)
            .ok_or_else(|| Error::not_found(format!("no node named \"{name}\"")))
    }

    fn find_node_info(&self, name: &str) -> Result<NodeInfo<'_>, Error> {
        let id = self.find_node(name)?;
        self.model
            .node_info(id)
            .ok_or_else(|| Error::not_found(format!("no node named \"{name}\"")))
    }
}

/// Create model options with default settings.
#[unsafe(no_mangle)]
pub extern "C" fn rten_model_options_new() -> Box<RtenModelOptions> {
    Box::new(RtenModelOptions {
        opts: ModelOptions::with_all_ops(),
    })
}

/// Free model options.
#[unsafe(no_mangle)]
pub extern "C" fn rten_model_options_free(opts: Option<Box<RtenModelOptions>>) {
    drop(opts);
}

/// Set whether graph optimizations are applied when loading a model.
#[unsafe(no_mangle)]
pub extern "C" fn rten_model_options_set_optimize(opts: &mut RtenModelOptions, enable: c_int) {
    opts.opts.enable_optimization(enable != 0);
}

/// Set whether weights are prepacked when loading a model. This can make
/// inference faster at the cost of higher memory usage.
#[unsafe(no_mangle)]
pub extern "C" fn rten_model_options_set_prepack_weights(
    opts: &mut RtenModelOptions,
    enable: c_int,
) {
    opts.opts.prepack_weights(enable != 0);
}

/// Create run options with default settings.
#[unsafe(no_mangle)]
pub extern "C" fn rten_run_options_new() -> Box<RtenRunOptions> {
    Box::new(RtenRunOptions {
        opts: RunOptions::default(),
    })
}

/// Free run options.
#[unsafe(no_mangle)]
pub extern "C" fn rten_run_options_free(opts: Option<Box<RtenRunOptions>>) {
    drop(opts);
}

/// Shared implementation of the model loading functions.
fn load_model(
    opts: Option<&RtenModelOptions>,
    out: Option<&mut MaybeUninit<Box<RtenModel>>>,
    err: Option<&mut MaybeUninit<Box<RtenError>>>,
    load: impl FnOnce(&ModelOptions) -> Result<Model, Error>,
) -> RtenStatus {
    try_call(err, || {
        let out = required(out, "out")?;
        let model = match opts {
            Some(opts) => load(&opts.opts),
            None => load(&ModelOptions::with_all_ops()),
        }?;
        out.write(Box::new(RtenModel::new(model)));
        Ok(())
    })
}

fn load_error(err: rten::LoadError) -> Error {
    Error::new(RtenStatus::LoadFailed, err.to_string())
}

/// Load an ONNX model from a file. `opts` may be NULL to use
/// defaults. External data files are resolved relative to `path`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rten_model_load_file(
    path: *const c_char,
    opts: Option<&RtenModelOptions>,
    out: Option<&mut MaybeUninit<Box<RtenModel>>>,
    err: Option<&mut MaybeUninit<Box<RtenError>>>,
) -> RtenStatus {
    load_model(opts, out, err, |opts| {
        let path = unsafe { str_arg(path, "path")? };
        opts.load_file(path).map_err(load_error)
    })
}

/// Load a model from a file using memory mapping. Faster for large models
/// since weights are not copied up-front. The file must not be modified while
/// the model exists.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rten_model_load_mmap(
    path: *const c_char,
    opts: Option<&RtenModelOptions>,
    out: Option<&mut MaybeUninit<Box<RtenModel>>>,
    err: Option<&mut MaybeUninit<Box<RtenError>>>,
) -> RtenStatus {
    load_model(opts, out, err, |opts| {
        let path = unsafe { str_arg(path, "path")? };
        // Safety: The caller must not modify the file while the model
        // exists, as documented in rten.h.
        unsafe { opts.load_mmap(path) }.map_err(load_error)
    })
}

/// Load a model from an in-memory buffer. The buffer is copied, so it may be
/// freed after this returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rten_model_load_buffer(
    data: *const c_void,
    len: usize,
    opts: Option<&RtenModelOptions>,
    out: Option<&mut MaybeUninit<Box<RtenModel>>>,
    err: Option<&mut MaybeUninit<Box<RtenError>>>,
) -> RtenStatus {
    load_model(opts, out, err, |opts| {
        let data = unsafe { slice_arg(data as *const u8, len, "data")? };
        opts.load(data.to_vec()).map_err(load_error)
    })
}

/// Free a model.
#[unsafe(no_mangle)]
pub extern "C" fn rten_model_free(model: Option<Box<RtenModel>>) {
    drop(model);
}

/// Return the number of model inputs.
#[unsafe(no_mangle)]
pub extern "C" fn rten_model_input_count(model: &RtenModel) -> usize {
    model.input_names.len()
}

/// Return the number of model outputs.
#[unsafe(no_mangle)]
pub extern "C" fn rten_model_output_count(model: &RtenModel) -> usize {
    model.output_names.len()
}

fn name_ref(names: &[Option<CString>], index: usize) -> Option<&c_char> {
    names.get(index)?.as_deref().map(c_str_ref)
}

/// Return the name of the `index`th model input, or NULL if `index` is out
/// of range or the input is unnamed. Valid until the model is freed.
#[unsafe(no_mangle)]
pub extern "C" fn rten_model_input_name(model: &RtenModel, index: usize) -> Option<&c_char> {
    name_ref(&model.input_names, index)
}

/// Return the name of the `index`th model output, or NULL if `index` is out
/// of range or the output is unnamed. Valid until the model is freed.
#[unsafe(no_mangle)]
pub extern "C" fn rten_model_output_name(model: &RtenModel, index: usize) -> Option<&c_char> {
    name_ref(&model.output_names, index)
}

/// Get the expected dtype of the value node called `name`.
///
/// Returns `RTEN_STATUS_NOT_FOUND` if there is no such node or its dtype is
/// not known.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rten_model_node_dtype(
    model: Option<&RtenModel>,
    name: *const c_char,
    out: Option<&mut MaybeUninit<RtenDataType>>,
) -> RtenStatus {
    try_call(None, || {
        let model = required(model, "model")?;
        let out = required(out, "out")?;
        let name = unsafe { str_arg(name, "name")? };
        let dtype = model
            .find_node_info(name)?
            .dtype()
            .and_then(ElementType::from_value_type)
            .ok_or_else(|| Error::not_found(format!("dtype of \"{name}\" is unknown")))?;
        out.write(dtype.to_c());
        Ok(())
    })
}

/// A dimension in a node's expected shape.
#[repr(C)]
pub struct RtenDim<'a> {
    /// Fixed size, or -1 if the size is determined at runtime.
    pub size: i64,

    /// For dynamic dims, the symbolic name (e.g. "batch_size"). NULL for
    /// fixed dims. Valid until the model is freed.
    pub name: Option<&'a c_char>,
}

/// Get the expected shape of the value node called `name`.
///
/// Writes the rank of the node via `ndim` and the dims into `dims`, which has
/// space for `capacity` dims. To query only the rank, pass NULL for `dims` and
/// zero for `capacity`.
///
/// Returns `RTEN_STATUS_BUFFER_TOO_SMALL` if `dims` is not NULL and `capacity`
/// is less than the rank. In that case `ndim` is still written. Returns
/// `RTEN_STATUS_NOT_FOUND` if there is no such node or its shape is not known.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rten_model_node_shape<'a>(
    model: Option<&'a RtenModel>,
    name: *const c_char,
    dims: *mut MaybeUninit<RtenDim<'a>>,
    capacity: usize,
    ndim: Option<&mut usize>,
) -> RtenStatus {
    try_call(None, || {
        let model = required(model, "model")?;
        let ndim = required(ndim, "ndim")?;
        let rank_query = dims.is_null() && capacity == 0;
        let dims = unsafe { slice_arg_mut(dims, capacity, "dims")? };
        let name = unsafe { str_arg(name, "name")? };
        let shape = model
            .find_node_info(name)?
            .shape()
            .ok_or_else(|| Error::not_found(format!("shape of \"{name}\" is unknown")))?;

        *ndim = shape.len();
        if rank_query {
            return Ok(());
        }
        if capacity < shape.len() {
            return Err(Error::new(
                RtenStatus::BufferTooSmall,
                format!(
                    "capacity {capacity} is less than rank {} of \"{name}\"",
                    shape.len()
                ),
            ));
        }

        for (c_dim, dim) in dims.iter_mut().zip(&shape) {
            c_dim.write(match dim {
                Dimension::Fixed(size) => RtenDim {
                    size: *size as i64,
                    name: None,
                },
                Dimension::Symbolic(sym) => RtenDim {
                    size: -1,
                    name: Some(model.intern_dim_name(sym)),
                },
            });
        }
        Ok(())
    })
}

/// Run the model.
///
/// `inputs[i]` is the value for the node called `input_names[i]`. Inputs are
/// borrowed and remain owned by the caller. The dtype and shape for inputs
/// are validated against the model's metadata.
///
/// On success, `outputs[i]` receives a newly allocated value for the node
/// called `output_names[i]`, which the caller must free with
/// `rten_value_free`. On failure, no outputs are written.
///
/// `opts` specifies per-run inference options and may be NULL to use defaults.
///
/// Returns `RTEN_STATUS_NOT_FOUND` if any name does not match a node in the
/// model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rten_model_run(
    model: Option<&RtenModel>,
    input_names: *const *const c_char,
    inputs: *const Option<&RtenValue<'_>>,
    n_inputs: usize,
    output_names: *const *const c_char,
    outputs: *mut MaybeUninit<Box<RtenValue<'static>>>,
    n_outputs: usize,
    opts: Option<&RtenRunOptions>,
    err: Option<&mut MaybeUninit<Box<RtenError>>>,
) -> RtenStatus {
    try_call(err, || {
        let model = required(model, "model")?;
        let input_names = unsafe { slice_arg(input_names, n_inputs, "input_names")? };
        let inputs = unsafe { slice_arg(inputs, n_inputs, "inputs")? };
        let output_names = unsafe { slice_arg(output_names, n_outputs, "output_names")? };
        let outputs = unsafe { slice_arg_mut(outputs, n_outputs, "outputs")? };

        let inputs = input_names
            .iter()
            .zip(inputs)
            .map(|(&name, value)| {
                let name = unsafe { str_arg(name, "input_names[i]")? };
                let value = required(*value, "inputs[i]")?;
                Ok((
                    model.find_node(name)?,
                    ValueOrView::View(value.as_value_view()),
                ))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let output_ids = output_names
            .iter()
            .map(|&name| model.find_node(unsafe { str_arg(name, "output_names[i]")? }))
            .collect::<Result<Vec<_>, Error>>()?;

        let mut opts = opts.map(|opts| opts.opts.clone()).unwrap_or_default();
        opts.thread_pool = run_thread_pool();
        let results = model
            .model
            .run(inputs, &output_ids, Some(opts))
            .map_err(|err| Error::new(RtenStatus::RunFailed, err.to_string()))?;

        for (output, result) in outputs.iter_mut().zip(results) {
            output.write(Box::new(RtenValue::from_output(result)));
        }
        Ok(())
    })
}
