//! Load a model from a .rten model file.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rten_base::byte_cast::{FromByteArray, cast_slice};
use rten_base::num::{AsUsize, LeBytes};
use rten_model_file::header::{Header, HeaderError};
use rten_model_file::schema as sg;
use rten_model_file::schema::root_as_model;
use rten_tensor::ArcTensor;

use super::load_error::{LoadError, LoadErrorImpl, check_dim_sizes, load_error};
use super::metadata::{MetadataField, ModelMetadata};
use super::{Model, ModelOptions, OptimizeMode};
use crate::constant_storage::{ArcSlice, ArcTensorView, ConstantStorage};
use crate::graph::{CaptureEnv, ConstantNodeData, Dimension, Graph, NodeId};
use crate::op_registry::rten_registry::{OpLoadContext, convert_dtype};
use crate::op_registry::{OpRegistry, ReadOpError};
use crate::optimize::GraphOptimizer;
use crate::value::ValueType;
use crate::weight_cache::WeightCache;

/// Load a model from the content of a .rten model file.
///
/// `path` is the location of the file, if it wasn't loaded from memory.
pub fn load(
    storage: Arc<ConstantStorage>,
    path: Option<&Path>,
    options: &ModelOptions,
) -> Result<Model, LoadError> {
    let registry = &options.registry;

    let file_data = storage.data();
    let header = match Header::from_buf(file_data) {
        Ok(header) => Some(header),
        Err(HeaderError::InvalidMagic) => None,
        Err(err) => {
            return Err(LoadErrorImpl::InvalidHeader(Box::new(err)).into());
        }
    };

    let model_data = if let Some(header) = header.as_ref() {
        let (offset, len) = (header.model_offset as usize, header.model_len as usize);
        &file_data[offset..offset + len]
    } else {
        file_data
    };

    let model = root_as_model(model_data)
        .map_err(|err| LoadErrorImpl::ParseFailed(Box::new(err).into()))?;

    if model.schema_version() != 1 {
        let err = format!(
            "unsupported model schema version {}",
            model.schema_version()
        );
        return Err(LoadErrorImpl::ParseFailed(err.into()).into());
    }

    let tensor_data_offset = header.as_ref().map(|h| h.tensor_data_offset);
    let graph = load_graph(
        model.graph(),
        registry,
        storage.clone(),
        tensor_data_offset,
        options.optimize_mode(),
        None, /* capture_env */
    )?;

    let graph = options.accelerate_graph(graph, path.map(PathBuf::from).as_slice())?;

    let mut weight_cache = WeightCache::new();
    if options.prepack_weights {
        graph.prepack_weights(&mut weight_cache);
    }

    let metadata = model.metadata().map(load_metadata).unwrap_or_default();

    let model = Model {
        graph,
        metadata,
        weight_cache,
    };
    Ok(model)
}

fn load_metadata(meta: sg::Metadata) -> ModelMetadata {
    let mut fields = Vec::new();

    let rten_fields = [
        ("onnx_hash", meta.onnx_hash()),
        ("description", meta.description()),
        ("license", meta.license()),
        ("commit", meta.commit()),
        ("code_repository", meta.code_repository()),
        ("model_repository", meta.model_repository()),
        ("run_id", meta.run_id()),
        ("run_url", meta.run_url()),
    ];
    for (name, val) in rten_fields {
        if let Some(val) = val {
            fields.push((MetadataField::Custom(name.to_string()), val.to_string()));
        }
    }

    ModelMetadata::from_fields(fields)
}

/// Configuration for loading subgraphs.
struct SubgraphOptions<'a> {
    /// Tensor data storage
    storage: Arc<ConstantStorage>,

    /// Offset of tensor data within the storage.
    tensor_data_offset: Option<u64>,

    /// Configuration for graph optimizer.
    optimize: OptimizeMode,

    /// Provides access to info about nodes captured from parent graphs.
    /// This is needed for some optimization passes.
    capture_env: Option<&'a CaptureEnv<'a>>,
}

fn load_graph(
    serialized_graph: sg::Graph,
    registry: &OpRegistry,
    storage: Arc<ConstantStorage>,
    tensor_data_offset: Option<u64>,
    optimize: OptimizeMode,
    capture_env: Option<&CaptureEnv>,
) -> Result<Graph, LoadError> {
    let node_count = serialized_graph.nodes().map(|ns| ns.len()).unwrap_or(0);

    // Map of model node index to graph node ID
    let mut node_id_from_index: HashMap<usize, NodeId> = HashMap::with_capacity(node_count);

    let input_ids: Vec<NodeId> = serialized_graph
        .inputs()
        .map(|ids| ids.iter().map(NodeId::from_u32).collect())
        .unwrap_or_default();

    let output_ids: Vec<NodeId> = serialized_graph
        .outputs()
        .map(|ids| ids.iter().map(NodeId::from_u32).collect())
        .unwrap_or_default();

    let mut graph = Graph::with_capacity(node_count);
    graph.set_input_ids(&input_ids);
    graph.set_output_ids(&output_ids);

    if let Some(captures) = serialized_graph.captures() {
        let captures: Vec<NodeId> = captures.iter().map(NodeId::from_u32).collect();
        graph.set_captures(&captures);
    }

    if let Some(nodes) = serialized_graph.nodes() {
        for (node_index, node) in nodes.iter().enumerate() {
            let graph_node = if let Some(operator) = node.data_as_operator_node() {
                add_graph_operator(
                    &mut graph,
                    node.name(),
                    operator,
                    registry,
                    &node_id_from_index,
                    SubgraphOptions {
                        storage: storage.clone(),
                        tensor_data_offset,
                        optimize: optimize.clone(),
                        capture_env,
                    },
                )?
            } else if let Some(value) = node.data_as_value_node() {
                add_graph_value(&mut graph, node.name(), value)?
            } else if let Some(constant) = node.data_as_constant_node() {
                add_graph_constant(
                    &mut graph,
                    node.name(),
                    constant,
                    &storage,
                    tensor_data_offset,
                )?
            } else {
                return Err(load_error!(GraphError, node.name(), "unknown node type"));
            };
            node_id_from_index.insert(node_index, graph_node);
        }
    }

    if let OptimizeMode::On(opts) = optimize {
        let optimizer = GraphOptimizer::new();
        optimizer
            .optimize(graph, capture_env, opts)
            .map_err(|err| LoadErrorImpl::OptimizeError(Box::new(err)).into())
    } else {
        Ok(graph)
    }
}

fn add_graph_operator(
    graph: &mut Graph,
    name: Option<&str>,
    operator: sg::OperatorNode,
    registry: &OpRegistry,
    node_id_from_index: &HashMap<usize, NodeId>,
    subgraph_opts: SubgraphOptions,
) -> Result<NodeId, LoadError> {
    let load_subgraph = |g: sg::Graph| -> Result<Graph, LoadError> {
        let SubgraphOptions {
            storage,
            tensor_data_offset,
            optimize,
            capture_env,
        } = &subgraph_opts;
        let capture_env = CaptureEnv::new(*capture_env, graph, None, None, None);
        load_graph(
            g,
            registry,
            storage.clone(),
            *tensor_data_offset,
            optimize.clone(),
            Some(&capture_env),
        )
    };

    struct LoadContext<'a> {
        load_graph: &'a dyn Fn(sg::Graph) -> Result<Graph, LoadError>,
    }

    impl OpLoadContext for LoadContext<'_> {
        fn load_graph(&self, graph: sg::Graph) -> Result<Graph, ReadOpError> {
            (self.load_graph)(graph).map_err(|err| ReadOpError::SubgraphError(err.into()))
        }
    }

    let ctx = LoadContext {
        load_graph: &load_subgraph,
    };
    let op = registry
        .rten_registry()
        .read_op(&operator, &ctx)
        .map_err(|err| load_error!(OperatorInvalid, name, err))?;

    let mut inputs: Vec<Option<NodeId>> = Vec::new();
    if let Some(op_input_ids) = operator.inputs() {
        for node_index in op_input_ids.iter() {
            if node_index < 0 {
                inputs.push(None);
                continue;
            }
            let index_usize = node_index as usize;
            if let Some(node_id) = node_id_from_index.get(&index_usize) {
                inputs.push(Some(*node_id))
            } else {
                return Err(load_error!(GraphError, name, "operator input is invalid"));
            }
        }
    }

    let mut outputs: Vec<Option<NodeId>> = Vec::new();
    if let Some(op_output_ids) = operator.outputs() {
        for node_index in op_output_ids.iter() {
            if node_index < 0 {
                outputs.push(None);
                continue;
            }
            let index_usize = node_index as usize;
            if let Some(node_id) = node_id_from_index.get(&index_usize) {
                outputs.push(Some(*node_id))
            } else {
                return Err(load_error!(GraphError, name, "operator output is invalid"));
            }
        }
    }

    if let Some(max) = op.max_inputs()
        && inputs.len() > max
    {
        return Err(load_error!(
            OperatorInvalid,
            name,
            "operator has {} inputs but maximum is {}",
            inputs.len(),
            max
        ));
    }

    let graph_node = graph.add_op(name, op.clone(), &inputs, &outputs)?;

    Ok(graph_node)
}

fn add_graph_value(
    graph: &mut Graph,
    name: Option<&str>,
    value: sg::ValueNode,
) -> Result<NodeId, LoadError> {
    let shape: Option<Vec<Dimension>> = value.shape().map(|shape| {
        shape
            .iter()
            .map(|dim| {
                if let Some(name) = dim.name() {
                    Dimension::Symbolic(name.to_string())
                } else {
                    Dimension::Fixed(dim.value() as usize)
                }
            })
            .collect()
    });
    if let Some(shape) = value.shape() {
        let fixed_sizes: Vec<usize> = shape
            .iter()
            .filter(|dim| dim.name().is_none())
            .map(|dim| dim.value() as usize)
            .collect();
        check_dim_sizes(name, &fixed_sizes)?;
    }
    let dtype = value
        .dtype()
        .map(|dtype| convert_dtype("", dtype))
        .transpose()
        .map_err(|err| load_error!(OperatorInvalid, name, err))?;
    let graph_node = graph.add_value(name, shape, dtype.map(ValueType::Tensor))?;
    Ok(graph_node)
}

fn add_graph_constant(
    graph: &mut Graph,
    name: Option<&str>,
    constant: sg::ConstantNode,
    storage: &Arc<ConstantStorage>,
    tensor_data_offset: Option<u64>,
) -> Result<NodeId, LoadError> {
    let shape: Vec<usize> = constant.shape().iter().map(|x| x.as_usize()).collect();
    check_dim_sizes(name, &shape)?;

    if let Some(data_offset) = constant.data_offset() {
        // Constant data is stored outside the model buffer, in the same file.

        let Some(tensor_data_offset) = tensor_data_offset else {
            return Err(load_error!(GraphError, name, "tensor data section missing"));
        };
        let Some(data_offset) = tensor_data_offset
            .checked_add(data_offset)
            .and_then(|offset| usize::try_from(offset).ok())
        else {
            return Err(load_error!(GraphError, name, "invalid tensor data offset"));
        };

        let graph_node = match constant.dtype() {
            Some(sg::ConstantDataType::Int32) => {
                let const_data =
                    constant_data_from_storage_offset::<i32>(storage, &shape, data_offset, name)?;
                graph.add_constant(name, const_data)
            }
            Some(sg::ConstantDataType::Float32) => {
                let const_data =
                    constant_data_from_storage_offset::<f32>(storage, &shape, data_offset, name)?;
                graph.add_constant(name, const_data)
            }
            Some(sg::ConstantDataType::Int8) => {
                let const_data =
                    constant_data_from_storage_offset::<i8>(storage, &shape, data_offset, name)?;
                graph.add_constant(name, const_data)
            }
            Some(sg::ConstantDataType::UInt8) => {
                let const_data =
                    constant_data_from_storage_offset::<u8>(storage, &shape, data_offset, name)?;
                graph.add_constant(name, const_data)
            }
            _ => {
                return Err(load_error!(
                    GraphError,
                    name,
                    "unsupported data type for external constant"
                ));
            }
        };
        Ok(graph_node?)
    } else {
        // Constant data is stored inline in model
        let graph_node = if let Some(float_data) = constant.data_as_float_data() {
            let const_data = constant_data_from_flatbuffers_vec(storage, float_data.data(), &shape);
            graph.add_constant(name, const_data)
        } else if let Some(int_data) = constant.data_as_int_32_data() {
            let const_data = constant_data_from_flatbuffers_vec(storage, int_data.data(), &shape);
            graph.add_constant(name, const_data)
        } else if let Some(int8_data) = constant.data_as_int_8_data() {
            let const_data = constant_data_from_flatbuffers_vec(storage, int8_data.data(), &shape);
            graph.add_constant(name, const_data)
        } else if let Some(uint8_data) = constant.data_as_uint_8_data() {
            let const_data = constant_data_from_flatbuffers_vec(storage, uint8_data.data(), &shape);
            graph.add_constant(name, const_data)
        } else {
            return Err(load_error!(
                GraphError,
                name,
                "unsupported data type for inline constant"
            ));
        };
        Ok(graph_node?)
    }
}

/// Convert a vector from a FlatBuffers file into data for a graph constant node.
///
/// If the data is correctly aligned and the system is little-endian, this will
/// return a view, otherwise it will copy the data into an owned tensor.
fn constant_data_from_flatbuffers_vec<'a, T: FromByteArray + flatbuffers::Follow<'a, Inner = T>>(
    storage: &Arc<ConstantStorage>,
    fb_vec: flatbuffers::Vector<'a, T>,
    shape: &[usize],
) -> ConstantNodeData<T> {
    if let Some(elements) = cast_le_bytes(fb_vec.bytes()) {
        let storage =
            ArcSlice::new(storage.clone(), elements).expect("storage does not contain data");
        ArcTensorView::from_data(shape, storage).into()
    } else {
        let data: Vec<T> = fb_vec.iter().collect();
        ArcTensor::from_data(shape, Arc::new(data)).into()
    }
}

/// Transmute a `[u8]` to `[T]` provided it is correctly aligned and we're on
/// a little-endian system.
fn cast_le_bytes<T: FromByteArray>(bytes: &[u8]) -> Option<&[T]> {
    if std::mem::size_of::<T>() != 1 && !cfg!(target_endian = "little") {
        return None;
    }
    cast_slice(bytes)
}

/// Convert a range of bytes in storage into data for a graph constant.
///
/// If the data is correctly aligned and the system is little-endian, this will
/// return a view, otherwise it will copy the data into an owned tensor.
fn constant_data_from_storage_offset<T: LeBytes + FromByteArray>(
    storage: &Arc<ConstantStorage>,
    shape: &[usize],
    offset: usize,
    name: Option<&str>,
) -> Result<ConstantNodeData<T>, LoadError> {
    let n_elements: usize = shape.iter().product();
    let byte_len = n_elements * std::mem::size_of::<T>();

    let Some(bytes) = storage.data().get(offset..offset + byte_len) else {
        return Err(load_error!(GraphError, name, "invalid tensor data offset"));
    };

    if let Some(elements) = cast_le_bytes(bytes) {
        let storage =
            ArcSlice::new(storage.clone(), elements).expect("storage does not contain data");
        let const_data: ConstantNodeData<T> = ArcTensorView::from_data(shape, storage).into();
        Ok(const_data)
    } else {
        let data: Vec<_> = bytes
            .chunks(std::mem::size_of::<T>())
            .map(|chunk| T::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        Ok(ArcTensor::from_data(shape, Arc::new(data)).into())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::load;
    use crate::LoadError;
    use crate::constant_storage::ConstantStorage;
    use crate::graph::Dimension;
    use crate::model::rten_builder::{ModelBuilder, OpType};
    use crate::model::{Model, ModelOptions};

    fn load_from_builder(builder: ModelBuilder) -> Result<Model, LoadError> {
        let data = builder.finish();
        load(
            Arc::new(ConstantStorage::Buffer(data)),
            &ModelOptions::default(),
        )
    }

    #[test]
    fn test_too_many_inputs_for_operator() {
        let mut builder = ModelBuilder::default();

        let mut gb = builder.graph_builder();
        let x = gb.add_value("x", None, None);
        let y = gb.add_value("y", None, None);
        let z = gb.add_value("z", None, None);
        gb.add_operator("relu_op", OpType::Relu, &[Some(x), Some(y)], &[z]);
        let graph = gb.finish();
        builder.set_graph(graph);

        let err = load_from_builder(builder).err().unwrap();

        assert_eq!(
            err.to_string(),
            "in node \"relu_op\": operator error: operator has 2 inputs but maximum is 1"
        );
    }

    #[test]
    fn test_value_with_oversized_dim() {
        let mut builder = ModelBuilder::default();

        let mut gb = builder.graph_builder();
        gb.add_value("x", Some(&[Dimension::Fixed(1 << 31)]), None);
        let graph = gb.finish();
        builder.set_graph(graph);

        let err = load_from_builder(builder).err().unwrap();

        assert_eq!(
            err.to_string(),
            "in node \"x\": graph error: dimension size 2147483648 exceeds i32::MAX"
        );
    }

    // On 32-bit platforms the constant exceeds the layout size limit, so cannot
    // be created.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn test_constant_with_oversized_dim() {
        use rten_tensor::Tensor;
        use rten_tensor::prelude::*;

        let mut builder = ModelBuilder::default();

        let mut gb = builder.graph_builder();
        let x = gb.add_constant(Tensor::<f32>::zeros(&[0, 1 << 31]).view());
        let y = gb.add_value("y", None, None);
        gb.add_operator("relu_op", OpType::Relu, &[Some(x)], &[y]);
        let graph = gb.finish();
        builder.set_graph(graph);

        let err = load_from_builder(builder).err().unwrap();

        assert_eq!(
            err.to_string(),
            "graph error: dimension size 2147483648 exceeds i32::MAX"
        );
    }
}
