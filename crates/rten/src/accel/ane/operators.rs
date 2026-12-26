//! Converts operators to operations in a program for the ANE.

use std::collections::BTreeMap;
use std::io::{self, BufWriter, Write};
use std::ops::Range;

use rten_ane::{
    Builder, Var, WeightsLayout, WeightsWriter, bool_arg, f32_to_f16, float_arg, int_arg, ints_arg,
    string_arg,
};
use rten_tensor::prelude::*;
use rten_tensor::{NdTensorView, TensorView};
use rustc_hash::FxHashMap;

use crate::accel::einsum::EinsumMatMul;
use crate::accel::support::OpSupport;
use crate::accel::{HostValues, RunOpError};
use crate::graph::{Constant, Graph, NodeId, OperatorNode, TypedConstant};
use crate::operator::Operator;
use crate::ops::binary_elementwise::broadcast_shapes;
use crate::ops::conv_transpose::conv_transpose_output_size_and_padding;
use crate::ops::layout::{expand_output_shape, flattened_shape, resolve_shape};
use crate::ops::pooling::{RoundMode, calc_output_size_and_padding};
use crate::ops::resize::{calc_output_size, nearest_input_coord};
use crate::ops::slice::slice_ranges;
use crate::ops::split::SplitSizes;
use crate::ops::transform_inputs::TransformInputs;
use crate::ops::{self, Padding};
use crate::value::{DataType, ValueType, ValueView};

/// Matrix multiplications with at least this many weights are worth running on the ANE.
const MIN_HEAVY_WEIGHTS: usize = 1 << 16;

/// Convolutions with at least this many weights are worth running on the ANE.
///
/// This is smaller than [`MIN_HEAVY_WEIGHTS`] because each weight is usually used many
/// more times.
const MIN_HEAVY_CONV_WEIGHTS: usize = 1 << 14;

/// Maximum number of dimensions that values can have.
const MAX_DIMS: usize = 5;

/// Maximum size of each dimension for most operations.
///
/// Larger dimensions were found to work in these cases (M3 Pro, macOS 27.3):
///
/// - Reshapes
/// - Arithmetic, if neither input is broadcast along the large dimension
/// - Matrix multiplication, if the second input is constant and only the last dimension of
///   the output is large. An output with 37,632 rows is rejected, but 50,368 columns work.
pub const MAX_DIM_SIZE: usize = 1 << 14;

/// Maximum number of ranges to split an input into for a `Gather` operator.
const MAX_GATHER_RANGES: usize = 16;

/// Smallest positive half precision value.
const MIN_POSITIVE_F16: f32 = 1. / (1 << 24) as f32;

/// Largest finite half precision value.
const MAX_F16: f32 = 65504.;

type Result<T> = std::result::Result<T, RunOpError>;

fn unsupported<T>(reason: &'static str) -> Result<T> {
    Err(RunOpError::unsupported(reason))
}

/// Return true if the ANE supports a kernel size for convolutions.
///
/// The limits for this and other kernel sizes and dilations were found by compiling
/// programs with one operation (M3 Pro, macOS 27.3). They don't follow a simple rule, so
/// these functions only accept sizes similar to those which worked:
///
/// - In 1D, sizes 3, 13 and 15 work. All sizes tested from 16 to 128 are rejected.
/// - In 2D, square kernels with sizes 7, 13-16, 24, 32, 40 and 48 work, but 17, 18, 20, 21,
///   31 and 33 are rejected. A 16x3 kernel works but 3x16 is rejected.
fn is_conv_kernel_supported(size: &[usize]) -> bool {
    let is_large_patch = |size: &usize| size.is_multiple_of(8) && *size <= 48;
    size.iter().all(|size| *size <= 15) || (size.len() == 2 && size.iter().all(is_large_patch))
}

/// Return true if the ANE supports a dilation for a convolution dimension.
///
/// Dilations whose only prime factors are 2 and 3 work, for all kernel sizes tested. Others,
/// such as 5, 7, 10 and 15, are rejected if the kernel size is 4 or more. Some of them work
/// with smaller kernels.
fn is_conv_dilation_supported(kernel_size: usize, dilation: usize) -> bool {
    let mut factor = dilation;
    for prime in [2, 3] {
        while factor.is_multiple_of(prime) {
            factor /= prime;
        }
    }
    kernel_size == 1 || (factor == 1 && dilation <= 36)
}

/// Return true if the ANE supports a kernel size for transposed convolutions.
///
/// Sizes 4, 8, 16 and 24 work, but 15, 17, 20 and 32 are rejected.
fn is_conv_transpose_kernel_supported(size: &[usize]) -> bool {
    size.iter()
        .all(|size| *size <= 8 || [16, 24].contains(size))
}

/// Return true if the ANE supports a kernel size for pooling.
///
/// Max pooling works with a size of 8 but not 13. Average pooling works with a size of 15
/// but not 16.
fn is_pool_kernel_supported(size: &[usize]) -> bool {
    size.iter().all(|size| *size <= 8)
}

/// Format a scalar argument, which must be finite in half precision.
fn half_float_arg(value: f32) -> Result<String> {
    float_arg(value).ok_or_else(|| RunOpError::unsupported("value is too large for half precision"))
}

/// An operator, after separating it from transformations of its inputs.
struct UnwrappedOp<'a> {
    op: &'a dyn Operator,

    /// Index and permutation of each input which is permuted, in the order that they are
    /// applied. Dimensions are reversed if the permutation is `None`.
    perms: Vec<(usize, Option<&'a [usize]>)>,
}

impl<'a> UnwrappedOp<'a> {
    fn new(mut op: &'a dyn Operator) -> Self {
        let mut perms = Vec::new();
        while let Some(transform) = op.downcast_ref::<TransformInputs>() {
            perms.extend(transform.permutations());
            op = transform.inner();
        }
        UnwrappedOp { op, perms }
    }

    fn is_matmul(&self) -> bool {
        self.op.downcast_ref::<ops::MatMul>().is_some()
            || self.op.downcast_ref::<ops::FusedMatMul>().is_some()
    }

    /// Return true if the operator supports some inputs or outputs with dimensions larger
    /// than [`MAX_DIM_SIZE`].
    fn supports_large_dims(&self) -> bool {
        self.is_matmul()
            || binary_op(self.op).is_some()
            || self.op.downcast_ref::<ops::Flatten>().is_some()
            || self.op.downcast_ref::<ops::Reshape>().is_some()
            || self.op.downcast_ref::<ops::Squeeze>().is_some()
            || self.op.downcast_ref::<ops::Unsqueeze>().is_some()
    }

    /// Return true if the operator supports inputs with more than [`MAX_DIMS`] dimensions.
    fn supports_many_dims(&self) -> bool {
        self.perms.is_empty()
            && (self.op.downcast_ref::<ops::Reshape>().is_some()
                || self.op.downcast_ref::<ops::Transpose>().is_some())
    }

    /// Return true if a constant input with `ndim` dimensions is stored with its
    /// dimensions reversed.
    ///
    /// The ANE compiler is several times slower if the weights of a matrix multiplication
    /// aren't transposed.
    fn transposes_weight(&self, index: usize, ndim: usize) -> bool {
        self.is_matmul() && index == 1 && ndim == 2 && !self.has_perm(index)
    }

    fn has_perm(&self, index: usize) -> bool {
        self.perms.iter().any(|(i, _)| *i == index)
    }
}

/// Check whether an operator can run on the ANE.
///
/// Recording a supported operator can still fail, if the ANE doesn't support the shapes
/// of its inputs.
pub fn check_op(graph: &Graph, op_node: &OperatorNode) -> Result<OpSupport> {
    let unwrapped = UnwrappedOp::new(op_node.operator());
    let op = unwrapped.op;
    let is = |supported| {
        if supported {
            Ok(())
        } else {
            unsupported("options not supported")
        }
    };

    // Number of inputs which contain floats, and the first which must be a constant.
    let (n_floats, first_const) = if unwrapped.is_matmul() {
        (3, 3)
    } else if op.downcast_ref::<ops::Conv>().is_some()
        || op.downcast_ref::<ops::ConvTranspose>().is_some()
        || op.downcast_ref::<ops::Gemm>().is_some()
        || op.downcast_ref::<ops::InstanceNormalization>().is_some()
        || op.downcast_ref::<ops::LayerNormalization>().is_some()
        || op.downcast_ref::<ops::RMSNormalization>().is_some()
    {
        (3, 1)
    } else if let Some(einsum) = op.downcast_ref::<ops::Einsum>() {
        is(EinsumMatMul::new(&einsum.equation).is_some())?;
        (2, 2)
    } else if let Some(softmax) = op.downcast_ref::<ops::Softmax>() {
        is(!softmax.flush_nans_to_zero)?;
        (1, 1)
    } else if let Some(softmax) = op.downcast_ref::<ops::AddSoftmax>() {
        is(!softmax.flush_nans_to_zero)?;
        (2, 2)
    } else if unary_op(op).is_some()
        || reduce_op(op).is_some()
        || op.downcast_ref::<ops::AveragePool>().is_some()
        || op.downcast_ref::<ops::Clip>().is_some()
        || op.downcast_ref::<ops::Expand>().is_some()
        || op.downcast_ref::<ops::Flatten>().is_some()
        || op.downcast_ref::<ops::Gather>().is_some()
        || op.downcast_ref::<ops::Gelu>().is_some()
        || op.downcast_ref::<ops::GlobalAveragePool>().is_some()
        || op.downcast_ref::<ops::HardSwish>().is_some()
        || op.downcast_ref::<ops::LogSoftmax>().is_some()
        || op.downcast_ref::<ops::MaxPool>().is_some()
        || op.downcast_ref::<ops::Neg>().is_some()
        || op.downcast_ref::<ops::Pad>().is_some()
        || op.downcast_ref::<ops::Pow>().is_some()
        || op.downcast_ref::<ops::Reshape>().is_some()
        || op.downcast_ref::<ops::Resize>().is_some()
        || op.downcast_ref::<ops::Silu>().is_some()
        || op.downcast_ref::<ops::Slice>().is_some()
        || op.downcast_ref::<ops::Split>().is_some()
        || op.downcast_ref::<ops::Squeeze>().is_some()
        || op.downcast_ref::<ops::Swish>().is_some()
        || op.downcast_ref::<ops::Transpose>().is_some()
        || op.downcast_ref::<ops::Unsqueeze>().is_some()
    {
        (1, 1)
    } else if op.downcast_ref::<ops::Concat>().is_some() {
        let n_inputs = op_node.input_ids().len();
        (n_inputs, n_inputs)
    } else if binary_op(op).is_some() {
        is(op_node.input_ids().len() == 2)?;
        (2, 2)
    } else {
        // `GRU` is not supported because the compiler rejects MIL's `gru` operation. It can be
        // implemented with separate operations for every step, but the text recognition model
        // from ocrs, which has two bidirectional layers, then took 38s to compile for
        // sequences with 200 steps, instead of 0.1s. Running it was 1.8x faster than using the
        // CPU for these layers with a batch size of 20, but no faster with 8 and 2x slower with
        // 1 (M3 Pro, macOS 27.3). The compiler also rejects the `reverse` operation, and
        // slices with a step of -1.
        return unsupported("operator not supported");
    };

    let constant = |id: NodeId| graph.get_node(id).and_then(|node| node.as_constant());
    let float_inputs = op_node.input_ids().iter().take(n_floats).enumerate();
    let mut has_variable = false;
    for (index, id) in float_inputs.filter_map(|(index, id)| Some((index, (*id)?))) {
        let dtype = graph.get_node(id).and_then(|node| node.dtype());
        if dtype != Some(ValueType::Tensor(DataType::Float)) {
            return unsupported("input doesn't contain floats");
        }
        match constant(id).and_then(TypedConstant::<f32>::as_typed_view) {
            Some(value) => {
                if value.ndim() > MAX_DIMS || value.is_empty() {
                    return unsupported("constant has unsupported shape");
                }
                if !value.iter().all(|x| x.abs() <= MAX_F16) {
                    return unsupported("constant is too large for half precision");
                }
            }
            None if index >= first_const => return unsupported("weights are not constant"),
            None => has_variable = true,
        }
    }
    if !has_variable {
        return unsupported("all inputs are constant");
    }

    let min_weights = if unwrapped.is_matmul() || op.downcast_ref::<ops::Gemm>().is_some() {
        MIN_HEAVY_WEIGHTS
    } else if op.downcast_ref::<ops::Conv>().is_some()
        || op.downcast_ref::<ops::ConvTranspose>().is_some()
    {
        MIN_HEAVY_CONV_WEIGHTS
    } else {
        return Ok(OpSupport::Light);
    };
    let n_weights = op_node
        .input_ids()
        .get(1)
        .and_then(|id| constant((*id)?))
        .map(|weights| weights.layout().len());
    Ok(if n_weights >= Some(min_weights) {
        OpSupport::Heavy
    } else {
        OpSupport::Light
    })
}

/// Return the name of the operation which is equivalent to a binary operator.
fn binary_op(op: &dyn Operator) -> Option<&'static str> {
    if op.downcast_ref::<ops::Add>().is_some() {
        Some("add")
    } else if op.downcast_ref::<ops::Sub>().is_some() {
        Some("sub")
    } else if op.downcast_ref::<ops::Mul>().is_some() {
        Some("mul")
    } else if op.downcast_ref::<ops::Div>().is_some() {
        Some("real_div")
    } else if op.downcast_ref::<ops::Max>().is_some() {
        Some("maximum")
    } else if op.downcast_ref::<ops::Min>().is_some() {
        Some("minimum")
    } else {
        None
    }
}

/// Return the name and arguments of the operation which is equivalent to an operator with
/// one input.
fn unary_op(op: &dyn Operator) -> Option<(&'static str, Vec<(&'static str, f32)>)> {
    // Operators which are inaccurate in half precision are not included. For example the
    // arguments of `Sin` and `Cos` can be large when they are used to encode positions, and
    // the ANE's `softplus` operation returns zero for an input of 20.
    if op.downcast_ref::<ops::Abs>().is_some() {
        Some(("abs", vec![]))
    } else if op.downcast_ref::<ops::Erf>().is_some() {
        Some(("erf", vec![]))
    } else if op.downcast_ref::<ops::Exp>().is_some() {
        Some(("exp", vec![]))
    } else if let Some(op) = op.downcast_ref::<ops::HardSigmoid>() {
        Some(("sigmoid_hard", vec![("alpha", op.alpha), ("beta", op.beta)]))
    } else if let Some(op) = op.downcast_ref::<ops::LeakyRelu>() {
        Some(("leaky_relu", vec![("alpha", op.alpha)]))
    } else if op.downcast_ref::<ops::Relu>().is_some() {
        Some(("relu", vec![]))
    } else if op.downcast_ref::<ops::Sigmoid>().is_some() {
        Some(("sigmoid", vec![]))
    } else if op.downcast_ref::<ops::Sqrt>().is_some() {
        Some(("sqrt", vec![]))
    } else if op.downcast_ref::<ops::Tanh>().is_some() {
        Some(("tanh", vec![]))
    } else {
        None
    }
}

/// A reduction over some of an input's dimensions.
struct Reduce<'a> {
    kind: &'static str,
    axes: Option<&'a [i32]>,
    keep_dims: bool,
    noop_with_empty_axes: bool,
}

fn reduce_op(op: &dyn Operator) -> Option<Reduce<'_>> {
    macro_rules! reduce {
        ($op:ty, $kind:literal) => {
            if let Some(op) = op.downcast_ref::<$op>() {
                return Some(Reduce {
                    kind: $kind,
                    axes: op.axes.as_deref(),
                    keep_dims: op.keep_dims,
                    noop_with_empty_axes: op.noop_with_empty_axes,
                });
            }
        };
    }
    reduce!(ops::ReduceL2, "reduce_l2_norm");
    reduce!(ops::ReduceMax, "reduce_max");
    reduce!(ops::ReduceMean, "reduce_mean");
    reduce!(ops::ReduceMin, "reduce_min");
    reduce!(ops::ReduceSum, "reduce_sum");
    None
}

/// A constant in the weights file.
pub struct Weight {
    offset: u64,
    shape: Vec<usize>,
}

/// The constants in a graph which are stored in the weights file.
pub struct Weights<'a> {
    /// The ID and value of each constant, and whether its dimensions are reversed.
    values: Vec<(NodeId, bool, TensorView<'a>)>,
}

impl<'a> Weights<'a> {
    /// Find the constants used by `ops`.
    pub fn new(graph: &'a Graph, ops: impl Iterator<Item = &'a OperatorNode>) -> Self {
        let mut values = BTreeMap::new();
        for op_node in ops {
            let unwrapped = UnwrappedOp::new(op_node.operator());
            for (index, id) in op_node.input_ids().iter().enumerate() {
                let Some(id) = id else { continue };
                let constant: Option<&Constant> =
                    graph.get_node(*id).and_then(|node| node.as_constant());
                let Some(value) = constant.and_then(TypedConstant::<f32>::as_typed_view) else {
                    continue;
                };
                let transposed = unwrapped.transposes_weight(index, value.ndim());
                values.insert((*id, transposed), value);
            }
        }
        Weights {
            // The order must be consistent, because programs contain the offsets.
            values: values
                .into_iter()
                .map(|((id, transposed), mut value)| {
                    if transposed {
                        value.transpose();
                    }
                    (id, transposed, value)
                })
                .collect(),
        }
    }

    /// Return the location of each constant in the weights file.
    pub fn offsets(&self) -> WeightOffsets {
        let mut layout = WeightsLayout::new();
        let offsets = self.values.iter().map(|(id, transposed, value)| {
            let weight = Weight {
                offset: layout.add(value.len()),
                shape: value.shape().to_vec(),
            };
            ((*id, *transposed), weight)
        });
        WeightOffsets(offsets.collect())
    }

    /// Write the content of the weights file to `file`.
    pub fn write(&self, file: impl Write) -> io::Result<()> {
        let mut writer = WeightsWriter::new(BufWriter::new(file), self.values.len() as u32)?;
        for (_, _, value) in &self.values {
            writer.add(value.to_contiguous().data())?;
        }
        writer.finish()
    }

    /// Write a description of which constants are in the weights file to `dest`.
    ///
    /// This doesn't include their values.
    pub fn write_description(&self, mut dest: impl Write) -> io::Result<()> {
        for (id, transposed, value) in &self.values {
            writeln!(dest, "{} {transposed} {:?}", id.as_u32(), value.shape())?;
        }
        Ok(())
    }
}

/// Locations of a graph's constants in the weights file.
///
/// The keys are the ID of each constant, and whether its dimensions are reversed.
pub struct WeightOffsets(FxHashMap<(NodeId, bool), Weight>);

/// An input of a [`Recording`].
struct Input {
    id: NodeId,
    var: Var,
    data: Vec<u16>,
}

/// An output of an operator in a [`Recording`].
#[derive(Clone)]
pub struct Output {
    pub var: Var,

    /// Shape of the operator's output.
    ///
    /// This is the same as the shape of `var`, unless it has more than [`MAX_DIMS`]
    /// dimensions. In that case dimensions with a size of one are removed from `var`.
    pub shape: Vec<usize>,
}

/// Operators which will be compiled into a program.
#[derive(Default)]
pub struct Recording {
    builder: Builder,
    inputs: Vec<Input>,

    /// Outputs of operators which are still needed.
    outputs: FxHashMap<NodeId, Output>,
    n_ops: usize,
}

impl Recording {
    /// Add an operator to the program.
    ///
    /// The values of inputs which are in the CPU's memory are copied.
    pub fn record(
        &mut self,
        op_node: &OperatorNode,
        weights: &WeightOffsets,
        host_values: &HostValues,
    ) -> Result<()> {
        let mark = self.builder.mark();
        let n_inputs = self.inputs.len();
        let unwrapped = UnwrappedOp::new(op_node.operator());
        let mut recorder = OpRecorder {
            recording: self,
            op_node,
            unwrapped: &unwrapped,
            weights,
            host_values,
            large_shape: None,
        };
        let result = recorder.record();
        let mut large_shape = recorder.large_shape.take();
        match result {
            Ok(vars) => {
                for (id, var) in op_node.output_ids().iter().zip(vars) {
                    if let Some(id) = id {
                        let shape = large_shape.take();
                        let shape = shape.unwrap_or_else(|| var.shape().to_vec());
                        self.outputs.insert(*id, Output { var, shape });
                    }
                }
                self.n_ops += 1;
                Ok(())
            }
            Err(err) => {
                self.builder.rollback(mark);
                self.inputs.truncate(n_inputs);
                Err(err)
            }
        }
    }

    /// Return the output of an operator, if it is still needed.
    pub fn output(&self, id: NodeId) -> Option<&Output> {
        self.outputs.get(&id)
    }

    /// Return the outputs of operators that are still needed, in a consistent order.
    pub fn outputs(&self) -> Vec<(NodeId, Output)> {
        let mut outputs: Vec<_> = self
            .outputs
            .iter()
            .map(|(id, output)| (*id, output.clone()))
            .collect();
        outputs.sort_by_key(|(id, _)| *id);
        outputs
    }

    /// Remove an output which is no longer needed.
    pub fn remove_output(&mut self, id: NodeId) {
        self.outputs.remove(&id);
    }

    /// Return the text of a program which computes `outputs`.
    pub fn text(&self, outputs: &[Var]) -> String {
        self.builder.build(outputs)
    }

    /// Return the program's inputs and their values.
    pub fn into_inputs(self) -> Vec<(Var, Vec<u16>)> {
        self.inputs
            .into_iter()
            .map(|input| (input.var, input.data))
            .collect()
    }

    pub fn n_ops(&self) -> usize {
        self.n_ops
    }
}

/// Adds one operator to a [`Recording`].
struct OpRecorder<'a, 'v> {
    recording: &'a mut Recording,
    op_node: &'a OperatorNode,
    unwrapped: &'a UnwrappedOp<'a>,
    weights: &'a WeightOffsets,
    host_values: &'a HostValues<'v>,

    /// Shape of the operator's output, if it has more than [`MAX_DIMS`] dimensions.
    large_shape: Option<Vec<usize>>,
}

impl OpRecorder<'_, '_> {
    fn input_id(&self, index: usize) -> Option<NodeId> {
        self.op_node.input_ids().get(index).copied().flatten()
    }

    /// Return an error if a value is too large for the operator.
    fn check_dim_sizes(&self, shape: &[usize]) -> Result<()> {
        if shape.iter().any(|size| *size > MAX_DIM_SIZE) && !self.unwrapped.supports_large_dims() {
            return unsupported("dimension is too large");
        }
        Ok(())
    }

    fn op(&mut self, kind: &str, shape: &[usize], args: &[(&str, &str)]) -> Var {
        self.recording.builder.op(kind, shape, args)
    }

    /// Return an input which is stored in the weights file.
    fn weight(&mut self, index: usize, transposed: bool) -> Option<Var> {
        let weight = self.weights.0.get(&(self.input_id(index)?, transposed))?;
        // Programs treat scalars differently from tensors, so add a dimension to them.
        let shape = if weight.shape.is_empty() {
            &[1]
        } else {
            weight.shape.as_slice()
        };
        Some(self.recording.builder.weight(weight.offset, shape))
    }

    /// Return an input which contains floats, after transforming it.
    fn float(&mut self, index: usize) -> Result<Var> {
        let mut var = self.untransformed_float(index)?;
        self.check_dim_sizes(var.shape())?;
        let unwrapped = self.unwrapped;
        for (_, perm) in unwrapped.perms.iter().filter(|(i, _)| *i == index) {
            var = self.transpose(&var, *perm)?;
        }
        Ok(var)
    }

    fn untransformed_float(&mut self, index: usize) -> Result<Var> {
        let Some(id) = self.input_id(index) else {
            return unsupported("missing input");
        };
        if let Some(output) = self.recording.outputs.get(&id) {
            if output.shape.len() > MAX_DIMS && !self.unwrapped.supports_many_dims() {
                return unsupported("input has too many dimensions");
            }
            return Ok(output.var.clone());
        }
        if let Some(input) = self.recording.inputs.iter().find(|input| input.id == id) {
            return Ok(input.var.clone());
        }
        if let Some(var) = self.weight(index, false) {
            return Ok(var);
        }

        let Some(ValueView::FloatTensor(value)) = (self.host_values)(id) else {
            return unsupported("expected float input");
        };
        if value.is_empty() || value.ndim() == 0 || value.ndim() > MAX_DIMS {
            return unsupported("input has unsupported shape");
        }
        let mut data = vec![0; value.len()];
        f32_to_f16(value.to_contiguous().data(), &mut data);
        let var = self.recording.builder.input(value.shape());
        self.recording.inputs.push(Input {
            id,
            var: var.clone(),
            data,
        });
        Ok(var)
    }

    /// Return the value of an optional input which contains one float.
    fn scalar(&self, index: usize, default: f32) -> Result<f32> {
        let Some(id) = self.input_id(index) else {
            return Ok(default);
        };
        match (self.host_values)(id) {
            Some(ValueView::FloatTensor(value)) if value.len() == 1 => {
                Ok(value.iter().copied().next().unwrap_or(default))
            }
            _ => unsupported("expected scalar"),
        }
    }

    /// Return an input which is a vector of integers.
    fn ints(&self, index: usize) -> Result<Vec<i32>> {
        let value = self.input_id(index).and_then(|id| (self.host_values)(id));
        match value {
            Some(ValueView::Int32Tensor(value)) if value.ndim() == 1 => Ok(value.to_vec()),
            _ => unsupported("expected integer vector"),
        }
    }

    fn optional_ints(&self, index: usize) -> Result<Option<Vec<i32>>> {
        self.input_id(index).map(|_| self.ints(index)).transpose()
    }

    fn transpose(&mut self, x: &Var, perm: Option<&[usize]>) -> Result<Var> {
        let ndim = x.shape().len();
        let perm = perm.map_or_else(|| (0..ndim).rev().collect(), |perm| perm.to_vec());
        let mut sorted = perm.clone();
        sorted.sort();
        if !sorted.into_iter().eq(0..ndim) {
            return unsupported("invalid permutation");
        }
        let shape: Vec<usize> = perm.iter().map(|dim| x.shape()[*dim]).collect();
        Ok(self.op(
            "transpose",
            &shape,
            &[("perm", &ints_arg(&perm)), ("x", x.name())],
        ))
    }

    /// Transpose an input whose shape is `shape`, after removing dimensions with a size of
    /// one to get `x`.
    fn transpose_many_dims(
        &mut self,
        x: &Var,
        shape: &[usize],
        perm: Option<&[usize]>,
    ) -> Result<Var> {
        let perm = perm.map_or_else(|| (0..shape.len()).rev().collect(), |perm| perm.to_vec());
        let mut sorted = perm.clone();
        sorted.sort();
        if !sorted.into_iter().eq(0..shape.len()) {
            return unsupported("invalid permutation");
        }
        let kept_dims: Vec<usize> = (0..shape.len()).filter(|dim| shape[*dim] != 1).collect();
        let kept_perm: Vec<usize> = perm
            .iter()
            .filter_map(|dim| kept_dims.iter().position(|kept| kept == dim))
            .collect();
        self.large_shape = Some(perm.iter().map(|dim| shape[*dim]).collect());
        self.transpose(x, Some(&kept_perm))
    }

    /// Add an operation with one input and scalar arguments.
    fn unary(&mut self, kind: &str, x: &Var, args: &[(&str, f32)]) -> Result<Var> {
        let args = args
            .iter()
            .map(|(name, value)| Ok((*name, half_float_arg(*value)?)))
            .collect::<Result<Vec<_>>>()?;
        let mut args: Vec<(&str, &str)> = args
            .iter()
            .map(|(name, value)| (*name, value.as_str()))
            .collect();
        args.push(("x", x.name()));
        Ok(self.op(kind, x.shape(), &args))
    }

    fn binary(&mut self, kind: &str, x: &Var, y: &Var) -> Result<Var> {
        let Some(shape) = broadcast_shapes(x.shape(), y.shape()) else {
            return unsupported("incompatible shapes");
        };
        // Large dimensions are only supported if they aren't broadcast.
        let is_broadcast = |dim: usize| {
            [x, y].iter().any(|var| {
                let offset = shape.len() - var.shape().len();
                dim < offset || var.shape()[dim - offset] != shape[dim]
            })
        };
        if (0..shape.len()).any(|dim| shape[dim] > MAX_DIM_SIZE && is_broadcast(dim)) {
            return unsupported("dimension is too large");
        }
        Ok(self.op(kind, &shape, &[("x", x.name()), ("y", y.name())]))
    }

    /// Multiply `x` by a scalar.
    fn scale(&mut self, x: &Var, factor: f32) -> Result<Var> {
        let factor = half_float_arg(factor)?;
        Ok(self.op("mul", x.shape(), &[("x", x.name()), ("y", &factor)]))
    }

    /// Record the operator and return its outputs.
    fn record(&mut self) -> Result<Vec<Var>> {
        let outputs = match self.unwrapped.op.downcast_ref::<ops::Split>() {
            Some(op) => self.split(op)?,
            None => vec![self.record_one_output()?],
        };
        for output in &outputs {
            self.check_dim_sizes(output.shape())?;
        }
        Ok(outputs)
    }

    /// Record an operator which has one output, and return it.
    fn record_one_output(&mut self) -> Result<Var> {
        let op = self.unwrapped.op;
        if op.downcast_ref::<ops::MatMul>().is_some() {
            self.matmul(1.)
        } else if let Some(op) = op.downcast_ref::<ops::FusedMatMul>() {
            self.matmul(op.alpha.unwrap_or(1.))
        } else if let Some(op) = op.downcast_ref::<ops::Conv>() {
            self.conv(op)
        } else if let Some(op) = op.downcast_ref::<ops::LayerNormalization>() {
            self.layer_norm(op)
        } else if let Some(op) = op.downcast_ref::<ops::Softmax>() {
            let x = self.float(0)?;
            self.softmax(&x, op.axis)
        } else if let Some(op) = op.downcast_ref::<ops::LogSoftmax>() {
            self.log_softmax(op.axis)
        } else if op.downcast_ref::<ops::AddSoftmax>().is_some() {
            let (x, mask) = (self.float(0)?, self.float(1)?);
            let sum = self.binary("add", &x, &mask)?;
            self.softmax(&sum, -1)
        } else if let Some(op) = op.downcast_ref::<ops::Reshape>() {
            self.reshape(op)
        } else if let Some(op) = op.downcast_ref::<ops::Transpose>() {
            let x = self.float(0)?;
            let id = self.input_id(0);
            match id.and_then(|id| self.recording.outputs.get(&id)) {
                Some(input) if input.shape.len() > MAX_DIMS => {
                    let shape = input.shape.clone();
                    self.transpose_many_dims(&x, &shape, op.perm.as_deref())
                }
                _ => self.transpose(&x, op.perm.as_deref()),
            }
        } else if let Some(op) = op.downcast_ref::<ops::Gelu>() {
            // The error of this operation is up to 0.006. Computing the result using `erf` is
            // more accurate, but makes Whisper base's encoder 12% slower.
            let x = self.float(0)?;
            let mode = if op.approximate {
                "TANH_APPROXIMATION"
            } else {
                "EXACT"
            };
            Ok(self.op(
                "gelu",
                x.shape(),
                &[("mode", &string_arg(mode)), ("x", x.name())],
            ))
        } else if let Some((kind, args)) = unary_op(op) {
            let x = self.float(0)?;
            self.unary(kind, &x, &args)
        } else if let Some(op) = reduce_op(op) {
            self.reduce(&op)
        } else if op.downcast_ref::<ops::Clip>().is_some() {
            let x = self.float(0)?;
            let min = self.scalar(1, -MAX_F16)?.max(-MAX_F16);
            let max = self.scalar(2, MAX_F16)?.min(MAX_F16);
            if min > max {
                return unsupported("minimum is larger than maximum");
            }
            self.unary("clip", &x, &[("alpha", min), ("beta", max)])
        } else if op.downcast_ref::<ops::HardSwish>().is_some() {
            let x = self.float(0)?;
            let scale = self.unary("sigmoid_hard", &x, &[("alpha", 1. / 6.), ("beta", 0.5)])?;
            self.binary("mul", &x, &scale)
        } else if op.downcast_ref::<ops::Neg>().is_some() {
            let x = self.float(0)?;
            self.scale(&x, -1.)
        } else if op.downcast_ref::<ops::Pow>().is_some() {
            let x = self.float(0)?;
            match self.scalar(1, f32::NAN)? {
                2. => self.unary("square", &x, &[]),
                0.5 => self.unary("sqrt", &x, &[]),
                _ => unsupported("exponent is not supported"),
            }
        } else if op.downcast_ref::<ops::Silu>().is_some() {
            self.swish(1.)
        } else if let Some(op) = op.downcast_ref::<ops::Swish>() {
            self.swish(op.alpha)
        } else if let Some(op) = op.downcast_ref::<ops::AveragePool>() {
            if op.count_include_pad && op.ceil_mode {
                return unsupported("ceil mode is not supported if padding is included");
            }
            let exclude_padding = bool_arg(!op.count_include_pad);
            let args = [("exclude_padding_from_average", exclude_padding.as_str())];
            let (kernel, strides) = (&op.kernel_size, &op.strides);
            self.pool(
                "avg_pool",
                kernel,
                &op.padding,
                strides,
                op.ceil_mode,
                &args,
            )
        } else if op.downcast_ref::<ops::GlobalAveragePool>().is_some() {
            let x = self.float(0)?;
            let axes: Vec<usize> = (2..x.shape().len()).collect();
            self.reduce_axes("reduce_mean", &x, &axes, true)
        } else if let Some(op) = op.downcast_ref::<ops::MaxPool>() {
            let (kernel, strides) = (&op.kernel_size, &op.strides);
            self.pool("max_pool", kernel, &op.padding, strides, op.ceil_mode, &[])
        } else if let Some(op) = op.downcast_ref::<ops::ConvTranspose>() {
            self.conv_transpose(op)
        } else if let Some(op) = op.downcast_ref::<ops::Einsum>() {
            self.einsum(op)
        } else if let Some(op) = op.downcast_ref::<ops::Gemm>() {
            self.gemm(op)
        } else if let Some(op) = op.downcast_ref::<ops::InstanceNormalization>() {
            self.instance_norm(op)
        } else if let Some(op) = op.downcast_ref::<ops::RMSNormalization>() {
            self.rms_norm(op)
        } else if op.downcast_ref::<ops::Expand>().is_some() {
            self.expand()
        } else if let Some(op) = op.downcast_ref::<ops::Flatten>() {
            let x = self.float(0)?;
            let shape = flattened_shape(x.shape(), op.axis)?;
            self.set_shape(&x, &shape)
        } else if let Some(op) = op.downcast_ref::<ops::Gather>() {
            self.gather(op)
        } else if let Some(op) = op.downcast_ref::<ops::Pad>() {
            self.pad(op)
        } else if let Some(op) = op.downcast_ref::<ops::Resize>() {
            self.resize(op)
        } else if let Some(op) = op.downcast_ref::<ops::Concat>() {
            self.concat(op)
        } else if op.downcast_ref::<ops::Slice>().is_some() {
            self.slice()
        } else if op.downcast_ref::<ops::Squeeze>().is_some() {
            self.squeeze()
        } else if op.downcast_ref::<ops::Unsqueeze>().is_some() {
            self.unsqueeze()
        } else if let Some(kind) = binary_op(op) {
            let (x, y) = (self.float(0)?, self.float(1)?);
            self.binary(kind, &x, &y)
        } else {
            unsupported("operator not supported")
        }
    }

    fn softmax(&mut self, x: &Var, axis: isize) -> Result<Var> {
        let axis = ops::resolve_axis(x.shape().len(), axis)?;
        let axis = int_arg(axis);
        Ok(self.op("softmax", x.shape(), &[("axis", &axis), ("x", x.name())]))
    }

    fn log_softmax(&mut self, axis: isize) -> Result<Var> {
        let x = self.float(0)?;
        let axis = ops::resolve_axis(x.shape().len(), axis)?;

        // Don't use the logarithm of the softmax, because small probabilities are rounded to
        // zero in half precision. Subtract the maximum so that `exp` doesn't overflow.
        let max = self.reduce_axes("reduce_max", &x, &[axis], true)?;
        let x = self.binary("sub", &x, &max)?;
        let exp = self.unary("exp", &x, &[])?;
        let sum = self.reduce_axes("reduce_sum", &exp, &[axis], true)?;
        let log_sum = self.unary("log", &sum, &[("epsilon", 0.)])?;
        self.binary("sub", &x, &log_sum)
    }

    fn matmul(&mut self, alpha: f32) -> Result<Var> {
        let mut x = self.float(0)?;
        let transposed_weight = if self.unwrapped.has_perm(1) {
            None
        } else {
            self.weight(1, true)
        };
        let (y, transpose_y) = match transposed_weight {
            Some(y) => (y, true),
            None => (self.float(1)?, false),
        };
        let ([x_batch @ .., rows, x_cols], [y_batch @ .., y_rows, y_cols]) = (x.shape(), y.shape())
        else {
            return unsupported("vector inputs are not supported");
        };
        let (depth, cols) = if transpose_y {
            (y_cols, y_rows)
        } else {
            (y_rows, y_cols)
        };
        if x_cols != depth {
            return unsupported("incompatible shapes");
        }
        // The number of columns in the output can be larger than the usual limit.
        if x.shape().iter().any(|size| *size > MAX_DIM_SIZE) {
            return unsupported("dimension is too large");
        }
        let Some(mut shape) = broadcast_shapes(x_batch, y_batch) else {
            return unsupported("incompatible shapes");
        };
        shape.extend([*rows, *cols]);

        if alpha != 1. {
            // Scale the input rather than the result, because this is usually done to make
            // values smaller and the result could overflow.
            x = self.scale(&x, alpha)?;
        }
        let mut result = self.op(
            "matmul",
            &shape,
            &[
                ("transpose_x", &bool_arg(false)),
                ("transpose_y", &bool_arg(transpose_y)),
                ("x", x.name()),
                ("y", y.name()),
            ],
        );
        if self.input_id(2).is_some() {
            let bias = self.float(2)?;
            if bias.shape() != &shape[shape.len() - 1..] {
                return unsupported("bias has unsupported shape");
            }
            result = self.binary("add", &result, &bias)?;
        }
        Ok(result)
    }

    fn conv(&mut self, op: &ops::Conv) -> Result<Var> {
        let (x, weights) = (self.float(0)?, self.float(1)?);
        let (
            &[batch, in_channels, ref in_size @ ..],
            &[out_channels, group_channels, ref kernel @ ..],
        ) = (x.shape(), weights.shape())
        else {
            return unsupported("input has unsupported shape");
        };
        let n_dims = in_size.len();
        if !(1..=2).contains(&n_dims)
            || kernel.len() != n_dims
            || op.strides.len() != n_dims
            || op.dilations.len() != n_dims
            || op.strides.contains(&0)
            || op.dilations.contains(&0)
        {
            return unsupported("unsupported number of dimensions, strides or dilations");
        }
        if !is_conv_kernel_supported(kernel) {
            return unsupported("kernel size is not supported");
        }
        if op.groups == 0
            || group_channels.checked_mul(op.groups) != Some(in_channels)
            || !out_channels.is_multiple_of(op.groups)
        {
            return unsupported("incompatible channel counts");
        }

        let mut shape = vec![batch, out_channels];
        let mut pads = Vec::new();
        for dim in 0..n_dims {
            let (size, stride) = (in_size[dim], op.strides[dim]);
            let kernel_size = (kernel[dim] - 1) * op.dilations[dim] + 1;
            let (start, end) = match &op.padding {
                Padding::Same => {
                    let total =
                        ((size.div_ceil(stride) - 1) * stride + kernel_size).saturating_sub(size);
                    (total / 2, total.div_ceil(2))
                }
                Padding::Fixed(pads) if pads.len() == n_dims * 2 => (pads[dim], pads[dim + n_dims]),
                Padding::Fixed(_) => return unsupported("invalid padding"),
            };
            let Some(max_offset) = (size + start + end).checked_sub(kernel_size) else {
                return unsupported("input is smaller than kernel");
            };
            shape.push(max_offset / stride + 1);
            pads.extend([start, end]);
        }

        let bias = match self.input_id(2) {
            Some(_) => {
                let bias = self.float(2)?;
                if bias.shape() != [out_channels] {
                    return unsupported("bias has unsupported shape");
                }
                Some(bias)
            }
            None => None,
        };

        let supports_dilations = kernel
            .iter()
            .zip(&op.dilations)
            .all(|(size, dilation)| is_conv_dilation_supported(*size, *dilation));
        if !supports_dilations {
            let (&[kernel_size], &[dilation], &[1], &[start, end]) =
                (kernel, &op.dilations[..], &op.strides[..], &pads[..])
            else {
                return unsupported("dilation is not supported");
            };

            // Split the input into rows of `dilation` elements, so that elements which are
            // combined by the kernel are in the same column. This becomes a 2D convolution
            // without dilation.
            let padded_len = in_size[0] + start + end;
            let n_rows = padded_len.div_ceil(dilation);
            let end = end + n_rows * dilation - padded_len;
            let padded = self.pad_constant(&x, &[(0, 0), (0, 0), (start, end)], 0.)?;
            let rows = self.set_shape(&padded, &[batch, in_channels, n_rows, dilation])?;
            // Change the shape in the weight's declaration, as the ANE compiler crashes if a
            // kernel is the output of a `reshape` operation.
            let weight = self
                .input_id(1)
                .and_then(|id| self.weights.0.get(&(id, false)));
            let Some(weight) = weight else {
                return unsupported("dilation is not supported for non-constant kernels");
            };
            let weights = self.recording.builder.weight(
                weight.offset,
                &[out_channels, group_channels, kernel_size, 1],
            );

            let out_rows = n_rows - (kernel_size - 1);
            let result = self.conv_op(
                &rows,
                &weights,
                bias.as_ref(),
                &[batch, out_channels, out_rows, dilation],
                &[0; 4],
                &[1, 1],
                &[1, 1],
                op.groups,
            );
            let result = self.set_shape(&result, &[batch, out_channels, out_rows * dilation])?;
            let ranges = shape.iter().map(|size| (0..*size, 1)).collect::<Vec<_>>();
            return self.slice_ranges(&result, &ranges);
        }

        Ok(self.conv_op(
            &x,
            &weights,
            bias.as_ref(),
            &shape,
            &pads,
            &op.strides,
            &op.dilations,
            op.groups,
        ))
    }

    /// Add a `conv` operation. `pads` contains the start and end padding for each dimension.
    #[allow(clippy::too_many_arguments)]
    fn conv_op(
        &mut self,
        x: &Var,
        weights: &Var,
        bias: Option<&Var>,
        out_shape: &[usize],
        pads: &[usize],
        strides: &[usize],
        dilations: &[usize],
        groups: usize,
    ) -> Var {
        let (dilations, groups, pads, pad_type, strides) = (
            ints_arg(dilations),
            int_arg(groups),
            ints_arg(pads),
            string_arg("custom"),
            ints_arg(strides),
        );
        let mut args = vec![
            ("dilations", dilations.as_str()),
            ("groups", &groups),
            ("pad", &pads),
            ("pad_type", &pad_type),
            ("strides", &strides),
            ("weight", weights.name()),
            ("x", x.name()),
        ];
        if let Some(bias) = bias {
            args.push(("bias", bias.name()));
        }
        self.op("conv", out_shape, &args)
    }

    fn conv_transpose(&mut self, op: &ops::ConvTranspose) -> Result<Var> {
        let (x, weights) = (self.float(0)?, self.float(1)?);
        // Treat 1D inputs as images with a height of one.
        let to_2d = |sizes: &[usize]| match *sizes {
            [x] => Ok([1, x]),
            [y, x] => Ok([y, x]),
            _ => unsupported("unsupported number of dimensions"),
        };
        let (&[batch, in_channels, ref in_size @ ..], &[kernel_in, group_out, ref kernel @ ..]) =
            (x.shape(), weights.shape())
        else {
            return unsupported("input has unsupported shape");
        };
        let n_dims = in_size.len();
        if in_channels != kernel_in
            || kernel.len() != n_dims
            || op.strides.len() != n_dims
            || op.dilations.len() != n_dims
        {
            return unsupported("incompatible shapes");
        }
        if !is_conv_transpose_kernel_supported(kernel) {
            return unsupported("kernel size is not supported");
        }
        let output_padding = match op.output_padding.as_deref() {
            Some(padding) if n_dims == 1 && padding.len() == 1 => [0, padding[0]],
            Some(padding) => to_2d(padding)?,
            None => [0, 0],
        };
        let padding = if n_dims == 1 {
            op.padding.expand_1d_to_2d()?
        } else {
            op.padding.clone()
        };
        let (in_size, kernel, strides) = (to_2d(in_size)?, to_2d(kernel)?, to_2d(&op.strides)?);
        let dilations = to_2d(&op.dilations)?;
        let (out_size, [top, left, bottom, right]) = conv_transpose_output_size_and_padding(
            in_size,
            kernel,
            padding,
            strides,
            dilations,
            output_padding,
        )?;
        let pads = [top, bottom, left, right];

        let out_channels = group_out * op.groups;
        let mut shape = vec![batch, out_channels];
        shape.extend(&out_size[2 - n_dims..]);
        let (dilations, groups, output_shape, pads, pad_type, strides) = (
            ints_arg(&op.dilations),
            int_arg(op.groups),
            ints_arg(&shape),
            ints_arg(&pads[4 - n_dims * 2..]),
            string_arg("custom"),
            ints_arg(&op.strides),
        );
        let result = self.op(
            "conv_transpose",
            &shape,
            &[
                ("dilations", &dilations),
                ("groups", &groups),
                ("output_shape", &output_shape),
                ("pad", &pads),
                ("pad_type", &pad_type),
                ("strides", &strides),
                ("weight", weights.name()),
                ("x", x.name()),
            ],
        );
        if self.input_id(2).is_none() {
            return Ok(result);
        }
        let bias = self.float(2)?;
        let mut bias_shape = vec![1; shape.len()];
        bias_shape[1] = out_channels;
        let bias = self.set_shape(&bias, &bias_shape)?;
        self.binary("add", &result, &bias)
    }

    fn pool(
        &mut self,
        kind: &str,
        kernel_size: &[usize],
        padding: &Padding,
        strides: &[usize],
        ceil_mode: bool,
        extra_args: &[(&str, &str)],
    ) -> Result<Var> {
        if !is_pool_kernel_supported(kernel_size) {
            return unsupported("kernel size is not supported");
        }
        let x = self.float(0)?;
        // Treat 1D inputs as images with a height of one.
        let (in_size, kernel, strides_2d, padding) = match (x.shape(), kernel_size, strides) {
            (&[_, _, w], &[kernel_w], &[stride_w]) => (
                [1, w],
                [1, kernel_w],
                [1, stride_w],
                padding.expand_1d_to_2d()?,
            ),
            (&[_, _, h, w], &[kernel_h, kernel_w], &[stride_h, stride_w]) => (
                [h, w],
                [kernel_h, kernel_w],
                [stride_h, stride_w],
                padding.clone(),
            ),
            _ => return unsupported("input has unsupported shape"),
        };
        let round_mode = if ceil_mode {
            RoundMode::Ceil
        } else {
            RoundMode::Floor
        };
        let (out_h, out_w, [pad_top, pad_left, _, _]) = calc_output_size_and_padding(
            in_size.into(),
            kernel.into(),
            strides_2d.into(),
            padding,
            None,
            round_mode,
        )?;
        if out_h == 0 || out_w == 0 {
            return unsupported("output is empty");
        }

        let n_dims = kernel_size.len();
        let mut shape = x.shape()[..2].to_vec();
        let mut pads = Vec::new();
        for (dim, (out_size, start)) in [(out_h, pad_top), (out_w, pad_left)]
            .into_iter()
            .enumerate()
            .skip(2 - n_dims)
        {
            // Choose the end padding which gives the expected output size without rounding
            // it, as the ANE's rounding modes have restrictions.
            let padded_size = (out_size - 1) * strides_2d[dim] + kernel[dim];
            let end = padded_size.saturating_sub(in_size[dim] + start);
            shape.push(out_size);
            pads.extend([start, end]);
        }
        let (ceil_mode, kernel_sizes, pads, pad_type, strides) = (
            bool_arg(false),
            ints_arg(kernel_size),
            ints_arg(&pads),
            string_arg("custom"),
            ints_arg(strides),
        );
        let mut args = vec![
            ("ceil_mode", ceil_mode.as_str()),
            ("kernel_sizes", &kernel_sizes),
            ("pad", &pads),
            ("pad_type", &pad_type),
            ("strides", &strides),
            ("x", x.name()),
        ];
        args.extend(extra_args);
        Ok(self.op(kind, &shape, &args))
    }

    fn reduce(&mut self, op: &Reduce) -> Result<Var> {
        if op.noop_with_empty_axes {
            return unsupported("`noop_with_empty_axes` is not supported");
        }
        let x = self.float(0)?;
        let ndim = x.shape().len();
        let mut axes = match (self.optional_ints(1)?, op.axes) {
            (Some(axes), _) => ops::resolve_axes(ndim, axes.iter())?.to_vec(),
            (None, Some(axes)) => ops::resolve_axes(ndim, axes.iter())?.to_vec(),
            (None, None) => Vec::new(),
        };
        if axes.is_empty() {
            axes = (0..ndim).collect();
        }
        self.reduce_axes(op.kind, &x, &axes, op.keep_dims)
    }

    fn reduce_axes(&mut self, kind: &str, x: &Var, axes: &[usize], keep_dims: bool) -> Result<Var> {
        let shape: Vec<usize> = x
            .shape()
            .iter()
            .enumerate()
            .filter_map(|(dim, size)| match axes.contains(&dim) {
                true => keep_dims.then_some(1),
                false => Some(*size),
            })
            .collect();
        if shape.is_empty() || axes.is_empty() {
            return unsupported("unsupported axes");
        }
        Ok(self.op(
            kind,
            &shape,
            &[
                ("axes", &ints_arg(axes)),
                ("keep_dims", &bool_arg(keep_dims)),
                ("x", x.name()),
            ],
        ))
    }

    fn einsum(&mut self, op: &ops::Einsum) -> Result<Var> {
        let Some(einsum) = EinsumMatMul::new(&op.equation) else {
            return unsupported("equation is not supported");
        };
        let (x, y) = (self.float(0)?, self.float(1)?);
        if x.shape().len() != einsum.a_perm.len() || y.shape().len() != einsum.b_perm.len() {
            return unsupported("equation doesn't match input shapes");
        }
        let x = self.transpose(&x, Some(&einsum.a_perm))?;
        let y = self.transpose(&y, Some(&einsum.b_perm))?;
        let (batch, x_dims) = x.shape().split_at(einsum.n_batch);
        let (rows, x_sum) = x_dims.split_at(x_dims.len() - einsum.n_sum);
        let (y_batch, y_dims) = y.shape().split_at(einsum.n_batch);
        let (y_sum, cols) = y_dims.split_at(einsum.n_sum);
        if batch != y_batch || x_sum != y_sum {
            return unsupported("equation doesn't match input shapes");
        }
        let len = |dims: &[usize]| dims.iter().product::<usize>();
        let a = self.set_shape(&x, &[len(batch), len(rows), len(x_sum)])?;
        let b = self.set_shape(&y, &[len(batch), len(x_sum), len(cols)])?;
        let result = self.op(
            "matmul",
            &[len(batch), len(rows), len(cols)],
            &[
                ("transpose_x", &bool_arg(false)),
                ("transpose_y", &bool_arg(false)),
                ("x", a.name()),
                ("y", b.name()),
            ],
        );
        let result = self.set_shape(&result, &[batch, rows, cols].concat())?;
        self.transpose(&result, Some(&einsum.out_perm))
    }

    fn gemm(&mut self, op: &ops::Gemm) -> Result<Var> {
        let (mut x, weights) = (self.float(0)?, self.float(1)?);
        let (&[x_rows, x_cols], &[y_rows, y_cols]) = (x.shape(), weights.shape()) else {
            return unsupported("inputs are not matrices");
        };
        let flip = |rows, cols, flip| if flip { (cols, rows) } else { (rows, cols) };
        let (rows, depth) = flip(x_rows, x_cols, op.transpose_a);
        let (y_depth, cols) = flip(y_rows, y_cols, op.transpose_b);
        if depth != y_depth {
            return unsupported("incompatible shapes");
        }
        if op.alpha != 1. {
            x = self.scale(&x, op.alpha)?;
        }
        let result = self.op(
            "matmul",
            &[rows, cols],
            &[
                ("transpose_x", &bool_arg(op.transpose_a)),
                ("transpose_y", &bool_arg(op.transpose_b)),
                ("x", x.name()),
                ("y", weights.name()),
            ],
        );
        if self.input_id(2).is_none() || op.beta == 0. {
            return Ok(result);
        }
        let mut bias = self.float(2)?;
        if op.beta != 1. {
            bias = self.scale(&bias, op.beta)?;
        }
        let sum = self.binary("add", &result, &bias)?;
        if sum.shape() != result.shape() {
            return unsupported("bias has unsupported shape");
        }
        Ok(sum)
    }

    /// Compute `x * sigmoid(alpha * x)`.
    fn swish(&mut self, alpha: f32) -> Result<Var> {
        // Use `tanh` because it is more accurate. The error of the `silu` operation is up to
        // 0.015, and the compiler also uses it if the input is multiplied by its sigmoid.
        let x = self.float(0)?;
        let half = self.scale(&x, 0.5)?;
        let scaled = if alpha == 1. {
            half.clone()
        } else {
            self.scale(&half, alpha)?
        };
        let tanh = self.unary("tanh", &scaled, &[])?;
        let product = self.binary("mul", &half, &tanh)?;
        self.binary("add", &half, &product)
    }

    /// Normalize channels of an input to have a mean of zero and variance of one.
    fn instance_norm(&mut self, op: &ops::InstanceNormalization) -> Result<Var> {
        // The compiler rejects some shapes if the `instance_norm` operation is used, such as
        // [1, 512, 91].
        let (x, scale, bias) = (self.float(0)?, self.float(1)?, self.float(2)?);
        let ndim = x.shape().len();
        if ndim < 3 || scale.shape() != &x.shape()[1..2] || bias.shape() != &x.shape()[1..2] {
            return unsupported("input has unsupported shape");
        }
        let axes: Vec<usize> = (2..ndim).collect();
        let mean = self.reduce_axes("reduce_mean", &x, &axes, true)?;
        let centered = self.binary("sub", &x, &mean)?;
        let normalized = self.divide_by_rms(&centered, &axes, op.epsilon.unwrap_or(1e-5))?;

        let mut param_shape = vec![1; ndim - 1];
        param_shape[0] = x.shape()[1];
        let scale = self.set_shape(&scale, &param_shape)?;
        let bias = self.set_shape(&bias, &param_shape)?;
        let scaled = self.binary("mul", &normalized, &scale)?;
        self.binary("add", &scaled, &bias)
    }

    fn rms_norm(&mut self, op: &ops::RMSNormalization) -> Result<Var> {
        let x = self.float(0)?;
        let ndim = x.shape().len();
        let axis = ops::resolve_axis(ndim, op.axis)?;
        let axes: Vec<usize> = (axis..ndim).collect();
        let result = self.divide_by_rms(&x, &axes, op.epsilon.unwrap_or(1e-5))?;

        if self.input_id(1).is_none() {
            return Ok(result);
        }
        let scale = self.float(1)?;
        if scale.shape() != &x.shape()[axis..] {
            return unsupported("scale has unsupported shape");
        }
        self.binary("mul", &result, &scale)
    }

    /// Compute `x / sqrt(mean(x * x) + epsilon)`.
    fn divide_by_rms(&mut self, x: &Var, axes: &[usize], epsilon: f32) -> Result<Var> {
        // Divide the input by its largest value before squaring it, as squares of values
        // above 256 overflow. Using a divisor of at least `sqrt(epsilon)` means that epsilon
        // can be divided in the same way.
        let sqrt_epsilon = epsilon.sqrt().max(MIN_POSITIVE_F16);
        let abs = self.unary("abs", x, &[])?;
        let max = self.reduce_axes("reduce_max", &abs, axes, true)?;
        let divisor = self.unary("clip", &max, &[("alpha", sqrt_epsilon), ("beta", MAX_F16)])?;
        let scaled = self.binary("real_div", x, &divisor)?;
        let squares = self.unary("square", &scaled, &[])?;
        let mean = self.reduce_axes("reduce_mean", &squares, axes, true)?;

        let inverse = self.unary("inverse", &divisor, &[("epsilon", 0.)])?;
        let scaled_epsilon = self.scale(&inverse, sqrt_epsilon)?;
        let scaled_epsilon = self.unary("square", &scaled_epsilon, &[])?;
        let sum = self.binary("add", &mean, &scaled_epsilon)?;
        let norm = self.unary("sqrt", &sum, &[])?;
        self.binary("real_div", &scaled, &norm)
    }

    fn expand(&mut self) -> Result<Var> {
        let x = self.float(0)?;
        let shape = self.ints(1)?;
        let shape = expand_output_shape(x.shape(), &shape.as_slice().into())?;
        if shape.len() > MAX_DIMS || shape.contains(&0) {
            return unsupported("unsupported shape");
        }
        let mut padded = vec![1; shape.len() - x.shape().len()];
        padded.extend(x.shape());
        let x = self.set_shape(&x, &padded)?;
        let reps: Vec<usize> = shape
            .iter()
            .zip(&padded)
            .map(|(out_size, in_size)| out_size / in_size)
            .collect();
        Ok(self.op(
            "tile",
            &shape,
            &[("reps", &ints_arg(&reps)), ("x", x.name())],
        ))
    }

    fn gather(&mut self, op: &ops::Gather) -> Result<Var> {
        let x = self.float(0)?;
        let axis = ops::resolve_axis(x.shape().len(), op.axis)?;
        let size = x.shape()[axis];
        let indices = match self.input_id(1).and_then(|id| (self.host_values)(id)) {
            Some(ValueView::Int32Tensor(indices)) => indices,
            _ => return unsupported("expected integer indices"),
        };
        let mut shape = x.shape().to_vec();
        shape.splice(axis..axis + 1, indices.shape().iter().copied());

        // The ANE doesn't support selecting arbitrary elements, so slice each range of
        // consecutive indices.
        let mut selected: Vec<Range<usize>> = Vec::new();
        for index in indices.iter() {
            let index = ops::resolve_axis(size, *index as isize)?;
            match selected.last_mut() {
                Some(range) if range.end == index => range.end += 1,
                _ => selected.push(index..index + 1),
            }
            if selected.len() > MAX_GATHER_RANGES {
                return unsupported("too many ranges of indices");
            }
        }
        let mut ranges: Vec<_> = x.shape().iter().map(|size| (0..*size, 1)).collect();
        let slices = selected
            .into_iter()
            .map(|range| {
                ranges[axis].0 = range;
                self.slice_ranges(&x, &ranges)
            })
            .collect::<Result<Vec<_>>>()?;
        let result = match slices.as_slice() {
            [slice] => slice.clone(),
            _ => self.concat_vars(&slices, axis)?,
        };
        self.set_shape(&result, &shape)
    }

    fn pad(&mut self, op: &ops::Pad) -> Result<Var> {
        if !matches!(op.mode, ops::PadMode::Constant) || self.input_id(3).is_some() {
            return unsupported("padding mode is not supported");
        }
        let x = self.float(0)?;
        let padding = self.ints(1)?;
        if padding.len() != x.shape().len() * 2 {
            return unsupported("invalid padding length");
        }
        let (starts, ends) = padding.split_at(x.shape().len());
        let mut pads = Vec::new();
        for (start, end) in starts.iter().zip(ends) {
            let (Ok(start), Ok(end)) = (usize::try_from(*start), usize::try_from(*end)) else {
                return unsupported("negative padding is not supported");
            };
            pads.push((start, end));
        }
        let value = self.scalar(2, 0.)?;
        self.pad_constant(&x, &pads, value)
    }

    /// Add `value` before and after each dimension of `x`.
    ///
    /// `pads` contains the start and end padding for each dimension.
    fn pad_constant(&mut self, x: &Var, pads: &[(usize, usize)], value: f32) -> Result<Var> {
        let shape: Vec<usize> = x
            .shape()
            .iter()
            .zip(pads)
            .map(|(size, (start, end))| size + start + end)
            .collect();
        self.check_dim_sizes(&shape)?;
        let pads: Vec<usize> = pads
            .iter()
            .flat_map(|(start, end)| [*start, *end])
            .collect();
        let value = half_float_arg(value)?;
        Ok(self.op(
            "pad",
            &shape,
            &[
                ("constant_val", &value),
                ("mode", &string_arg("constant")),
                ("pad", &ints_arg(&pads)),
                ("x", x.name()),
            ],
        ))
    }

    fn resize(&mut self, op: &ops::Resize) -> Result<Var> {
        type Mode = ops::CoordTransformMode;

        let x = self.float(0)?;
        let scales = match self.input_id(2).and_then(|id| (self.host_values)(id)) {
            Some(ValueView::FloatTensor(scales)) if !scales.is_empty() => Some(scales.to_vec()),
            _ => None,
        };
        let geometry = match scales {
            Some(scales) => {
                calc_output_size(x.shape(), ops::ResizeTarget::Scales(scales[..].into()))?
            }
            None => {
                let sizes = self.ints(3)?;
                calc_output_size(x.shape(), ops::ResizeTarget::Sizes(sizes[..].into()))?
            }
        };
        let (&[batch, channels, in_h, in_w], &[out_batch, out_channels, out_h, out_w]) =
            (x.shape(), geometry.sizes.as_slice())
        else {
            return unsupported("resize is only supported for 4D inputs");
        };
        if [batch, channels] != [out_batch, out_channels] {
            return unsupported("only the last two dimensions can be resized");
        }
        if out_h == 0 || out_w == 0 {
            return unsupported("output is empty");
        }

        if matches!(op.mode, ops::ResizeMode::Nearest) {
            let [scale_h, scale_w] =
                [(2, in_h, out_h), (3, in_w, out_w)].map(|(axis, in_size, out_size)| {
                    // Only support repeating each element.
                    let scale = out_size / in_size;
                    let inv_scale = geometry.inv_scales[axis];
                    let coord = |i| {
                        let (nearest_mode, coord_mode) = (op.nearest_mode, op.coord_mode);
                        nearest_input_coord(
                            i,
                            inv_scale,
                            nearest_mode,
                            coord_mode,
                            in_size,
                            out_size,
                        )
                    };
                    let is_repeat = out_size.is_multiple_of(in_size)
                        && (0..out_size).all(|i| coord(i) == i / scale);
                    is_repeat.then_some(scale)
                });
            let (Some(scale_h), Some(scale_w)) = (scale_h, scale_w) else {
                return unsupported("nearest resize is only supported for integer scales");
            };
            return Ok(self.op(
                "upsample_nearest_neighbor",
                &geometry.sizes,
                &[
                    ("scale_factor_height", &int_arg(scale_h)),
                    ("scale_factor_width", &int_arg(scale_w)),
                    ("x", x.name()),
                ],
            ));
        }

        for (axis, in_size, out_size) in [(2, in_h, out_h), (3, in_w, out_w)] {
            // The ANE calculates scales from the sizes.
            let inv_scale = in_size as f32 / out_size as f32;
            if (geometry.inv_scales[axis] - inv_scale).abs() > inv_scale * 1e-5
                && !matches!(op.coord_mode, Mode::AlignCorners)
            {
                return unsupported("output size is not a multiple of the scale");
            }
            if out_size == 1 && in_size != 1 && !matches!(op.coord_mode, Mode::HalfPixel) {
                return unsupported("coordinate mode is not supported if output size is one");
            }
        }
        let sampling_mode = match op.coord_mode {
            Mode::HalfPixel | Mode::PytorchHalfPixel => "UNALIGN_CORNERS",
            Mode::Asymmetric => "DEFAULT",
            Mode::AlignCorners => "STRICT_ALIGN_CORNERS",
        };
        Ok(self.op(
            "resize_bilinear",
            &geometry.sizes,
            &[
                ("sampling_mode", &string_arg(sampling_mode)),
                ("target_size_height", &int_arg(out_h)),
                ("target_size_width", &int_arg(out_w)),
                ("x", x.name()),
            ],
        ))
    }

    fn layer_norm(&mut self, op: &ops::LayerNormalization) -> Result<Var> {
        let x = self.float(0)?;
        let ndim = x.shape().len();
        let axis = ops::resolve_axis(ndim, op.axis)?;
        let axes: Vec<usize> = (axis..ndim).collect();

        // Avoid rounding epsilon to zero, as this could cause division by zero.
        let epsilon = half_float_arg(op.epsilon.unwrap_or(1e-5).max(MIN_POSITIVE_F16))?;

        let axes = ints_arg(&axes);
        let mut args = vec![
            ("axes", axes.as_str()),
            ("epsilon", &epsilon),
            ("x", x.name()),
        ];
        let mut params = Vec::new();
        for (index, name) in [(1, "gamma"), (2, "beta")] {
            if self.input_id(index).is_some() {
                let param = self.float(index)?;
                if param.shape() != &x.shape()[axis..] {
                    return unsupported("scale or bias has unsupported shape");
                }
                params.push((name, param));
            }
        }
        args.extend(params.iter().map(|(name, param)| (*name, param.name())));
        Ok(self.op("layer_norm", x.shape(), &args))
    }

    fn reshape(&mut self, op: &ops::Reshape) -> Result<Var> {
        let x = self.float(0)?;
        let shape = self.ints(1)?;
        let shape = resolve_shape(
            x.shape(),
            &NdTensorView::from_data([shape.len()], shape.as_slice()),
            op.allow_zero,
        )?;
        if shape.len() > MAX_DIMS {
            let kept_dims: Vec<usize> = shape.iter().copied().filter(|size| *size != 1).collect();
            let result = self.set_shape(&x, &kept_dims)?;
            self.large_shape = Some(shape.to_vec());
            return Ok(result);
        }
        self.set_shape(&x, &shape)
    }

    /// Change the shape of `x` without changing the order of its elements.
    fn set_shape(&mut self, x: &Var, shape: &[usize]) -> Result<Var> {
        if shape.is_empty() || shape.len() > MAX_DIMS || shape.iter().product::<usize>() != x.len()
        {
            return unsupported("unsupported shape");
        }
        Ok(self.op(
            "reshape",
            shape,
            &[("shape", &ints_arg(shape)), ("x", x.name())],
        ))
    }

    fn squeeze(&mut self) -> Result<Var> {
        let x = self.float(0)?;
        let axes = match self.optional_ints(1)? {
            Some(axes) => ops::resolve_axes(x.shape().len(), axes.iter())?.to_vec(),
            None => (0..x.shape().len())
                .filter(|dim| x.shape()[*dim] == 1)
                .collect(),
        };
        if axes.iter().any(|axis| x.shape()[*axis] != 1) {
            return unsupported("axis doesn't have a size of one");
        }
        let shape: Vec<usize> = (0..x.shape().len())
            .filter(|dim| !axes.contains(dim))
            .map(|dim| x.shape()[dim])
            .collect();
        self.set_shape(&x, &shape)
    }

    fn unsqueeze(&mut self) -> Result<Var> {
        let x = self.float(0)?;
        let axes = self.ints(1)?;
        let resolved = ops::resolve_axes(x.shape().len() + axes.len(), axes.iter())?;
        if resolved.len() != axes.len() {
            return unsupported("axes are not unique");
        }
        let mut shape = x.shape().to_vec();
        for axis in resolved {
            shape.insert(axis, 1);
        }
        self.set_shape(&x, &shape)
    }

    fn concat(&mut self, op: &ops::Concat) -> Result<Var> {
        let xs = (0..self.op_node.input_ids().len())
            .map(|index| self.float(index))
            .collect::<Result<Vec<_>>>()?;
        let Some(first) = xs.first() else {
            return unsupported("missing input");
        };
        let axis = ops::resolve_axis(first.shape().len(), op.axis)?;
        self.concat_vars(&xs, axis)
    }

    /// Concatenate `xs`, which must not be empty.
    fn concat_vars(&mut self, xs: &[Var], axis: usize) -> Result<Var> {
        let mut shape = xs[0].shape().to_vec();
        shape[axis] = 0;
        for x in xs {
            let compatible = x.shape().len() == shape.len()
                && (0..shape.len()).all(|dim| dim == axis || x.shape()[dim] == shape[dim]);
            if !compatible {
                return unsupported("incompatible shapes");
            }
            shape[axis] += x.shape()[axis];
        }
        let names: Vec<&str> = xs.iter().map(|x| x.name()).collect();
        Ok(self.op(
            "concat",
            &shape,
            &[
                ("axis", &int_arg(axis)),
                ("interleave", &bool_arg(false)),
                ("values", &format!("({})", names.join(", "))),
            ],
        ))
    }

    /// Select elements from each dimension of `x`.
    ///
    /// `ranges` contains the range and step for each dimension. The ranges must be in
    /// bounds.
    fn slice_ranges(&mut self, x: &Var, ranges: &[(Range<usize>, usize)]) -> Result<Var> {
        let shape: Vec<usize> = ranges
            .iter()
            .map(|(range, step)| range.len().div_ceil(*step))
            .collect();
        if shape.contains(&0) {
            return unsupported("output is empty");
        }
        let begin: Vec<usize> = ranges.iter().map(|(range, _)| range.start).collect();
        let end: Vec<usize> = ranges.iter().map(|(range, _)| range.end).collect();
        let stride: Vec<usize> = ranges.iter().map(|(_, step)| *step).collect();
        Ok(self.op(
            "slice_by_index",
            &shape,
            &[
                ("begin", &ints_arg(&begin)),
                ("end", &ints_arg(&end)),
                ("stride", &ints_arg(&stride)),
                ("x", x.name()),
            ],
        ))
    }

    fn slice(&mut self) -> Result<Var> {
        let x = self.float(0)?;
        let (starts, ends) = (self.ints(1)?, self.ints(2)?);
        let (axes, steps) = (self.optional_ints(3)?, self.optional_ints(4)?);
        let ranges = slice_ranges(
            x.shape(),
            &starts.as_slice().into(),
            &ends.as_slice().into(),
            axes.as_ref().map(|axes| axes.as_slice().into()).as_ref(),
            steps.as_ref().map(|steps| steps.as_slice().into()).as_ref(),
        )?;
        let ranges = ranges
            .into_iter()
            .zip(x.shape())
            .map(|(range, size)| match usize::try_from(range.step()) {
                Ok(step) => Ok((range.resolve_clamped(*size), step)),
                Err(_) => unsupported("negative steps are not supported"),
            })
            .collect::<Result<Vec<_>>>()?;
        self.slice_ranges(&x, &ranges)
    }

    fn split(&mut self, op: &ops::Split) -> Result<Vec<Var>> {
        let n_outputs = self.op_node.output_ids().len();
        if op
            .num_outputs
            .is_some_and(|num_outputs| num_outputs as usize != n_outputs)
        {
            return unsupported("some outputs are unused");
        }
        let x = self.float(0)?;
        let axis = ops::resolve_axis(x.shape().len(), op.axis)?;
        let sizes = self.optional_ints(1)?;
        let sizes = match &sizes {
            Some(sizes) => SplitSizes::from(sizes.as_slice()),
            None => SplitSizes::NumSplits(n_outputs as u32),
        };
        let split_ranges = sizes.get_ranges(x.shape(), axis)?;
        if split_ranges.len() < n_outputs {
            return unsupported("too few split sizes");
        }
        let mut ranges: Vec<_> = x.shape().iter().map(|size| (0..*size, 1)).collect();
        split_ranges
            .into_iter()
            .take(n_outputs)
            .map(|range| {
                ranges[axis].0 = range;
                self.slice_ranges(&x, &ranges)
            })
            .collect()
    }
}
