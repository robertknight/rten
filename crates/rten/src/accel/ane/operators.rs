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

use crate::accel::{HostValues, RunOpError};
use crate::graph::{Constant, Graph, NodeId, OperatorNode, TypedConstant};
use crate::operator::Operator;
use crate::ops::binary_elementwise::broadcast_shapes;
use crate::ops::layout::resolve_shape;
use crate::ops::pooling::{RoundMode, calc_output_size_and_padding};
use crate::ops::resize::calc_output_size;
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

/// Largest finite half precision value.
const MAX_F16: f32 = 65504.;

type Result<T> = std::result::Result<T, RunOpError>;

fn unsupported<T>(reason: &'static str) -> Result<T> {
    Err(RunOpError::unsupported(reason))
}

/// Describes when it is worthwhile to run an operator on the ANE.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum OpSupport {
    /// The operator is only worth running on the ANE as part of a program which computes
    /// one of its inputs.
    Light,

    /// The operator does enough work to start a new program.
    Heavy,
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
        || op.downcast_ref::<ops::LayerNormalization>().is_some()
    {
        (3, 1)
    } else if let Some(softmax) = op.downcast_ref::<ops::Softmax>() {
        is(!softmax.flush_nans_to_zero)?;
        (1, 1)
    } else if let Some(softmax) = op.downcast_ref::<ops::AddSoftmax>() {
        is(!softmax.flush_nans_to_zero)?;
        (2, 2)
    } else if let Some(resize) = op.downcast_ref::<ops::Resize>() {
        is(matches!(resize.mode, ops::ResizeMode::Linear))?;
        (1, 1)
    } else if op.downcast_ref::<ops::Reshape>().is_some()
        || op.downcast_ref::<ops::Transpose>().is_some()
        || op.downcast_ref::<ops::Gelu>().is_some()
        || op.downcast_ref::<ops::MaxPool>().is_some()
        || op.downcast_ref::<ops::Neg>().is_some()
        || op.downcast_ref::<ops::Relu>().is_some()
        || op.downcast_ref::<ops::Slice>().is_some()
        || op.downcast_ref::<ops::Split>().is_some()
        || op.downcast_ref::<ops::Squeeze>().is_some()
        || op.downcast_ref::<ops::Unsqueeze>().is_some()
    {
        (1, 1)
    } else if op.downcast_ref::<ops::Concat>().is_some() {
        let n_inputs = op_node.input_ids().len();
        (n_inputs, n_inputs)
    } else if binary_op(op).is_some() {
        (2, 2)
    } else {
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

    let min_weights = if unwrapped.is_matmul() {
        MIN_HEAVY_WEIGHTS
    } else if op.downcast_ref::<ops::Conv>().is_some() {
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
    } else {
        None
    }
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

/// Operators which will be compiled into a program.
#[derive(Default)]
pub struct Recording {
    builder: Builder,
    inputs: Vec<Input>,

    /// Outputs of operators which are still needed.
    outputs: FxHashMap<NodeId, Var>,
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
        };
        match recorder.record() {
            Ok(vars) => {
                for (id, var) in op_node.output_ids().iter().zip(vars) {
                    if let Some(id) = id {
                        self.outputs.insert(*id, var);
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
    pub fn output(&self, id: NodeId) -> Option<&Var> {
        self.outputs.get(&id)
    }

    /// Return the outputs of operators that are still needed, in a consistent order.
    pub fn outputs(&self) -> Vec<(NodeId, Var)> {
        let mut outputs: Vec<_> = self
            .outputs
            .iter()
            .map(|(id, var)| (*id, var.clone()))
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
}

impl OpRecorder<'_, '_> {
    fn input_id(&self, index: usize) -> Option<NodeId> {
        self.op_node.input_ids().get(index).copied().flatten()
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
        if let Some(var) = self.recording.outputs.get(&id) {
            return Ok(var.clone());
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

    fn binary(&mut self, kind: &str, x: &Var, y: &Var) -> Result<Var> {
        let Some(shape) = broadcast_shapes(x.shape(), y.shape()) else {
            return unsupported("incompatible shapes");
        };
        Ok(self.op(kind, &shape, &[("x", x.name()), ("y", y.name())]))
    }

    /// Multiply `x` by a scalar.
    fn scale(&mut self, x: &Var, factor: f32) -> Result<Var> {
        let factor = float_arg(factor)
            .ok_or_else(|| RunOpError::unsupported("factor is too large for half precision"))?;
        Ok(self.op("mul", x.shape(), &[("x", x.name()), ("y", &factor)]))
    }

    /// Record the operator and return its outputs.
    fn record(&mut self) -> Result<Vec<Var>> {
        match self.unwrapped.op.downcast_ref::<ops::Split>() {
            Some(op) => self.split(op),
            None => Ok(vec![self.record_one_output()?]),
        }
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
        } else if op.downcast_ref::<ops::AddSoftmax>().is_some() {
            let (x, mask) = (self.float(0)?, self.float(1)?);
            let sum = self.binary("add", &x, &mask)?;
            self.softmax(&sum, -1)
        } else if let Some(op) = op.downcast_ref::<ops::Reshape>() {
            self.reshape(op)
        } else if let Some(op) = op.downcast_ref::<ops::Transpose>() {
            let x = self.float(0)?;
            self.transpose(&x, op.perm.as_deref())
        } else if let Some(op) = op.downcast_ref::<ops::Gelu>() {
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
        } else if op.downcast_ref::<ops::Relu>().is_some() {
            let x = self.float(0)?;
            Ok(self.op("relu", x.shape(), &[("x", x.name())]))
        } else if op.downcast_ref::<ops::Neg>().is_some() {
            let x = self.float(0)?;
            self.scale(&x, -1.)
        } else if let Some(op) = op.downcast_ref::<ops::MaxPool>() {
            self.max_pool(op)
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

        let (dilations, groups, pads, pad_type, strides) = (
            ints_arg(&op.dilations),
            int_arg(op.groups),
            ints_arg(&pads),
            string_arg("custom"),
            ints_arg(&op.strides),
        );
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
        let mut args = vec![
            ("dilations", dilations.as_str()),
            ("groups", &groups),
            ("pad", &pads),
            ("pad_type", &pad_type),
            ("strides", &strides),
            ("weight", weights.name()),
            ("x", x.name()),
        ];
        if let Some(bias) = &bias {
            args.push(("bias", bias.name()));
        }
        Ok(self.op("conv", &shape, &args))
    }

    fn max_pool(&mut self, op: &ops::MaxPool) -> Result<Var> {
        let x = self.float(0)?;
        // Treat 1D inputs as images with a height of one.
        let (in_size, kernel, strides, padding) =
            match (x.shape(), op.kernel_size.as_slice(), op.strides.as_slice()) {
                (&[_, _, w], &[kernel_w], &[stride_w]) => (
                    [1, w],
                    [1, kernel_w],
                    [1, stride_w],
                    op.padding.expand_1d_to_2d()?,
                ),
                (&[_, _, h, w], &[kernel_h, kernel_w], &[stride_h, stride_w]) => (
                    [h, w],
                    [kernel_h, kernel_w],
                    [stride_h, stride_w],
                    op.padding.clone(),
                ),
                _ => return unsupported("input has unsupported shape"),
            };
        let round_mode = if op.ceil_mode {
            RoundMode::Ceil
        } else {
            RoundMode::Floor
        };
        let (out_h, out_w, [pad_top, pad_left, _, _]) = calc_output_size_and_padding(
            in_size.into(),
            kernel.into(),
            strides.into(),
            padding,
            None,
            round_mode,
        )?;
        if out_h == 0 || out_w == 0 {
            return unsupported("output is empty");
        }

        let n_dims = op.kernel_size.len();
        let mut shape = x.shape()[..2].to_vec();
        let mut pads = Vec::new();
        for (dim, (out_size, start)) in [(out_h, pad_top), (out_w, pad_left)]
            .into_iter()
            .enumerate()
            .skip(2 - n_dims)
        {
            // Choose the end padding which gives the expected output size without rounding
            // it, as the ANE's rounding modes have restrictions.
            let padded_size = (out_size - 1) * strides[dim] + kernel[dim];
            let end = padded_size.saturating_sub(in_size[dim] + start);
            shape.push(out_size);
            pads.extend([start, end]);
        }
        Ok(self.op(
            "max_pool",
            &shape,
            &[
                ("ceil_mode", &bool_arg(false)),
                ("kernel_sizes", &ints_arg(&op.kernel_size)),
                ("pad", &ints_arg(&pads)),
                ("pad_type", &string_arg("custom")),
                ("strides", &ints_arg(&op.strides)),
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
            return unsupported("linear resize is only supported for 4D inputs");
        };
        if [batch, channels] != [out_batch, out_channels] {
            return unsupported("only the last two dimensions can be resized");
        }
        if out_h == 0 || out_w == 0 {
            return unsupported("output is empty");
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
        let min_positive = 2f32.powi(-24);
        let epsilon = float_arg(op.epsilon.unwrap_or(1e-5).max(min_positive))
            .ok_or_else(|| RunOpError::unsupported("epsilon is too large"))?;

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
        let mut shape = first.shape().to_vec();
        let axis = ops::resolve_axis(shape.len(), op.axis)?;
        shape[axis] = 0;
        for x in &xs {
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
