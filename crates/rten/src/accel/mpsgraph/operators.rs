//! Converts operators to operations in an MPSGraph graph.

use std::ops::Range;

use rten_mpsgraph::{
    BinaryOp, ConvParams, Graph as MpsGraph, GruDirection, Op, PoolKind, PoolParams, Precision,
    ReduceOp, ResizeMode, UnaryOp, Var,
};
use rten_tensor::prelude::*;
use rten_tensor::{NdTensorView, Tensor};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::accel::einsum::EinsumMatMul;
use crate::accel::support::OpSupport;
use crate::accel::{HostValues, RunOpError};
use crate::graph::{Graph, NodeId, OperatorNode, TypedConstant};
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

/// Matrix multiplications with at least this many weights are worth running.
const MIN_HEAVY_WEIGHTS: usize = 1 << 16;

/// Convolutions with at least this many weights are worth running.
///
/// This is smaller than [`MIN_HEAVY_WEIGHTS`] because each weight is usually used many
/// more times.
const MIN_HEAVY_CONV_WEIGHTS: usize = 1 << 14;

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
}

/// Check whether an operator is supported.
///
/// Recording a supported operator can still fail, if the shapes of its inputs are not
/// supported.
pub fn check_op(graph: &Graph, op_node: &OperatorNode, precision: Precision) -> Result<OpSupport> {
    let unwrapped = UnwrappedOp::new(op_node.operator());
    let op = unwrapped.op;
    let is = |supported| {
        if supported {
            Ok(())
        } else {
            unsupported("options not supported")
        }
    };
    macro_rules! is_any {
        ($($op:ident),*) => { $(op.downcast_ref::<ops::$op>().is_some())||* };
    }

    // Number of inputs which contain floats
    let n_floats = if let Some(gru) = op.downcast_ref::<ops::GRU>() {
        is(gru.linear_before_reset)?;
        is(!matches!(op_node.input_ids().get(4), Some(Some(_))))?;
        4
    } else if let Some(einsum) = op.downcast_ref::<ops::Einsum>() {
        is(EinsumMatMul::new(&einsum.equation).is_some())?;
        2
    } else if let Some(softmax) = op.downcast_ref::<ops::Softmax>() {
        is(!softmax.flush_nans_to_zero)?;
        1
    } else if let Some(softmax) = op.downcast_ref::<ops::AddSoftmax>() {
        is(!softmax.flush_nans_to_zero)?;
        2
    } else if unwrapped.is_matmul()
        || is_any!(
            Conv,
            ConvTranspose,
            Gemm,
            InstanceNormalization,
            LayerNormalization,
            RMSNormalization
        )
    {
        3
    } else if unary_op(op, precision).is_some()
        || reduce_op(op).is_some()
        || is_any!(
            AveragePool,
            Clip,
            Expand,
            Flatten,
            Gather,
            Gelu,
            GlobalAveragePool,
            HardSigmoid,
            HardSwish,
            LeakyRelu,
            LogSoftmax,
            MaxPool,
            Pad,
            Reshape,
            Resize,
            Silu,
            Slice,
            Split,
            Squeeze,
            Swish,
            Tile,
            Transpose,
            Unsqueeze
        )
    {
        1
    } else if is_any!(Concat) {
        op_node.input_ids().len()
    } else if binary_op(op).is_some() {
        is(op_node.input_ids().len() == 2)?;
        2
    } else {
        return unsupported("operator not supported");
    };

    let constant = |id: NodeId| graph.get_node(id).and_then(|node| node.as_constant());
    let mut has_variable = false;
    for id in op_node.input_ids().iter().take(n_floats).flatten() {
        let dtype = graph.get_node(*id).and_then(|node| node.dtype());
        if dtype != Some(ValueType::Tensor(DataType::Float)) {
            return unsupported("input doesn't contain floats");
        }
        match constant(*id).and_then(TypedConstant::<f32>::as_typed_view) {
            Some(value) => {
                if value.is_empty() {
                    return unsupported("constant is empty");
                }
                if precision == Precision::Half && !value.iter().all(|x| x.abs() <= MAX_F16) {
                    return unsupported("constant is too large for half precision");
                }
            }
            None => has_variable = true,
        }
    }
    if !has_variable {
        return unsupported("all inputs are constant");
    }

    let min_weights = if unwrapped.is_matmul() || is_any!(Gemm, GRU) {
        MIN_HEAVY_WEIGHTS
    } else if is_any!(Conv, ConvTranspose) {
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

/// Return the operation which is equivalent to a binary operator.
fn binary_op(op: &dyn Operator) -> Option<BinaryOp> {
    macro_rules! find {
        ($($name:ident),*) => {
            $(if op.downcast_ref::<ops::$name>().is_some() {
                return Some(BinaryOp::$name);
            })*
        };
    }
    find!(Add, Div, Max, Min, Mul, Pow, Sub);
    None
}

/// Return the operation which is equivalent to an operator with one input.
fn unary_op(op: &dyn Operator, precision: Precision) -> Option<UnaryOp> {
    macro_rules! find {
        ($($name:ident),*) => {
            $(if op.downcast_ref::<ops::$name>().is_some() {
                return Some(UnaryOp::$name);
            })*
        };
    }
    find!(
        Abs, Ceil, Erf, Exp, Floor, Log, Neg, Reciprocal, Relu, Sigmoid, Sqrt, Tanh
    );
    // The arguments of these can be large when they are used to encode positions, which
    // makes the results inaccurate in half precision.
    if precision == Precision::Single {
        find!(Cos, Sin);
    }
    None
}

#[derive(Copy, Clone, PartialEq)]
enum ReduceKind {
    L2,
    Max,
    Mean,
    Min,
    Sum,
}

/// A reduction over some of an input's dimensions.
struct Reduce<'a> {
    kind: ReduceKind,
    axes: Option<&'a [i32]>,
    keep_dims: bool,
    noop_with_empty_axes: bool,
}

fn reduce_op(op: &dyn Operator) -> Option<Reduce<'_>> {
    macro_rules! reduce {
        ($op:ty, $kind:expr) => {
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
    reduce!(ops::ReduceL2, ReduceKind::L2);
    reduce!(ops::ReduceMax, ReduceKind::Max);
    reduce!(ops::ReduceMean, ReduceKind::Mean);
    reduce!(ops::ReduceMin, ReduceKind::Min);
    reduce!(ops::ReduceSum, ReduceKind::Sum);
    None
}

/// An input of a [`Recording`].
struct Input {
    id: NodeId,
    var: Var,
    data: Tensor,
}

/// Operators which will be compiled into a program.
pub struct Recording {
    graph: MpsGraph,
    precision: Precision,
    inputs: Vec<Input>,

    /// Constants which have been added to the graph.
    weights: FxHashMap<NodeId, Var>,

    /// Outputs of operators which are still needed.
    outputs: FxHashMap<NodeId, Var>,
    n_ops: usize,
}

/// The parts of a [`Recording`] which are needed to run it.
pub struct Recorded {
    pub graph: MpsGraph,

    /// Values of the graph's inputs.
    pub inputs: Vec<Tensor>,

    /// Outputs which are still needed.
    pub outputs: Vec<(NodeId, Var)>,
    pub n_ops: usize,
}

impl Recording {
    pub fn new(precision: Precision) -> Self {
        Recording {
            graph: MpsGraph::new(),
            precision,
            inputs: Vec::new(),
            weights: FxHashMap::default(),
            outputs: FxHashMap::default(),
            n_ops: 0,
        }
    }

    /// Add an operator to the graph.
    ///
    /// `weights` contains the IDs of constants which can be referred to by the graph. The
    /// values of other inputs which are in the CPU's memory are copied.
    pub fn record(
        &mut self,
        op_node: &OperatorNode,
        weights: &FxHashSet<NodeId>,
        host_values: &HostValues,
    ) -> Result<()> {
        let n_nodes = self.graph.len();
        let n_inputs = self.inputs.len();
        let unwrapped = UnwrappedOp::new(op_node.operator());
        let mut recorder = OpRecorder {
            recording: self,
            op_node,
            unwrapped: &unwrapped,
            weights,
            host_values,
            new_weights: Vec::new(),
        };
        let result = recorder.record();
        let new_weights = std::mem::take(&mut recorder.new_weights);
        match result {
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
                self.graph.truncate(n_nodes);
                self.inputs.truncate(n_inputs);
                for id in new_weights {
                    self.weights.remove(&id);
                }
                Err(err)
            }
        }
    }

    /// Return the output of an operator, if it is still needed.
    pub fn output(&self, id: NodeId) -> Option<&Var> {
        self.outputs.get(&id)
    }

    /// Remove an output which is no longer needed.
    pub fn remove_output(&mut self, id: NodeId) {
        self.outputs.remove(&id);
    }

    pub fn finish(self) -> Recorded {
        let mut outputs: Vec<_> = self.outputs.into_iter().collect();
        // Use a consistent order, so that the program can be found when it is next needed.
        outputs.sort_by_key(|(id, _)| *id);
        Recorded {
            graph: self.graph,
            inputs: self.inputs.into_iter().map(|input| input.data).collect(),
            outputs,
            n_ops: self.n_ops,
        }
    }
}

/// Adds one operator to a [`Recording`].
struct OpRecorder<'a, 'v> {
    recording: &'a mut Recording,
    op_node: &'a OperatorNode,
    unwrapped: &'a UnwrappedOp<'a>,
    weights: &'a FxHashSet<NodeId>,
    host_values: &'a HostValues<'v>,

    /// Constants which were added to the graph by this operator.
    new_weights: Vec<NodeId>,
}

impl OpRecorder<'_, '_> {
    fn input_id(&self, index: usize) -> Option<NodeId> {
        self.op_node.input_ids().get(index).copied().flatten()
    }

    fn op(&mut self, op: Op, inputs: &[&Var], shape: &[usize]) -> Var {
        self.recording.graph.op(op, inputs, shape)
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
        let recording = &mut *self.recording;
        if let Some(var) = recording
            .outputs
            .get(&id)
            .or_else(|| recording.weights.get(&id))
        {
            return Ok(var.clone());
        }
        if let Some(input) = recording.inputs.iter().find(|input| input.id == id) {
            return Ok(input.var.clone());
        }

        let Some(ValueView::FloatTensor(value)) = (self.host_values)(id) else {
            return unsupported("expected float input");
        };
        if value.is_empty() {
            return unsupported("input is empty");
        }
        if self.weights.contains(&id) {
            // MPSGraph doesn't support tensors without any dimensions.
            let shape = match value.shape() {
                [] => &[1],
                shape => shape,
            };
            let var = recording.graph.op(Op::Weight(id.as_u32()), &[], shape);
            recording.weights.insert(id, var.clone());
            self.new_weights.push(id);
            return Ok(var);
        }
        if value.ndim() == 0 {
            return unsupported("input is a scalar");
        }
        let var = recording.graph.input(value.shape());
        recording.inputs.push(Input {
            id,
            var: var.clone(),
            data: value.to_tensor(),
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
        Ok(self.op(Op::Transpose { perm }, &[x], &shape))
    }

    fn unary(&mut self, op: UnaryOp, x: &Var) -> Var {
        self.op(Op::Unary(op), &[x], x.shape())
    }

    fn binary(&mut self, op: BinaryOp, x: &Var, y: &Var) -> Result<Var> {
        let Some(shape) = broadcast_shapes(x.shape(), y.shape()) else {
            return unsupported("incompatible shapes");
        };
        Ok(self.op(Op::Binary(op), &[x, y], &shape))
    }

    /// Apply a binary operation to `x` and a scalar.
    fn binary_scalar(&mut self, op: BinaryOp, x: &Var, y: f32) -> Var {
        // Scalars must have a shape of `[1]`. MPSGraph combines operations that look like
        // attention, but then fails to compile the result, which ends the process, if the
        // scale has more dimensions (macOS 27.3).
        let y = self.op(Op::Scalar(y), &[], &[1]);
        self.op(Op::Binary(op), &[x, &y], x.shape())
    }

    /// Multiply `x` by a scalar.
    fn scale(&mut self, x: &Var, factor: f32) -> Var {
        self.binary_scalar(BinaryOp::Mul, x, factor)
    }

    fn clamp(&mut self, x: &Var, min: Option<f32>, max: Option<f32>) -> Var {
        let mut x = x.clone();
        if let Some(min) = min {
            x = self.binary_scalar(BinaryOp::Max, &x, min);
        }
        if let Some(max) = max {
            x = self.binary_scalar(BinaryOp::Min, &x, max);
        }
        x
    }

    /// Compute `clamp(alpha * x + beta, 0, 1)`.
    fn hard_sigmoid(&mut self, x: &Var, alpha: f32, beta: f32) -> Var {
        let scaled = self.scale(x, alpha);
        let sum = self.binary_scalar(BinaryOp::Add, &scaled, beta);
        self.clamp(&sum, Some(0.), Some(1.))
    }

    /// Record the operator and return its outputs.
    fn record(&mut self) -> Result<Vec<Var>> {
        let op = self.unwrapped.op;
        if let Some(op) = op.downcast_ref::<ops::Split>() {
            self.split(op)
        } else if let Some(op) = op.downcast_ref::<ops::GRU>() {
            self.gru(op)
        } else {
            Ok(vec![self.record_one_output()?])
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
        } else if let Some(op) = op.downcast_ref::<ops::LogSoftmax>() {
            self.log_softmax(op.axis)
        } else if op.downcast_ref::<ops::AddSoftmax>().is_some() {
            let (x, mask) = (self.float(0)?, self.float(1)?);
            let sum = self.binary(BinaryOp::Add, &x, &mask)?;
            self.softmax(&sum, -1)
        } else if let Some(op) = op.downcast_ref::<ops::Reshape>() {
            self.reshape(op)
        } else if let Some(op) = op.downcast_ref::<ops::Transpose>() {
            let x = self.float(0)?;
            self.transpose(&x, op.perm.as_deref())
        } else if let Some(op) = op.downcast_ref::<ops::Gelu>() {
            self.gelu(op.approximate)
        } else if let Some(kind) = unary_op(op, self.recording.precision) {
            let x = self.float(0)?;
            Ok(self.unary(kind, &x))
        } else if let Some(op) = reduce_op(op) {
            self.reduce(&op)
        } else if op.downcast_ref::<ops::Clip>().is_some() {
            let x = self.float(0)?;
            let min = self.input_id(1).map(|_| self.scalar(1, 0.)).transpose()?;
            let max = self.input_id(2).map(|_| self.scalar(2, 0.)).transpose()?;
            Ok(self.clamp(&x, min, max))
        } else if let Some(op) = op.downcast_ref::<ops::HardSigmoid>() {
            let x = self.float(0)?;
            Ok(self.hard_sigmoid(&x, op.alpha, op.beta))
        } else if op.downcast_ref::<ops::HardSwish>().is_some() {
            let x = self.float(0)?;
            let scale = self.hard_sigmoid(&x, 1. / 6., 0.5);
            self.binary(BinaryOp::Mul, &x, &scale)
        } else if let Some(op) = op.downcast_ref::<ops::LeakyRelu>() {
            let x = self.float(0)?;
            Ok(self.op(Op::LeakyRelu { alpha: op.alpha }, &[&x], x.shape()))
        } else if op.downcast_ref::<ops::Silu>().is_some() {
            self.swish(1.)
        } else if let Some(op) = op.downcast_ref::<ops::Swish>() {
            self.swish(op.alpha)
        } else if let Some(op) = op.downcast_ref::<ops::AveragePool>() {
            if op.count_include_pad && op.ceil_mode {
                return unsupported("ceil mode is not supported if padding is included");
            }
            let kind = PoolKind::Average {
                include_padding: op.count_include_pad,
            };
            let (kernel, strides) = (&op.kernel_size, &op.strides);
            self.pool(kind, kernel, &op.padding, strides, op.ceil_mode)
        } else if op.downcast_ref::<ops::GlobalAveragePool>().is_some() {
            let x = self.float(0)?;
            let axes: Vec<usize> = (2..x.shape().len()).collect();
            Ok(self.reduce_axes(ReduceOp::Mean, &x, &axes))
        } else if let Some(op) = op.downcast_ref::<ops::MaxPool>() {
            let (kernel, strides) = (&op.kernel_size, &op.strides);
            self.pool(PoolKind::Max, kernel, &op.padding, strides, op.ceil_mode)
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
        } else if op.downcast_ref::<ops::Tile>().is_some() {
            self.tile()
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
        Ok(self.op(Op::Softmax { axis }, &[x], x.shape()))
    }

    fn log_softmax(&mut self, axis: isize) -> Result<Var> {
        let x = self.float(0)?;
        let axis = ops::resolve_axis(x.shape().len(), axis)?;

        // Don't use the logarithm of the softmax, because small probabilities are rounded to
        // zero in half precision. Subtract the maximum so that `exp` doesn't overflow.
        let max = self.reduce_axes(ReduceOp::Max, &x, &[axis]);
        let x = self.binary(BinaryOp::Sub, &x, &max)?;
        let exp = self.unary(UnaryOp::Exp, &x);
        let sum = self.reduce_axes(ReduceOp::Sum, &exp, &[axis]);
        let log_sum = self.unary(UnaryOp::Log, &sum);
        self.binary(BinaryOp::Sub, &x, &log_sum)
    }

    fn gelu(&mut self, approximate: bool) -> Result<Var> {
        let x = self.float(0)?;
        let scaled = if approximate {
            // sqrt(2 / pi) * (x + 0.044715 * x^3)
            let square = self.unary(UnaryOp::Square, &x);
            let scaled = self.scale(&square, 0.044715);
            let sum = self.binary_scalar(BinaryOp::Add, &scaled, 1.);
            let product = self.binary(BinaryOp::Mul, &x, &sum)?;
            let scaled = self.scale(&product, std::f32::consts::FRAC_2_SQRT_PI / 2f32.sqrt());
            self.unary(UnaryOp::Tanh, &scaled)
        } else {
            let scaled = self.scale(&x, std::f32::consts::FRAC_1_SQRT_2);
            self.unary(UnaryOp::Erf, &scaled)
        };
        let half = self.scale(&x, 0.5);
        let sum = self.binary_scalar(BinaryOp::Add, &scaled, 1.);
        self.binary(BinaryOp::Mul, &half, &sum)
    }

    /// Compute `x * sigmoid(alpha * x)`.
    fn swish(&mut self, alpha: f32) -> Result<Var> {
        let x = self.float(0)?;
        let scaled = if alpha == 1. {
            x.clone()
        } else {
            self.scale(&x, alpha)
        };
        let sigmoid = self.unary(UnaryOp::Sigmoid, &scaled);
        self.binary(BinaryOp::Mul, &x, &sigmoid)
    }

    fn matmul(&mut self, alpha: f32) -> Result<Var> {
        let (mut x, y) = (self.float(0)?, self.float(1)?);
        let ([x_batch @ .., rows, x_cols], [y_batch @ .., y_rows, cols]) = (x.shape(), y.shape())
        else {
            return unsupported("vector inputs are not supported");
        };
        if x_cols != y_rows {
            return unsupported("incompatible shapes");
        }
        let Some(mut shape) = broadcast_shapes(x_batch, y_batch) else {
            return unsupported("incompatible shapes");
        };
        shape.extend([*rows, *cols]);

        if alpha != 1. {
            // Scale the input rather than the result, because this is usually done to make
            // values smaller and the result could overflow.
            x = self.scale(&x, alpha);
        }
        let result = self.op(Op::MatMul, &[&x, &y], &shape);
        if self.input_id(2).is_none() {
            return Ok(result);
        }
        let bias = self.float(2)?;
        if bias.shape() != &shape[shape.len() - 1..] {
            return unsupported("bias has unsupported shape");
        }
        self.binary(BinaryOp::Add, &result, &bias)
    }

    /// Return the bias of a convolution, with a shape that can be broadcast to its output.
    fn conv_bias(&mut self, out_channels: usize) -> Result<Option<Var>> {
        if self.input_id(2).is_none() {
            return Ok(None);
        }
        let bias = self.float(2)?;
        if bias.shape() != [out_channels] {
            return unsupported("bias has unsupported shape");
        }
        self.set_shape(&bias, &[1, out_channels, 1, 1]).map(Some)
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
        if kernel.len() != n_dims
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

        let padding = if n_dims == 1 {
            op.padding.expand_1d_to_2d()?
        } else {
            op.padding.clone()
        };
        let (in_size, kernel) = (to_2d(in_size)?, to_2d(kernel)?);
        let (strides, dilations) = (to_2d(&op.strides)?, to_2d(&op.dilations)?);
        let (out_h, out_w, pads) = calc_output_size_and_padding(
            in_size.into(),
            kernel.into(),
            strides.into(),
            padding,
            Some(dilations.into()),
            RoundMode::Floor,
        )?;
        if out_h == 0 || out_w == 0 {
            return unsupported("output is empty");
        }

        let x = self.set_shape(&x, &[batch, in_channels, in_size[0], in_size[1]])?;
        let weights = self.set_shape(
            &weights,
            &[out_channels, group_channels, kernel[0], kernel[1]],
        )?;
        let params = ConvParams {
            strides,
            dilations,
            pads,
            groups: op.groups,
        };
        let shape = [batch, out_channels, out_h, out_w];
        let mut result = self.op(Op::Conv(params), &[&x, &weights], &shape);
        if let Some(bias) = self.conv_bias(out_channels)? {
            result = self.binary(BinaryOp::Add, &result, &bias)?;
        }
        if n_dims == 1 {
            result = self.set_shape(&result, &[batch, out_channels, out_w])?;
        }
        Ok(result)
    }

    fn conv_transpose(&mut self, op: &ops::ConvTranspose) -> Result<Var> {
        let (x, weights) = (self.float(0)?, self.float(1)?);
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
        if op.groups == 0 || !in_channels.is_multiple_of(op.groups) {
            return unsupported("incompatible channel counts");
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
        let (out_size, pads) = conv_transpose_output_size_and_padding(
            in_size,
            kernel,
            padding,
            strides,
            dilations,
            output_padding,
        )?;

        let x = self.set_shape(&x, &[batch, in_channels, in_size[0], in_size[1]])?;
        let weights = self.set_shape(&weights, &[in_channels, group_out, kernel[0], kernel[1]])?;
        let out_channels = group_out * op.groups;

        // The ANE gives wrong results, without reporting an error, if the stride is 4 in one
        // dimension and 1 in the other, the kernel size is even and padding makes the output
        // exactly 4 times larger than the input. Removing the padding from the output instead
        // doesn't help, but adding a row or column of zeros to the kernel does (M3 Pro,
        // macOS 27.3).
        let (mut weights, mut pads) = (weights, pads);
        let long_dim = match strides {
            [4, 1] => Some(0),
            [1, 4] => Some(1),
            _ => None,
        };
        if let Some(dim) = long_dim
            && kernel[dim].is_multiple_of(2)
        {
            let mut kernel_pads = [(0, 0); 4];
            kernel_pads[dim + 2] = (0, 1);
            weights = self.pad_constant(&weights, &kernel_pads, 0.)?;
            pads[dim + 2] += 1;
        }
        let params = ConvParams {
            strides,
            dilations,
            pads,
            groups: op.groups,
        };
        let shape = [batch, out_channels, out_size[0], out_size[1]];
        let mut result = self.op(Op::ConvTranspose(params), &[&x, &weights], &shape);
        if let Some(bias) = self.conv_bias(out_channels)? {
            result = self.binary(BinaryOp::Add, &result, &bias)?;
        }
        if n_dims == 1 {
            result = self.set_shape(&result, &[batch, out_channels, out_size[1]])?;
        }
        Ok(result)
    }

    fn pool(
        &mut self,
        kind: PoolKind,
        kernel_size: &[usize],
        padding: &Padding,
        strides: &[usize],
        ceil_mode: bool,
    ) -> Result<Var> {
        let x = self.float(0)?;
        let &[batch, channels, ref in_size @ ..] = x.shape() else {
            return unsupported("input has unsupported shape");
        };
        let n_dims = in_size.len();
        if kernel_size.len() != n_dims || strides.len() != n_dims {
            return unsupported("input has unsupported shape");
        }
        let padding = if n_dims == 1 {
            padding.expand_1d_to_2d()?
        } else {
            padding.clone()
        };
        let (in_size, kernel, strides) = (to_2d(in_size)?, to_2d(kernel_size)?, to_2d(strides)?);
        let round_mode = if ceil_mode {
            RoundMode::Ceil
        } else {
            RoundMode::Floor
        };
        let (out_h, out_w, [top, left, _, _]) = calc_output_size_and_padding(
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

        // Choose the end padding which gives the expected output size without rounding it.
        let end_pad = |out_size: usize, dim: usize, start: usize| {
            ((out_size - 1) * strides[dim] + kernel[dim]).saturating_sub(in_size[dim] + start)
        };
        let params = PoolParams {
            kind,
            kernel,
            strides,
            pads: [top, left, end_pad(out_h, 0, top), end_pad(out_w, 1, left)],
        };
        let x = self.set_shape(&x, &[batch, channels, in_size[0], in_size[1]])?;
        let result = self.op(Op::Pool(params), &[&x], &[batch, channels, out_h, out_w]);
        if n_dims == 1 {
            return self.set_shape(&result, &[batch, channels, out_w]);
        }
        Ok(result)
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
        if axes.is_empty() {
            return unsupported("input is a scalar");
        }
        let result = match op.kind {
            ReduceKind::L2 => {
                let square = self.unary(UnaryOp::Square, &x);
                let sum = self.reduce_axes(ReduceOp::Sum, &square, &axes);
                self.unary(UnaryOp::Sqrt, &sum)
            }
            ReduceKind::Max => self.reduce_axes(ReduceOp::Max, &x, &axes),
            ReduceKind::Mean => self.reduce_axes(ReduceOp::Mean, &x, &axes),
            ReduceKind::Min => self.reduce_axes(ReduceOp::Min, &x, &axes),
            ReduceKind::Sum => self.reduce_axes(ReduceOp::Sum, &x, &axes),
        };
        if op.keep_dims {
            return Ok(result);
        }
        let shape: Vec<usize> = (0..ndim)
            .filter(|dim| !axes.contains(dim))
            .map(|dim| x.shape()[dim])
            .collect();
        self.set_shape(&result, &shape)
    }

    /// Reduce `x` over `axes`, which are kept with a size of one.
    fn reduce_axes(&mut self, kind: ReduceOp, x: &Var, axes: &[usize]) -> Var {
        let mut shape = x.shape().to_vec();
        for axis in axes {
            shape[*axis] = 1;
        }
        let axes = axes.to_vec();
        self.op(Op::Reduce { kind, axes }, &[x], &shape)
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
        let shape = [len(batch), len(rows), len(cols)];
        let result = self.op(Op::MatMul, &[&a, &b], &shape);
        let result = self.set_shape(&result, &[batch, rows, cols].concat())?;
        self.transpose(&result, Some(&einsum.out_perm))
    }

    fn gemm(&mut self, op: &ops::Gemm) -> Result<Var> {
        let (mut x, mut y) = (self.float(0)?, self.float(1)?);
        if x.shape().len() != 2 || y.shape().len() != 2 {
            return unsupported("inputs are not matrices");
        }
        if op.transpose_a {
            x = self.transpose(&x, None)?;
        }
        if op.transpose_b {
            y = self.transpose(&y, None)?;
        }
        if x.shape()[1] != y.shape()[0] {
            return unsupported("incompatible shapes");
        }
        if op.alpha != 1. {
            x = self.scale(&x, op.alpha);
        }
        let result = self.op(Op::MatMul, &[&x, &y], &[x.shape()[0], y.shape()[1]]);
        if self.input_id(2).is_none() || op.beta == 0. {
            return Ok(result);
        }
        let mut bias = self.float(2)?;
        if op.beta != 1. {
            bias = self.scale(&bias, op.beta);
        }
        let sum = self.binary(BinaryOp::Add, &result, &bias)?;
        if sum.shape() != result.shape() {
            return unsupported("bias has unsupported shape");
        }
        Ok(sum)
    }

    /// Normalize channels of an input to have a mean of zero and variance of one.
    fn instance_norm(&mut self, op: &ops::InstanceNormalization) -> Result<Var> {
        let (x, scale, bias) = (self.float(0)?, self.float(1)?, self.float(2)?);
        let ndim = x.shape().len();
        if ndim < 3 || scale.shape() != &x.shape()[1..2] || bias.shape() != &x.shape()[1..2] {
            return unsupported("input has unsupported shape");
        }
        let axes: Vec<usize> = (2..ndim).collect();
        let mean = self.reduce_axes(ReduceOp::Mean, &x, &axes);
        let centered = self.binary(BinaryOp::Sub, &x, &mean)?;
        let normalized = self.divide_by_rms(&centered, &axes, op.epsilon.unwrap_or(1e-5))?;

        let mut param_shape = vec![1; ndim - 1];
        param_shape[0] = x.shape()[1];
        let scale = self.set_shape(&scale, &param_shape)?;
        let bias = self.set_shape(&bias, &param_shape)?;
        let scaled = self.binary(BinaryOp::Mul, &normalized, &scale)?;
        self.binary(BinaryOp::Add, &scaled, &bias)
    }

    fn layer_norm(&mut self, op: &ops::LayerNormalization) -> Result<Var> {
        let x = self.float(0)?;
        let ndim = x.shape().len();
        let axis = ops::resolve_axis(ndim, op.axis)?;
        let axes: Vec<usize> = (axis..ndim).collect();
        let mean = self.reduce_axes(ReduceOp::Mean, &x, &axes);
        let centered = self.binary(BinaryOp::Sub, &x, &mean)?;
        let mut result = self.divide_by_rms(&centered, &axes, op.epsilon.unwrap_or(1e-5))?;
        for (index, op) in [(1, BinaryOp::Mul), (2, BinaryOp::Add)] {
            if self.input_id(index).is_some() {
                let param = self.float(index)?;
                if param.shape() != &x.shape()[axis..] {
                    return unsupported("scale or bias has unsupported shape");
                }
                result = self.binary(op, &result, &param)?;
            }
        }
        Ok(result)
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
        self.binary(BinaryOp::Mul, &result, &scale)
    }

    /// Compute `x / sqrt(mean(x * x) + epsilon)`.
    fn divide_by_rms(&mut self, x: &Var, axes: &[usize], epsilon: f32) -> Result<Var> {
        if self.recording.precision == Precision::Single {
            let squares = self.unary(UnaryOp::Square, x);
            let mean = self.reduce_axes(ReduceOp::Mean, &squares, axes);
            let sum = self.binary_scalar(BinaryOp::Add, &mean, epsilon);
            let norm = self.unary(UnaryOp::Sqrt, &sum);
            return self.binary(BinaryOp::Div, x, &norm);
        }

        // Divide the input by its largest value before squaring it, as squares of values
        // above 256 overflow. Using a divisor of at least `sqrt(epsilon)` means that epsilon
        // can be divided in the same way.
        let sqrt_epsilon = epsilon.sqrt().max(MIN_POSITIVE_F16);
        let abs = self.unary(UnaryOp::Abs, x);
        let max = self.reduce_axes(ReduceOp::Max, &abs, axes);
        let divisor = self.clamp(&max, Some(sqrt_epsilon), None);
        let scaled = self.binary(BinaryOp::Div, x, &divisor)?;
        let squares = self.unary(UnaryOp::Square, &scaled);
        let mean = self.reduce_axes(ReduceOp::Mean, &squares, axes);

        let inverse = self.unary(UnaryOp::Reciprocal, &divisor);
        let scaled_epsilon = self.scale(&inverse, sqrt_epsilon);
        let scaled_epsilon = self.unary(UnaryOp::Square, &scaled_epsilon);
        let sum = self.binary(BinaryOp::Add, &mean, &scaled_epsilon)?;
        let norm = self.unary(UnaryOp::Sqrt, &sum);
        self.binary(BinaryOp::Div, &scaled, &norm)
    }

    fn expand(&mut self) -> Result<Var> {
        let x = self.float(0)?;
        let shape = self.ints(1)?;
        let shape = expand_output_shape(x.shape(), &shape.as_slice().into())?;
        if shape.contains(&0) {
            return unsupported("output is empty");
        }
        Ok(self.op(Op::Broadcast, &[&x], &shape))
    }

    fn tile(&mut self) -> Result<Var> {
        let x = self.float(0)?;
        let repeats = self.ints(1)?;
        if repeats.len() != x.shape().len() || repeats.iter().any(|n| *n < 1) {
            return unsupported("invalid repeats");
        }
        // Add a dimension for repeats before each existing one.
        let (mut split, mut expanded, mut shape) = (Vec::new(), Vec::new(), Vec::new());
        for (size, n) in x.shape().iter().zip(&repeats) {
            split.extend([1, *size]);
            expanded.extend([*n as usize, *size]);
            shape.push(size * *n as usize);
        }
        let split = self.set_shape(&x, &split)?;
        let expanded = self.op(Op::Broadcast, &[&split], &expanded);
        self.set_shape(&expanded, &shape)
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

        // Slice each range of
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
        let (starts, ends) = pads.iter().copied().unzip();
        let op = Op::Pad {
            starts,
            ends,
            value,
        };
        Ok(self.op(op, &[x], &shape))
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
            // Select rows and then columns.
            let mut x = x;
            for (axis, in_size, out_size) in [(2, in_h, out_h), (3, in_w, out_w)] {
                let inv_scale = geometry.inv_scales[axis];
                let coord = |i| {
                    let (nearest_mode, coord_mode) = (op.nearest_mode, op.coord_mode);
                    nearest_input_coord(i, inv_scale, nearest_mode, coord_mode, in_size, out_size)
                };
                let scale = out_size / in_size;
                let is_repeat = out_size.is_multiple_of(in_size)
                    && (0..out_size).all(|i| coord(i) == i / scale);
                if !is_repeat {
                    return unsupported("nearest resize is only supported for integer scales");
                }
                if scale == 1 {
                    continue;
                }
                // Repeat each element.
                let mut shape = x.shape().to_vec();
                shape.insert(axis + 1, 1);
                let split = self.set_shape(&x, &shape)?;
                shape[axis + 1] = scale;
                let repeated = self.op(Op::Broadcast, &[&split], &shape);
                shape.remove(axis + 1);
                shape[axis] = out_size;
                x = self.set_shape(&repeated, &shape)?;
            }
            return Ok(x);
        }

        for (axis, in_size, out_size) in [(2, in_h, out_h), (3, in_w, out_w)] {
            // MPSGraph calculates scales from the sizes.
            let inv_scale = in_size as f32 / out_size as f32;
            if (geometry.inv_scales[axis] - inv_scale).abs() > inv_scale * 1e-5
                && !matches!(op.coord_mode, Mode::AlignCorners)
            {
                return unsupported("output size is not a multiple of the scale");
            }
            if out_size == 1 && matches!(op.coord_mode, Mode::AlignCorners) {
                // MPSGraph divides by zero.
                return unsupported("aligned corners are not supported if output size is one");
            }
            if out_size == 1 && in_size != 1 && !matches!(op.coord_mode, Mode::HalfPixel) {
                return unsupported("coordinate mode is not supported if output size is one");
            }
        }
        let op = Op::Resize {
            mode: ResizeMode::Bilinear,
            half_pixel: matches!(op.coord_mode, Mode::HalfPixel | Mode::PytorchHalfPixel),
            align_corners: matches!(op.coord_mode, Mode::AlignCorners),
        };
        Ok(self.op(op, &[&x], &geometry.sizes))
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
        if x.shape() == shape {
            return Ok(x.clone());
        }
        if shape.is_empty() || shape.iter().product::<usize>() != x.len() {
            return unsupported("unsupported shape");
        }
        Ok(self.op(Op::Reshape, &[x], shape))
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
        let xs: Vec<&Var> = xs.iter().collect();
        Ok(self.op(Op::Concat { axis }, &xs, &shape))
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
        let op = Op::Slice {
            starts: ranges.iter().map(|(range, _)| range.start).collect(),
            ends: ranges.iter().map(|(range, _)| range.end).collect(),
            steps: ranges.iter().map(|(_, step)| *step).collect(),
        };
        Ok(self.op(op, &[x], &shape))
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

    fn gru(&mut self, op: &ops::GRU) -> Result<Vec<Var>> {
        let (x, weights, recurrent) = (self.float(0)?, self.float(1)?, self.float(2)?);
        let (&[steps, batch, input_size], &[n_dirs, gates, _], &[_, _, hidden_size]) =
            (x.shape(), weights.shape(), recurrent.shape())
        else {
            return unsupported("input has unsupported shape");
        };
        if n_dirs != op.direction.num_directions()
            || gates != hidden_size * 3
            || weights.shape() != [n_dirs, gates, input_size]
            || recurrent.shape() != [n_dirs, gates, hidden_size]
        {
            return unsupported("incompatible shapes");
        }

        let (bias, reset_bias) = if self.input_id(3).is_some() {
            let bias = self.float(3)?;
            if bias.shape() != [n_dirs, gates * 2] {
                return unsupported("bias has unsupported shape");
            }
            // MPSGraph has one bias for all of the gates, except that the recurrent bias for
            // the hidden gate is separate.
            let mut select = |range| self.slice_ranges(&bias, &[(0..n_dirs, 1), (range, 1)]);
            let input_bias = select(0..gates)?;
            let recurrent_bias = select(gates..gates + hidden_size * 2)?;
            let reset_bias = select(gates + hidden_size * 2..gates * 2)?;
            let padded = self.pad_constant(&recurrent_bias, &[(0, 0), (0, hidden_size)], 0.)?;
            (
                self.binary(BinaryOp::Add, &input_bias, &padded)?,
                reset_bias,
            )
        } else {
            (
                self.op(Op::Scalar(0.), &[], &[n_dirs, gates]),
                self.op(Op::Scalar(0.), &[], &[n_dirs, hidden_size]),
            )
        };
        let bias = self.set_shape(&bias, &[n_dirs * gates])?;
        let reset_bias = self.set_shape(&reset_bias, &[n_dirs * hidden_size])?;
        let weights = self.set_shape(&weights, &[n_dirs * gates, input_size])?;
        let recurrent = if n_dirs == 1 {
            self.set_shape(&recurrent, &[gates, hidden_size])?
        } else {
            recurrent
        };
        let initial_state = if self.input_id(5).is_some() {
            let state = self.float(5)?;
            if state.shape() != [n_dirs, batch, hidden_size] {
                return unsupported("initial state has unsupported shape");
            }
            let state = self.transpose(&state, Some(&[1, 0, 2]))?;
            Some(self.set_shape(&state, &[batch, n_dirs * hidden_size])?)
        } else {
            None
        };

        let mut inputs = vec![&x, &recurrent, &weights, &bias, &reset_bias];
        inputs.extend(&initial_state);
        let direction = match op.direction {
            ops::Direction::Forward => GruDirection::Forward,
            ops::Direction::Reverse => GruDirection::Reverse,
            ops::Direction::Bidirectional => GruDirection::Bidirectional,
        };
        let states = self.op(
            Op::Gru(direction),
            &inputs,
            &[steps, batch, n_dirs * hidden_size],
        );
        let states = self.set_shape(&states, &[steps, batch, n_dirs, hidden_size])?;
        let states = self.transpose(&states, Some(&[0, 2, 1, 3]))?;

        // The final state is the last step of the forward direction, and first step of the
        // reverse direction.
        let final_steps = match op.direction {
            ops::Direction::Forward => vec![steps - 1],
            ops::Direction::Reverse => vec![0],
            ops::Direction::Bidirectional => vec![steps - 1, 0],
        };
        let final_states = final_steps
            .into_iter()
            .enumerate()
            .map(|(dir, step)| {
                let ranges = [
                    (step..step + 1, 1),
                    (dir..dir + 1, 1),
                    (0..batch, 1),
                    (0..hidden_size, 1),
                ];
                let state = self.slice_ranges(&states, &ranges)?;
                self.set_shape(&state, &[1, batch, hidden_size])
            })
            .collect::<Result<Vec<_>>>()?;
        let final_states = self.concat_vars(&final_states, 0)?;
        Ok(vec![states, final_states])
    }
}

/// Convert the size of a 1D or 2D input to 2D. 1D inputs are treated as images with a height
/// of one.
fn to_2d(sizes: &[usize]) -> Result<[usize; 2]> {
    match *sizes {
        [x] => Ok([1, x]),
        [y, x] => Ok([y, x]),
        _ => unsupported("unsupported number of dimensions"),
    }
}
