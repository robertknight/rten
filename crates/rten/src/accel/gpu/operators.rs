//! GPU implementations of operators.
//!
//! There is a function for each operator, or group of similar operators. When a
//! model is loaded, this checks whether the GPU supports the operator and
//! declares its inputs. It returns another function, which records the GPU
//! commands for the operator each time the model is run.

use std::any::Any;
use std::borrow::Cow;

use rten_gpu::{DataType as GpuDataType, Element as GpuElement, GpuError, Tensor as GpuTensor};
use rten_gpu_ops::{
    BinaryOp, CompareOp, Direction, Interpolation, LogicalOp, OpEncoder, PoolOp, RecurrentInputs,
    ReduceOp, ResizeAxis, UnaryOp, Window,
};
use rten_shape_inference::einsum_parser::EinsumExpr;
use rten_tensor::prelude::*;
use rten_tensor::{NdTensorView, Tensor, TensorView};

use super::attention::{attention, rotary_embedding};
#[cfg(feature = "contrib")]
use super::attention::{group_query_attention, multi_head_attention, rotary_embedding_microsoft};
use crate::accel::einsum::EinsumMatMul;
use crate::accel::support::{MIN_HEAVY_CONV_WEIGHTS, MIN_HEAVY_WEIGHTS, OpSupport, to_2d};
use crate::accel::{AcceleratorError, HostValues, RunOpError};
use crate::graph::{Constant, Dimension, Graph, NodeId, OperatorNode, TypedConstant};
use crate::operator::{OpError, Operator, OutputMask};
use crate::ops;
use crate::ops::conv_transpose::conv_transpose_output_size_and_padding;
use crate::ops::generate::ArithmeticSeq;
use crate::ops::layout::{expand_output_shape, flattened_shape, resolve_shape};
use crate::ops::pooling::{RoundMode, calc_output_size_and_padding};
use crate::ops::resize::{calc_output_size, input_coord_transform, nearest_input_coord};
use crate::ops::slice::slice_ranges;
use crate::ops::split::SplitSizes;
use crate::ops::transform_inputs::TransformInputs;
use crate::value::{DataType, Scalar, ValueType, ValueView};

pub type Result<T> = std::result::Result<T, RunOpError>;

impl From<GpuError> for AcceleratorError {
    fn from(err: GpuError) -> AcceleratorError {
        AcceleratorError(err.to_string())
    }
}

impl From<GpuError> for RunOpError {
    fn from(err: GpuError) -> RunOpError {
        match err {
            GpuError::InvalidArgument(_) | GpuError::Unsupported(_) => {
                RunOpError::unsupported(err.to_string())
            }
            GpuError::Framework(_) => RunOpError::Failed(err.into()),
        }
    }
}

/// Return an error indicating that an operator can't run on the GPU.
pub fn unsupported<T>(reason: impl Into<Cow<'static, str>>) -> Result<T> {
    Err(RunOpError::unsupported(reason))
}

/// An operator that can run on the GPU.
pub struct GpuOp {
    /// Inputs which must be copied to the GPU before calling `encode`.
    pub inputs: Vec<GpuInput>,

    /// Inputs which the CPU reads when calling `encode`.
    pub cpu_inputs: Vec<NodeId>,

    pub support: OpSupport,

    /// Records the operator's commands and returns its outputs.
    pub encode: EncodeFn,
}

/// An input to an operator.
#[derive(Clone)]
pub struct GpuInput {
    /// ID of a value or constant.
    pub id: NodeId,

    /// Permutation to apply to the input's dimensions.
    pub perm: Option<Vec<usize>>,
}

/// Reorder dimensions or a permutation. Returns `None` if `perm` is out of range.
fn permute_dims<T: Clone>(dims: &[T], perm: &[usize]) -> Option<Vec<T>> {
    perm.iter().map(|&dim| dims.get(dim).cloned()).collect()
}

pub type EncodeFn =
    Box<dyn Fn(&InputValues, &mut OpEncoder) -> Result<Vec<GpuTensor>> + Send + Sync>;

/// Create an [`EncodeFn`] for an operator with one output.
fn one_output(
    encode: impl Fn(&InputValues, &mut OpEncoder) -> Result<GpuTensor> + Send + Sync + 'static,
) -> EncodeFn {
    Box::new(move |inputs, encoder| Ok(vec![encode(inputs, encoder)?]))
}

/// Refers to an operator's input which is stored on the GPU.
#[derive(Copy, Clone)]
pub struct TensorInput(usize);

/// Refers to an operator's integer input.
///
/// These are read by the CPU when the operator is recorded.
pub enum IntInput {
    Constant(Tensor<i32>),
    Value(NodeId),
}

/// Refers to an operator's input containing a single float, which is read by the CPU.
enum FloatInput {
    Constant(f32),
    Value(NodeId),
}

/// Values of an operator's inputs.
pub struct InputValues<'a, 'v> {
    /// Tensors for each entry in [`GpuOp::inputs`].
    pub tensors: Vec<GpuTensor>,

    /// Whether the operator can overwrite each of `tensors`.
    pub can_overwrite: Vec<bool>,
    pub host_values: &'a HostValues<'v>,
}

impl InputValues<'_, '_> {
    pub fn tensor(&self, input: TensorInput) -> &GpuTensor {
        &self.tensors[input.0]
    }

    pub fn int<'b>(&'b self, input: &'b IntInput) -> Result<TensorView<'b, i32>> {
        match input {
            IntInput::Constant(value) => Ok(value.view()),
            IntInput::Value(id) => match (self.host_values)(*id) {
                Some(ValueView::Int32Tensor(view)) => Ok(view),
                _ => unsupported("expected integer input"),
            },
        }
    }

    /// Get the value of an input which should be a vector.
    pub fn int_vec(&self, input: &IntInput) -> Result<Vec<i32>> {
        Ok(self.int(input)?.to_vec())
    }

    fn optional_int_vec(&self, input: &Option<IntInput>) -> Result<Option<Vec<i32>>> {
        input.as_ref().map(|input| self.int_vec(input)).transpose()
    }

    /// Get the value of an input which should contain a single integer.
    fn int_scalar(&self, input: &IntInput) -> Result<i32> {
        self.int(input)?
            .item()
            .copied()
            .ok_or_else(|| RunOpError::unsupported("expected a single integer"))
    }

    fn float_scalar(&self, input: &FloatInput) -> Result<f32> {
        match input {
            FloatInput::Constant(value) => Ok(*value),
            FloatInput::Value(id) => match (self.host_values)(*id) {
                Some(ValueView::FloatTensor(view)) => view.item().copied(),
                _ => None,
            }
            .ok_or_else(|| RunOpError::unsupported("expected a single float")),
        }
    }

    /// Get the value of an input which should be a vector of sizes.
    pub fn sizes(&self, input: &IntInput) -> Result<Vec<usize>> {
        self.int_vec(input)?
            .into_iter()
            .map(|size| usize::try_from(size).map_err(|_| RunOpError::unsupported("invalid size")))
            .collect()
    }
}

/// Provides details of an operator in a graph and collects information about how
/// to run it.
pub struct OpBuilder<'a> {
    graph: &'a Graph,
    operands: Vec<Option<GpuInput>>,
    pub outputs: OutputMask,
    inputs: Vec<GpuInput>,
    cpu_inputs: Vec<NodeId>,
    support: OpSupport,
}

impl<'a> OpBuilder<'a> {
    pub fn has_input(&self, index: usize) -> bool {
        self.operands
            .get(index)
            .is_some_and(|input| input.is_some())
    }

    fn operand(&self, index: usize) -> Result<&GpuInput> {
        self.operands
            .get(index)
            .and_then(|operand| operand.as_ref())
            .ok_or_else(|| RunOpError::unsupported("missing input"))
    }

    pub fn dtype(&self, index: usize) -> Result<ValueType> {
        self.graph
            .get_node(self.operand(index)?.id)
            .and_then(|node| node.dtype())
            .ok_or_else(|| RunOpError::unsupported("unknown type"))
    }

    /// Declare an input which contains floats.
    pub fn float(&mut self, index: usize) -> Result<TensorInput> {
        self.tensor(index, DataType::Float)
    }

    /// Declare an input to copy to the GPU, which contains elements of a given type.
    pub fn tensor(&mut self, index: usize, dtype: DataType) -> Result<TensorInput> {
        let input = self.operand(index)?.clone();
        match self.dtype(index)? {
            ValueType::Tensor(actual) if actual == dtype => {}
            other => return unsupported(format!("unsupported type {other}")),
        }
        self.inputs.push(input);
        Ok(TensorInput(self.inputs.len() - 1))
    }

    pub fn optional_float(&mut self, index: usize) -> Result<Option<TensorInput>> {
        self.has_input(index).then(|| self.float(index)).transpose()
    }

    /// Declare an input which contains integers that the CPU reads.
    pub fn int(&mut self, index: usize) -> Result<IntInput> {
        let operand = self.operand(index)?.clone();
        if operand.perm.is_some() {
            return unsupported("transposed integer input");
        }
        if let Some(constant) = self.constant(index) {
            return match TypedConstant::<i32>::as_typed_view(constant) {
                Some(view) => Ok(IntInput::Constant(view.to_tensor())),
                None => unsupported("constant is not an integer"),
            };
        }
        match self.dtype(index)? {
            ValueType::Tensor(DataType::Int32) => {
                self.cpu_inputs.push(operand.id);
                Ok(IntInput::Value(operand.id))
            }
            _ => unsupported("expected integer input"),
        }
    }

    pub fn optional_int(&mut self, index: usize) -> Result<Option<IntInput>> {
        self.has_input(index).then(|| self.int(index)).transpose()
    }

    /// Declare an input which contains a single float that the CPU reads.
    fn float_scalar(&mut self, index: usize) -> Result<FloatInput> {
        if self.constant(index).is_some() {
            return Ok(FloatInput::Constant(self.constant_scalar(index, 0.)?));
        }
        if self.dtype(index)? != ValueType::Tensor(DataType::Float) {
            return unsupported("expected float input");
        }
        let id = self.operand(index)?.id;
        self.cpu_inputs.push(id);
        Ok(FloatInput::Value(id))
    }

    /// Declare an input which contains either floats or integers.
    fn float_or_int(&mut self, index: usize) -> Result<TensorInput> {
        match self.dtype(index)? {
            ValueType::Tensor(dtype @ (DataType::Float | DataType::Int32)) => {
                self.tensor(index, dtype)
            }
            other => unsupported(format!("unsupported type {other}")),
        }
    }

    fn constant(&self, index: usize) -> Option<&'a Constant> {
        let operand = self.operand(index).ok()?;
        self.graph.get_node(operand.id)?.as_constant()
    }

    /// Return the value of an input if it is a constant containing floats.
    fn constant_floats(&self, index: usize) -> Option<TensorView<'a, f32>> {
        TypedConstant::<f32>::as_typed_view(self.constant(index)?)
    }

    /// Return the value of an optional input which should be a constant
    /// containing a single float.
    fn constant_scalar(&self, index: usize, default: f32) -> Result<f32> {
        if !self.has_input(index) {
            return Ok(default);
        }
        self.constant_floats(index)
            .and_then(|value| value.item().copied())
            .ok_or_else(|| RunOpError::unsupported("parameter is not a constant scalar"))
    }

    /// Return the inferred shape of an input.
    fn dims(&self, index: usize) -> Result<Vec<Dimension>> {
        let operand = self.operand(index)?;
        let shape = self
            .graph
            .get_node(operand.id)
            .and_then(|node| node.shape())
            .ok_or_else(|| RunOpError::unsupported("unknown shape"))?;
        Ok(match &operand.perm {
            Some(perm) => permute_dims(&shape, perm)
                .ok_or_else(|| RunOpError::unsupported("invalid permutation"))?,
            None => shape.into_owned(),
        })
    }

    /// Mark this operator as worth running on the GPU if its second input is a
    /// constant with at least `min_weights` elements.
    fn set_support_from_weights(&mut self, min_weights: usize) {
        self.support = OpSupport::from_weights(self.constant(1), min_weights);
    }
}

/// Prepare to run an operator on the GPU.
///
/// If the operator is unsupported this returns an error describing the reason.
pub fn convert_op(graph: &Graph, op_node: &OperatorNode) -> Result<GpuOp> {
    let mut node = OpBuilder {
        graph,
        operands: op_node
            .input_ids()
            .iter()
            .map(|id| id.map(|id| GpuInput { id, perm: None }))
            .collect(),
        outputs: op_node.output_mask(),
        inputs: Vec::new(),
        cpu_inputs: Vec::new(),
        support: OpSupport::Light,
    };

    // Move permutations from the operator to the operands.
    let mut op: &dyn Operator = op_node.operator();
    while let Some(transform) = op.downcast_ref::<TransformInputs>() {
        for (index, perm) in transform.permutations() {
            let perm = match perm {
                Some(perm) => perm.to_vec(),
                None => (0..node.dims(index)?.len()).rev().collect(),
            };
            let Some(Some(operand)) = node.operands.get_mut(index) else {
                return unsupported("missing input");
            };
            operand.perm = Some(match &operand.perm {
                Some(prev) => permute_dims(prev, &perm)
                    .ok_or_else(|| RunOpError::unsupported("invalid permutation"))?,
                None => perm,
            });
        }
        op = transform.inner();
    }

    let encode = encode_fn(op, &mut node)?;
    Ok(GpuOp {
        inputs: node.inputs,
        cpu_inputs: node.cpu_inputs,
        support: node.support,
        encode,
    })
}

fn encode_fn(op: &dyn Operator, node: &mut OpBuilder) -> Result<EncodeFn> {
    let op: &dyn Any = op;
    macro_rules! match_op {
        ($($type:ident($op:pat) => $encode:expr,)*) => {
            $(
                if let Some($op) = op.downcast_ref::<ops::$type>() {
                    return $encode;
                }
            )*
        };
    }
    macro_rules! reduce_op {
        ($op:expr, $reduce_op:expr) => {
            reduce(
                $reduce_op,
                &$op.axes,
                $op.keep_dims,
                $op.noop_with_empty_axes,
                node,
            )
        };
    }

    match_op! {
        // Unary operators
        Abs(_) => unary(UnaryOp::Abs, node),
        Acos(_) => unary(UnaryOp::Acos, node),
        Acosh(_) => unary(UnaryOp::Acosh, node),
        Asin(_) => unary(UnaryOp::Asin, node),
        Asinh(_) => unary(UnaryOp::Asinh, node),
        Atan(_) => unary(UnaryOp::Atan, node),
        Atanh(_) => unary(UnaryOp::Atanh, node),
        Ceil(_) => unary(UnaryOp::Ceil, node),
        Clip(_) => {
            let min = node.constant_scalar(1, f32::NEG_INFINITY)?;
            let max = node.constant_scalar(2, f32::INFINITY)?;
            unary(UnaryOp::Clip { min, max }, node)
        },
        Cos(_) => unary(UnaryOp::Cos, node),
        Cosh(_) => unary(UnaryOp::Cosh, node),
        Elu(op) => unary(UnaryOp::Elu { alpha: op.alpha }, node),
        Erf(_) => unary(UnaryOp::Erf, node),
        Exp(_) => unary(UnaryOp::Exp, node),
        Floor(_) => unary(UnaryOp::Floor, node),
        Gelu(op) => {
            let approx = op.approximate;
            unary(if approx { UnaryOp::ApproxGelu } else { UnaryOp::Gelu }, node)
        },
        HardSigmoid(op) => {
            unary(UnaryOp::HardSigmoid { alpha: op.alpha, beta: op.beta }, node)
        },
        HardSwish(_) => unary(UnaryOp::HardSwish, node),
        Identity(_) => unary(UnaryOp::Identity, node),
        LeakyRelu(op) => unary(UnaryOp::LeakyRelu { alpha: op.alpha }, node),
        Log(_) => unary(UnaryOp::Log, node),
        Neg(_) => unary(UnaryOp::Neg, node),
        Reciprocal(_) => unary(UnaryOp::Reciprocal, node),
        Relu(_) => unary(UnaryOp::Relu, node),
        Round(_) => unary(UnaryOp::Round, node),
        Sigmoid(_) => unary(UnaryOp::Sigmoid, node),
        Sign(_) => unary(UnaryOp::Sign, node),
        Silu(_) => unary(UnaryOp::Silu, node),
        Sin(_) => unary(UnaryOp::Sin, node),
        Sinh(_) => unary(UnaryOp::Sinh, node),
        Softplus(_) => unary(UnaryOp::Softplus, node),
        Softsign(_) => unary(UnaryOp::Softsign, node),
        Sqrt(_) => unary(UnaryOp::Sqrt, node),
        Swish(op) => unary(UnaryOp::Swish { alpha: op.alpha }, node),
        Tan(_) => unary(UnaryOp::Tan, node),
        Tanh(_) => unary(UnaryOp::Tanh, node),

        // Binary operators
        Add(_) => binary(BinaryOp::Add, node),
        Div(_) => binary(BinaryOp::Div, node),
        Max(_) => variadic(BinaryOp::Max, false, node),
        Mean(_) => variadic(BinaryOp::Add, true, node),
        Min(_) => variadic(BinaryOp::Min, false, node),
        Mod(op) => binary(if op.fmod { BinaryOp::Fmod } else { BinaryOp::Mod }, node),
        Mul(_) => binary(BinaryOp::Mul, node),
        Pow(_) => binary(BinaryOp::Pow, node),
        PRelu(_) => prelu(node),
        Sub(_) => binary(BinaryOp::Sub, node),
        Sum(_) => variadic(BinaryOp::Add, false, node),

        // Comparison and conversion
        And(_) => logical(LogicalOp::And, node),
        Cast(op) => cast(op.to, node),
        CastLike(_) => match node.dtype(1)? {
            ValueType::Tensor(to) => cast(to, node),
            _ => unsupported("target is not a tensor"),
        },
        Equal(_) => compare(CompareOp::Equal, [0, 1], node),
        Greater(_) => compare(CompareOp::Less, [1, 0], node),
        GreaterOrEqual(_) => compare(CompareOp::LessOrEqual, [1, 0], node),
        IsInf(_) => is_nan_or_inf(true, node),
        IsNaN(_) => is_nan_or_inf(false, node),
        Less(_) => compare(CompareOp::Less, [0, 1], node),
        LessOrEqual(_) => compare(CompareOp::LessOrEqual, [0, 1], node),
        Not(_) => not(node),
        Or(_) => logical(LogicalOp::Or, node),
        Xor(_) => logical(LogicalOp::Xor, node),

        // Matrix multiplication
        Einsum(op) => einsum(op, node),
        FusedMatMul(op) => matmul(op.alpha.unwrap_or(1.), node),
        Gemm(op) => gemm(op, node),
        GroupedQueryAttentionMatMul(op) => grouped_matmul(op, node),
        MatMul(_) => matmul(1., node),

        // Attention
        Attention(op) => attention(op, node),
        RotaryEmbedding(op) => rotary_embedding(op, node),

        // Convolution and pooling
        AveragePool(op) => {
            let pool_op = if op.count_include_pad {
                PoolOp::AverageWithPadding
            } else {
                PoolOp::Average
            };
            pool(pool_op, &op.kernel_size, &op.padding, &op.strides, op.ceil_mode, node)
        },
        Conv(op) => conv(op, node),
        ConvTranspose(op) => conv_transpose(op, node),
        GlobalAveragePool(_) => global_pool(ReduceOp::Mean, node),
        GlobalMaxPool(_) => global_pool(ReduceOp::Max, node),
        GridSample(op) => grid_sample(op.align_corners, node),
        MaxPool(op) => {
            pool(PoolOp::Max, &op.kernel_size, &op.padding, &op.strides, op.ceil_mode, node)
        },

        // Recurrent operators
        GRU(op) => gru(op, node),
        LSTM(op) => lstm(op, node),

        // Normalization
        AddSoftmax(op) => softmax(-1, op.flush_nans_to_zero, true, node),
        BatchNormalization(op) => batch_norm(op.epsilon, node),
        InstanceNormalization(op) => instance_norm(op, node),
        LayerNormalization(op) => layer_norm(op.axis, op.epsilon, false, node),
        LogSoftmax(op) => log_softmax(op.axis, node),
        LpNormalization(op) => lp_norm(op, node),
        RMSNormalization(op) => layer_norm(op.axis, op.epsilon, true, node),
        Softmax(op) => softmax(op.axis, op.flush_nans_to_zero, false, node),

        // Reduction
        ArgMax(op) => arg_max(op.axis, op.keep_dims, false, node),
        ArgMin(op) => arg_max(op.axis, op.keep_dims, true, node),
        CumSum(op) => cum_sum(op, node),
        ReduceL1(op) => reduce_op!(op, ReduceOp::L1),
        ReduceL2(op) => reduce_op!(op, ReduceOp::L2),
        ReduceLogSum(op) => reduce_op!(op, ReduceOp::LogSum),
        ReduceLogSumExp(op) => reduce_op!(op, ReduceOp::LogSumExp),
        ReduceMax(op) => reduce_op!(op, ReduceOp::Max),
        ReduceMean(op) => reduce_op!(op, ReduceOp::Mean),
        ReduceMin(op) => reduce_op!(op, ReduceOp::Min),
        ReduceProd(op) => reduce_op!(op, ReduceOp::Product),
        ReduceSum(op) => reduce_op!(op, ReduceOp::Sum),
        ReduceSumSquare(op) => reduce_op!(op, ReduceOp::SumSquare),
        TopK(op) => top_k(op, node),

        // Generators
        ConstantOfShape(op) => constant_of_shape(op.value, node),
        EyeLike(op) => eye_like(op, node),
        OneHot(op) => one_hot(op.axis, node),
        Range(_) => range(node),

        // Layout and indexing
        Concat(op) => concat(op, node),
        DepthToSpace(op) => depth_to_space(op, node),
        Expand(_) => expand(node),
        Flatten(op) => flatten(op, node),
        Gather(op) => gather(op, node),
        GatherElements(op) => gather_elements(op.axis, node),
        GatherND(op) => gather_nd(op.batch_dims, node),
        Pad(op) => pad(op, node),
        RepeatInterleave(op) => repeat_interleave(op, node),
        Reshape(op) => reshape(op, node),
        Resize(op) => resize(op, node),
        ReverseSequence(op) => reverse_sequence(op, node),
        Scatter(op) => scatter_elements(op.axis, node),
        ScatterElements(op) => {
            if op.reduction.is_some() {
                return unsupported("reduction is not supported");
            }
            scatter_elements(op.axis, node)
        },
        ScatterND(op) => scatter_nd(op, node),
        Slice(_) => slice(node),
        SpaceToDepth(op) => space_to_depth(op, node),
        Split(op) => split(op, node),
        Squeeze(_) => squeeze(node),
        Tile(_) => tile(node),
        Transpose(op) => transpose(op, node),
        Trilu(op) => trilu(op.upper, node),
        Unsqueeze(_) => unsqueeze(node),
        Where(_) => where_op(node),
    }
    #[cfg(feature = "contrib")]
    match_op! {
        GeluMicrosoft(_) => unary(UnaryOp::Gelu, node),
        GroupQueryAttention(op) => group_query_attention(op, node),
        MultiHeadAttention(op) => multi_head_attention(op, node),
        RotaryEmbeddingMicrosoft(op) => rotary_embedding_microsoft(op, node),
        SimplifiedLayerNormalization(op) => layer_norm(op.axis, op.epsilon, true, node),
        SkipLayerNormalization(op) => skip_layer_norm(op.epsilon, false, node),
        SkipSimplifiedLayerNormalization(op) => skip_layer_norm(op.epsilon, true, node),
    }
    unsupported("operator not supported")
}

fn unary(op: UnaryOp, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    Ok(one_output(move |inputs, encoder| {
        let result = if inputs.can_overwrite[x.0] {
            encoder.unary_overwrite(op, inputs.tensor(x))
        } else {
            encoder.unary(op, inputs.tensor(x))
        };
        Ok(result?)
    }))
}

fn binary(op: BinaryOp, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, y) = (node.float(0)?, node.float(1)?);
    Ok(one_output(move |inputs, encoder| {
        let can_overwrite = [x, y].map(|input| inputs.can_overwrite[input.0]);
        Ok(encoder.binary_overwrite(op, inputs.tensor(x), inputs.tensor(y), can_overwrite)?)
    }))
}

/// Combine any number of inputs, and divide the result by this number if `mean` is true.
fn variadic(op: BinaryOp, mean: bool, node: &mut OpBuilder) -> Result<EncodeFn> {
    if node.operands.len() == 2 && !mean {
        return binary(op, node);
    }
    let xs = (0..node.operands.len())
        .map(|index| node.float(index))
        .collect::<Result<Vec<_>>>()?;
    let [first, others @ ..] = xs.as_slice() else {
        return unsupported("missing input");
    };
    let (first, others) = (*first, others.to_vec());
    Ok(one_output(move |inputs, encoder| {
        let mut result = inputs.tensor(first).clone();
        for (i, x) in others.iter().enumerate() {
            // Don't overwrite inputs, as they can be used more than once.
            let can_overwrite = [i > 0, false];
            result = encoder.binary_overwrite(op, &result, inputs.tensor(*x), can_overwrite)?;
        }
        if mean {
            let count = encoder.tensor(&[(others.len() + 1) as f32], &[])?;
            result = encoder.binary(BinaryOp::Div, &result, &count)?;
        }
        Ok(result)
    }))
}

fn prelu(node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, slope) = (node.float(0)?, node.float(1)?);
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        // The slope can't change the shape of the output.
        let slope = inputs.tensor(slope).broadcast(x.shape())?;
        Ok(encoder.binary(BinaryOp::PRelu, x, &slope)?)
    }))
}

/// Compare the inputs at the given positions.
fn compare(op: CompareOp, operands: [usize; 2], node: &mut OpBuilder) -> Result<EncodeFn> {
    let [x, y] = operands;
    if node.dtype(x)? != node.dtype(y)? {
        return unsupported("inputs have different types");
    }
    let (x, y) = (node.float_or_int(x)?, node.float_or_int(y)?);
    Ok(one_output(move |inputs, encoder| {
        Ok(encoder.compare(op, inputs.tensor(x), inputs.tensor(y))?)
    }))
}

fn logical(op: LogicalOp, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.tensor(0, DataType::Int32)?;
    let y = node.tensor(1, DataType::Int32)?;
    Ok(one_output(move |inputs, encoder| {
        Ok(encoder.logical(op, inputs.tensor(x), inputs.tensor(y))?)
    }))
}

fn not(node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.tensor(0, DataType::Int32)?;
    Ok(one_output(move |inputs, encoder| {
        Ok(encoder.is_zero(inputs.tensor(x))?)
    }))
}

fn is_nan_or_inf(inf: bool, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        Ok(if inf {
            encoder.is_inf(x)?
        } else {
            encoder.is_nan(x)?
        })
    }))
}

fn cast(to: DataType, node: &mut OpBuilder) -> Result<EncodeFn> {
    let to = match to {
        DataType::Float => GpuDataType::Float32,
        DataType::Int32 => GpuDataType::Int32,
        _ => return unsupported(format!("unsupported type {to}")),
    };
    let x = node.float_or_int(0)?;
    Ok(one_output(move |inputs, encoder| {
        Ok(encoder.cast(inputs.tensor(x), to)?)
    }))
}

fn matmul(alpha: f32, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, y, bias) = (node.float(0)?, node.float(1)?, node.optional_float(2)?);
    let [x_is_vector, y_is_vector] = [node.dims(0)?.len() == 1, node.dims(1)?.len() == 1];
    if (x_is_vector || y_is_vector) && bias.is_some() {
        return unsupported("vector inputs are not supported with a bias");
    }
    node.set_support_from_weights(MIN_HEAVY_WEIGHTS);

    Ok(one_output(move |inputs, encoder| {
        let bias = bias.map(|bias| inputs.tensor(bias));
        let can_overwrite = inputs.can_overwrite[x.0] && bias.is_none();
        let (mut x, mut y) = (inputs.tensor(x).clone(), inputs.tensor(y).clone());
        // Convert vectors to matrices with one row or column.
        if x_is_vector {
            x = x.unsqueeze(0)?;
        }
        if y_is_vector {
            y = y.unsqueeze(1)?;
        }
        let mut result = if can_overwrite {
            encoder.matmul_overwrite(&x, &y, alpha)?
        } else {
            encoder.matmul_add(&x, &y, alpha, bias)?
        };
        if y_is_vector {
            result = result.squeeze(result.ndim() - 1)?;
        }
        if x_is_vector {
            result = result.squeeze(result.ndim() - 1 - !y_is_vector as usize)?;
        }
        Ok(result)
    }))
}

fn gemm(op: &ops::Gemm, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, y, bias) = (node.float(0)?, node.float(1)?, node.optional_float(2)?);
    node.set_support_from_weights(MIN_HEAVY_WEIGHTS);
    let &ops::Gemm {
        alpha,
        beta,
        transpose_a,
        transpose_b,
    } = op;
    Ok(one_output(move |inputs, encoder| {
        let (x, y) = (inputs.tensor(x), inputs.tensor(y));
        if x.ndim() != 2 || y.ndim() != 2 {
            return unsupported("inputs are not matrices");
        }
        let transpose = |x: &GpuTensor, transpose| {
            if transpose {
                x.permute(&[1, 0])
            } else {
                Ok(x.clone())
            }
        };
        let (x, y) = (transpose(x, transpose_a)?, transpose(y, transpose_b)?);
        let bias = bias.map(|bias| inputs.tensor(bias));

        // Add the bias as part of the matmul if possible, as this is faster.
        if let Some(bias) = bias
            && beta == 1.
            && bias.shape() == &y.shape()[1..]
        {
            return Ok(encoder.matmul_add(&x, &y, alpha, Some(bias))?);
        }

        let result = encoder.matmul(&x, &y, alpha)?;
        match bias {
            Some(bias) if beta != 0. => {
                // The bias can't change the shape of the output.
                let bias = bias.broadcast(result.shape())?;
                let bias = if beta != 1. {
                    let beta = encoder.tensor(&[beta], &[])?;
                    encoder.binary(BinaryOp::Mul, &bias, &beta)?
                } else {
                    bias
                };
                Ok(encoder.binary(BinaryOp::Add, &result, &bias)?)
            }
            _ => Ok(result),
        }
    }))
}

/// Matrix multiplication where groups of matrices in the first input use the same
/// matrix from the second.
fn grouped_matmul(op: &ops::GroupedQueryAttentionMatMul, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, y) = (node.float(0)?, node.float(1)?);
    let (alpha, repeats, transpose_rhs) = (op.alpha.unwrap_or(1.), op.repeats, op.transpose_rhs);
    Ok(one_output(move |inputs, encoder| {
        let (x, y) = (inputs.tensor(x), inputs.tensor(y));
        let (&[batch, heads, seq, _], 4) = (x.shape(), y.ndim()) else {
            return unsupported("inputs are not 4D");
        };
        let y = if transpose_rhs {
            y.permute(&[0, 1, 3, 2])?
        } else {
            y.clone()
        };
        let groups = y.shape()[1];
        if groups * repeats != heads {
            return unsupported("repeated axis size mismatch");
        }
        let result = encoder.matmul(
            &x.split_dim(1, &[groups, repeats])?,
            &y.unsqueeze(2)?,
            alpha,
        )?;
        Ok(encoder.reshape(&result, &[batch, heads, seq, y.shape()[3]])?)
    }))
}

fn einsum(op: &ops::Einsum, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, y) = (node.float(0)?, node.float(1)?);
    let Some(equation) = EinsumExpr::parse(&op.equation)
        .ok()
        .filter(EinsumMatMul::supports)
    else {
        return unsupported("equation is not supported");
    };
    Ok(one_output(move |inputs, encoder| {
        let (x, y) = (inputs.tensor(x), inputs.tensor(y));
        let Some((einsum, shapes)) = EinsumMatMul::new(&equation, x.shape(), y.shape()) else {
            return unsupported("equation doesn't match input shapes");
        };
        let a = encoder.reshape(&x.permute(&einsum.a_perm)?, &shapes.a)?;
        let b = encoder.reshape(&y.permute(&einsum.b_perm)?, &shapes.b)?;
        let result = encoder.matmul(&a, &b, 1.)?;
        Ok(encoder
            .reshape(&result, &shapes.out)?
            .permute(&einsum.out_perm)?)
    }))
}

/// Return the window for a convolution or pooling operation on a 4D input.
///
/// `strides` and `dilations` have one entry for each of the operation's spatial
/// dimensions. If there is only one, this is the last dimension of the input.
fn conv_window(
    in_shape: &[usize],
    kernel_size: [usize; 2],
    padding: &ops::Padding,
    strides: &[usize],
    dilations: &[usize],
    round_mode: RoundMode,
) -> Result<Window> {
    let padding = if strides.len() == 1 {
        padding.expand_1d_to_2d()?
    } else {
        padding.clone()
    };
    let strides = to_2d(strides)?;
    let dilations = to_2d(dilations)?;
    let &[_, _, in_h, in_w] = in_shape else {
        return unsupported("input has unsupported shape");
    };
    let (out_h, out_w, [pad_top, pad_left, _, _]) = calc_output_size_and_padding(
        (in_h, in_w),
        kernel_size.into(),
        strides.into(),
        padding,
        Some(dilations.into()),
        round_mode,
    )?;
    Ok(Window {
        strides,
        dilations,
        pad_start: [pad_top, pad_left],
        out_size: [out_h, out_w],
    })
}

/// Add a height dimension to the input or kernel of a 1D convolution.
fn expand_1d_to_2d(x: &GpuTensor) -> Result<GpuTensor> {
    if x.ndim() == 3 {
        Ok(x.unsqueeze(2)?)
    } else {
        Ok(x.clone())
    }
}

fn conv(op: &ops::Conv, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, weights, bias) = (node.float(0)?, node.float(1)?, node.optional_float(2)?);
    node.set_support_from_weights(MIN_HEAVY_CONV_WEIGHTS);
    let groups = op.groups;
    if groups == 0 {
        return unsupported("group count is zero");
    }
    let (padding, strides, dilations) =
        (op.padding.clone(), op.strides.clone(), op.dilations.clone());
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let is_1d = x.ndim() == 3;
        let x = expand_1d_to_2d(x)?;
        let weights = expand_1d_to_2d(inputs.tensor(weights))?;
        let &[_, _, kernel_h, kernel_w] = weights.shape() else {
            return unsupported("kernel has unsupported shape");
        };
        let window = conv_window(
            x.shape(),
            [kernel_h, kernel_w],
            &padding,
            &strides,
            &dilations,
            RoundMode::Floor,
        )?;
        let bias = bias.map(|bias| inputs.tensor(bias));
        let result = encoder.conv(&x, &weights, bias, groups, &window)?;
        Ok(if is_1d { result.squeeze(2)? } else { result })
    }))
}

fn conv_transpose(op: &ops::ConvTranspose, node: &mut OpBuilder) -> Result<EncodeFn> {
    if op.groups != 1 || op.dilations.iter().any(|dilation| *dilation != 1) {
        return unsupported("groups and dilations are not supported");
    }
    let (x, weights, bias) = (node.float(0)?, node.float(1)?, node.optional_float(2)?);
    node.set_support_from_weights(MIN_HEAVY_CONV_WEIGHTS);
    let (padding, strides) = (op.padding.clone(), op.strides.clone());
    let output_padding = op.output_padding.clone();
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let is_1d = x.ndim() == 3;
        let x = expand_1d_to_2d(x)?;
        let weights = expand_1d_to_2d(inputs.tensor(weights))?;
        let (&[_, _, in_h, in_w], &[_, _, kernel_h, kernel_w]) = (x.shape(), weights.shape())
        else {
            return unsupported("input has unsupported shape");
        };
        let padding = if is_1d {
            padding.expand_1d_to_2d()?
        } else {
            padding.clone()
        };
        let (strides, output_padding) = match (strides.as_slice(), output_padding.as_deref()) {
            (&[x], None) => ([1, x], [0, 0]),
            (&[x], Some(&[pad_x])) => ([1, x], [0, pad_x]),
            (&[y, x], None) => ([y, x], [0, 0]),
            (&[y, x], Some(&[pad_y, pad_x])) => ([y, x], [pad_y, pad_x]),
            _ => return unsupported("invalid strides or output padding"),
        };
        let (out_size, [pad_top, pad_left, ..]) = conv_transpose_output_size_and_padding(
            [in_h, in_w],
            [kernel_h, kernel_w],
            padding,
            strides,
            [1, 1],
            output_padding,
        )?;
        let window = Window {
            strides,
            dilations: [1, 1],
            pad_start: [pad_top, pad_left],
            out_size,
        };
        let bias = bias.map(|bias| inputs.tensor(bias));
        let result = encoder.conv_transpose(&x, &weights, bias, &window)?;
        Ok(if is_1d { result.squeeze(2)? } else { result })
    }))
}

fn pool(
    op: PoolOp,
    kernel_size: &[usize],
    padding: &ops::Padding,
    strides: &[usize],
    ceil_mode: bool,
    node: &mut OpBuilder,
) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let kernel_size = to_2d(kernel_size)?;
    let round_mode = if ceil_mode {
        RoundMode::Ceil
    } else {
        RoundMode::Floor
    };
    let (padding, strides) = (padding.clone(), strides.to_vec());
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let is_1d = x.ndim() == 3;
        let x = expand_1d_to_2d(x)?;
        let calc_window = |round_mode| {
            conv_window(
                x.shape(),
                kernel_size,
                &padding,
                &strides,
                &[1, 1],
                round_mode,
            )
        };
        let window = calc_window(round_mode)?;
        // The divisor for windows that extend past the end padding
        // is not the kernel size.
        if ceil_mode && op == PoolOp::AverageWithPadding && window != calc_window(RoundMode::Floor)?
        {
            return unsupported("`ceil_mode` with partial windows is not supported");
        }
        let result = encoder.pool(op, &x, kernel_size, &window)?;
        Ok(if is_1d { result.squeeze(2)? } else { result })
    }))
}

/// Reduce all dimensions except the first two.
fn global_pool(op: ReduceOp, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let n_dims = x
            .ndim()
            .checked_sub(2)
            .ok_or_else(|| RunOpError::unsupported("input has too few dimensions"))?;
        let result = encoder.reduce(op, x, n_dims)?;
        Ok((0..n_dims).try_fold(result, |result, _| result.unsqueeze(2))?)
    }))
}

/// Inputs of a recurrent operator.
struct RecurrentNode {
    direction: Direction,
    input: TensorInput,
    weights: TensorInput,
    recurrent_weights: TensorInput,
    bias: Option<TensorInput>,
    initial_hidden: Option<TensorInput>,
}

impl RecurrentNode {
    fn new(direction: ops::Direction, node: &mut OpBuilder) -> Result<RecurrentNode> {
        if node.has_input(4) {
            return unsupported("sequence lengths are not supported");
        }
        Ok(RecurrentNode {
            direction: match direction {
                ops::Direction::Forward => Direction::Forward,
                ops::Direction::Reverse => Direction::Reverse,
                ops::Direction::Bidirectional => Direction::Bidirectional,
            },
            input: node.float(0)?,
            weights: node.float(1)?,
            recurrent_weights: node.float(2)?,
            bias: node.optional_float(3)?,
            initial_hidden: node.optional_float(5)?,
        })
    }

    fn inputs<'a>(&self, inputs: &'a InputValues) -> RecurrentInputs<'a> {
        RecurrentInputs {
            direction: self.direction,
            input: inputs.tensor(self.input),
            weights: inputs.tensor(self.weights),
            recurrent_weights: inputs.tensor(self.recurrent_weights),
            bias: self.bias.map(|bias| inputs.tensor(bias)),
            initial_hidden: self.initial_hidden.map(|hidden| inputs.tensor(hidden)),
        }
    }
}

fn gru(op: &ops::GRU, node: &mut OpBuilder) -> Result<EncodeFn> {
    if !op.linear_before_reset {
        return unsupported("`linear_before_reset=0` is not supported");
    }
    let gru = RecurrentNode::new(op.direction, node)?;
    Ok(Box::new(move |inputs, encoder| {
        Ok(encoder.gru(gru.inputs(inputs))?.into())
    }))
}

fn lstm(op: &ops::LSTM, node: &mut OpBuilder) -> Result<EncodeFn> {
    let lstm = RecurrentNode::new(op.direction, node)?;
    let initial_cell = node.optional_float(6)?;
    Ok(Box::new(move |inputs, encoder| {
        let initial_cell = initial_cell.map(|cell| inputs.tensor(cell));
        Ok(encoder.lstm(lstm.inputs(inputs), initial_cell)?.into())
    }))
}

/// Move an axis to the end of a tensor by swapping it with the last one, apply `encode`,
/// then move it back.
fn encode_with_last_axis(
    x: &GpuTensor,
    axis: isize,
    encode: &mut dyn FnMut(&GpuTensor) -> std::result::Result<GpuTensor, GpuError>,
) -> Result<GpuTensor> {
    let axis = ops::resolve_axis(x.ndim(), axis)?;
    let last = x.ndim() - 1;
    if axis == last {
        return Ok(encode(x)?);
    }
    let mut perm: Vec<usize> = (0..x.ndim()).collect();
    perm.swap(axis, last);
    Ok(encode(&x.permute(&perm)?)?.permute(&perm)?)
}

fn log_softmax(axis: isize, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    Ok(one_output(move |inputs, encoder| {
        encode_with_last_axis(inputs.tensor(x), axis, &mut |x| encoder.log_softmax(x))
    }))
}

/// Compute softmax over an axis.
///
/// If `add_bias` is true, the axis must be the last one and the second input is
/// added to the first.
fn softmax(
    axis: isize,
    flush_nans_to_zero: bool,
    add_bias: bool,
    node: &mut OpBuilder,
) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let bias = if add_bias { Some(node.float(1)?) } else { None };
    Ok(one_output(move |inputs, encoder| {
        let bias = bias.map(|bias| inputs.tensor(bias));
        let can_overwrite = inputs.can_overwrite[x.0];
        encode_with_last_axis(inputs.tensor(x), axis, &mut |x| {
            if can_overwrite {
                encoder.softmax_overwrite(x, bias, flush_nans_to_zero)
            } else {
                encoder.softmax(x, bias, flush_nans_to_zero)
            }
        })
    }))
}

fn layer_norm(
    axis: isize,
    epsilon: Option<f32>,
    rms: bool,
    node: &mut OpBuilder,
) -> Result<EncodeFn> {
    check_norm_outputs(node)?;
    let (x, scale, bias) = (
        node.float(0)?,
        node.optional_float(1)?,
        node.optional_float(2)?,
    );
    let epsilon = epsilon.unwrap_or(1e-5);

    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let scale = scale.map(|scale| inputs.tensor(scale));
        let bias = bias.map(|bias| inputs.tensor(bias));
        let n_dims = x.ndim() - ops::resolve_axis(x.ndim(), axis)?;
        Ok(encoder.layer_norm(x, n_dims, scale, bias, epsilon, rms)?)
    }))
}

/// Check that the mean and standard deviation outputs of a normalization operator are unused.
fn check_norm_outputs(node: &OpBuilder) -> Result<()> {
    if node.outputs.is_used(1) || node.outputs.is_used(2) {
        return unsupported("mean and standard deviation outputs are not supported");
    }
    Ok(())
}

/// Compute `norm(x + skip + input_bias) * scale + bias`.
///
/// If `rms` is true, this uses RMS normalization and there is no `bias`. Otherwise
/// it uses layer normalization.
#[cfg(feature = "contrib")]
fn skip_layer_norm(epsilon: f32, rms: bool, node: &mut OpBuilder) -> Result<EncodeFn> {
    check_norm_outputs(node)?;
    let (x, skip, scale) = (node.float(0)?, node.float(1)?, node.float(2)?);
    let (bias, input_bias) = if rms {
        (None, node.optional_float(3)?)
    } else {
        (node.optional_float(3)?, node.optional_float(4)?)
    };
    Ok(Box::new(move |inputs, encoder| {
        let can_overwrite = [x, skip].map(|input| inputs.can_overwrite[input.0]);
        let [x, skip, scale] = [x, skip, scale].map(|input| inputs.tensor(input));
        let [bias, input_bias] =
            [bias, input_bias].map(|input| input.map(|input| inputs.tensor(input)));

        // Check shapes before overwriting inputs, as the CPU uses them if this fails.
        if x.shape() != skip.shape() {
            return unsupported("inputs have different shapes");
        }
        let is_row =
            |param: &GpuTensor| x.shape().last().is_some_and(|len| param.shape() == [*len]);
        if !is_row(scale) || !bias.is_none_or(is_row) || !input_bias.is_none_or(is_row) {
            return unsupported("scale or bias has unsupported shape");
        }

        let mut sum = encoder.binary_overwrite(BinaryOp::Add, x, skip, can_overwrite)?;
        if let Some(input_bias) = input_bias {
            sum = encoder.binary_overwrite(BinaryOp::Add, &sum, input_bias, [true, false])?;
        }
        let result = encoder.layer_norm(&sum, 1, Some(scale), bias, epsilon, rms)?;
        // The last output is the sum. The second and third are not used.
        Ok(vec![result, sum.clone(), sum.clone(), sum])
    }))
}

fn instance_norm(op: &ops::InstanceNormalization, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, scale, bias) = (node.float(0)?, node.float(1)?, node.float(2)?);
    let epsilon = op.epsilon.unwrap_or(1e-5);
    Ok(one_output(move |inputs, encoder| {
        let (x, scale, bias) = (inputs.tensor(x), inputs.tensor(scale), inputs.tensor(bias));
        Ok(encoder.instance_norm(x, scale, bias, epsilon)?)
    }))
}

fn batch_norm(epsilon: f32, node: &mut OpBuilder) -> Result<EncodeFn> {
    if node.outputs.len() != 1 {
        return unsupported("training mode is not supported");
    }
    let x = node.float(0)?;
    let weights = [
        node.float(1)?,
        node.float(2)?,
        node.float(3)?,
        node.float(4)?,
    ];
    Ok(one_output(move |inputs, encoder| {
        let weights = weights.map(|weights| inputs.tensor(weights));
        Ok(encoder.batch_norm(inputs.tensor(x), weights, epsilon)?)
    }))
}

fn lp_norm(op: &ops::LpNormalization, node: &mut OpBuilder) -> Result<EncodeFn> {
    let l1 = match op.p {
        1 => true,
        2 => false,
        _ => return unsupported("`p` is not 1 or 2"),
    };
    let x = node.float(0)?;
    let axis = op.axis;
    Ok(one_output(move |inputs, encoder| {
        encode_with_last_axis(inputs.tensor(x), axis, &mut |x| encoder.lp_norm(x, l1))
    }))
}

fn reduce(
    op: ReduceOp,
    axes: &Option<Vec<i32>>,
    keep_dims: bool,
    noop_with_empty_axes: bool,
    node: &mut OpBuilder,
) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let axes = match (node.optional_int(1)?, axes) {
        (Some(axes), _) => Some(axes),
        (None, Some(axes)) => Some(IntInput::Constant(Tensor::from(axes.clone()))),
        (None, None) => None,
    };
    // This option has no effect if there are axes.
    let has_axes = matches!(&axes, Some(IntInput::Constant(axes)) if !axes.is_empty());
    if noop_with_empty_axes && !has_axes {
        return unsupported("`noop_with_empty_axes` is only supported if axes are constant");
    }
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let mut axes = match &axes {
            Some(axes) => ops::resolve_axes(x.ndim(), inputs.int_vec(axes)?.iter())?.to_vec(),
            None => Vec::new(),
        };
        if axes.is_empty() {
            axes = (0..x.ndim()).collect();
        }
        let perm: Vec<usize> = (0..x.ndim())
            .filter(|dim| !axes.contains(dim))
            .chain(axes.iter().copied())
            .collect();
        let result = encoder.reduce(op, &x.permute(&perm)?, axes.len())?;
        if keep_dims {
            Ok(axes.iter().try_fold(result, |x, axis| x.unsqueeze(*axis))?)
        } else {
            Ok(result)
        }
    }))
}

/// Find the position of the maximum, or the minimum if `min` is true.
fn arg_max(axis: isize, keep_dims: bool, min: bool, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let axis = ops::resolve_axis(x.ndim(), axis)?;
        let perm: Vec<usize> = (0..x.ndim())
            .filter(|dim| *dim != axis)
            .chain([axis])
            .collect();
        let result = encoder.arg_max(&x.permute(&perm)?, min)?;
        Ok(if keep_dims {
            result.unsqueeze(axis)?
        } else {
            result
        })
    }))
}

fn cum_sum(op: &ops::CumSum, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, axis) = (node.float(0)?, node.int(1)?);
    let (exclusive, reverse) = (op.exclusive, op.reverse);
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let axis = ops::resolve_axis(x.ndim(), inputs.int_scalar(&axis)? as isize)?;
        Ok(encoder.cum_sum(x, axis, exclusive, reverse)?)
    }))
}

fn top_k(op: &ops::TopK, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, k) = (node.float(0)?, node.int(1)?);
    let (axis, largest) = (op.axis.unwrap_or(-1), op.largest);
    Ok(Box::new(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let k = usize::try_from(inputs.int_scalar(&k)?)
            .map_err(|_| RunOpError::unsupported("`k` is negative"))?;
        let axis = ops::resolve_axis(x.ndim(), axis)?;
        let mut perm: Vec<usize> = (0..x.ndim()).collect();
        perm.swap(axis, x.ndim() - 1);
        let [values, indices] = encoder.top_k(&x.permute(&perm)?, k, largest)?;
        Ok(vec![values.permute(&perm)?, indices.permute(&perm)?])
    }))
}

fn constant_of_shape(value: Scalar, node: &mut OpBuilder) -> Result<EncodeFn> {
    let shape = node.int(0)?;
    match value {
        Scalar::Float(value) => Ok(filled(value, shape)),
        Scalar::Int32(value) => Ok(filled(value, shape)),
        _ => unsupported("unsupported type"),
    }
}

/// Create a tensor where every element is `value`.
fn filled<T: GpuElement + Send + Sync + 'static>(value: T, shape: IntInput) -> EncodeFn {
    one_output(move |inputs, encoder| {
        let shape = inputs.sizes(&shape)?;
        Ok(encoder.tensor(&[value], &[])?.broadcast(&shape)?)
    })
}

fn eye_like(op: &ops::EyeLike, node: &mut OpBuilder) -> Result<EncodeFn> {
    let dtype = match op.dtype {
        Some(dtype) => ValueType::Tensor(dtype),
        None => node.dtype(0)?,
    };
    if dtype != ValueType::Tensor(DataType::Float) {
        return unsupported(format!("unsupported type {dtype}"));
    }
    let x = node.float_or_int(0)?;
    let k = op.k;
    Ok(one_output(move |inputs, encoder| {
        let &[rows, cols] = inputs.tensor(x).shape() else {
            return unsupported("input is not a matrix");
        };
        Ok(encoder.eye([rows, cols], k)?)
    }))
}

fn one_hot(axis: isize, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (indices, depth) = (node.tensor(0, DataType::Int32)?, node.int(1)?);
    let values = node.constant_floats(2).map(|values| values.to_vec());
    let Some(&[off_value, on_value]) = values.as_deref() else {
        return unsupported("values are not two constant floats");
    };
    Ok(one_output(move |inputs, encoder| {
        let indices = inputs.tensor(indices);
        let axis = ops::resolve_axis(indices.ndim() + 1, axis)?;
        let depth = inputs.int_scalar(&depth)?;
        let depth = usize::try_from(depth)
            .ok()
            .filter(|depth| *depth > 0)
            .ok_or_else(|| RunOpError::unsupported("`depth` is not positive"))?;
        let result = encoder.one_hot(indices, depth, on_value, off_value)?;
        // Move the last dimension to its position in the output.
        let perm: Vec<usize> = (0..axis)
            .chain([indices.ndim()])
            .chain(axis..indices.ndim())
            .collect();
        Ok(result.permute(&perm)?)
    }))
}

fn range(node: &mut OpBuilder) -> Result<EncodeFn> {
    let start = node.float_scalar(0)?;
    let limit = node.float_scalar(1)?;
    let delta = node.float_scalar(2)?;
    Ok(one_output(move |inputs, encoder| {
        let start = inputs.float_scalar(&start)?;
        let limit = inputs.float_scalar(&limit)?;
        let delta = inputs.float_scalar(&delta)?;
        let len = f32::seq_len(start, limit, delta)
            .map_err(|_| RunOpError::unsupported("invalid range"))?;
        Ok(encoder.range(start, delta, len)?)
    }))
}

fn concat(op: &ops::Concat, node: &mut OpBuilder) -> Result<EncodeFn> {
    let xs = (0..node.operands.len())
        .map(|index| node.float(index))
        .collect::<Result<Vec<_>>>()?;
    if xs.is_empty() {
        return unsupported("missing input");
    }
    let axis = op.axis;
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(xs[0]);
        let axis = ops::resolve_axis(x.ndim(), axis)?;
        let tensors: Vec<GpuTensor> = xs.iter().map(|x| inputs.tensor(*x).clone()).collect();
        Ok(encoder.concat(&tensors, axis)?)
    }))
}

fn depth_to_space(op: &ops::DepthToSpace, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let (block, mode) = (op.block_size as usize, op.mode);
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let &[batch, channels, height, width] = x.shape() else {
            return unsupported("input is not 4D");
        };
        if block == 0 || !channels.is_multiple_of(block * block) {
            return unsupported("channels are not a multiple of the block's area");
        }
        let new_channels = channels / (block * block);
        let blocks = match mode {
            ops::DepthToSpaceMode::DepthColumnRow => x
                .split_dim(1, &[block, block, new_channels])?
                .permute(&[0, 3, 4, 1, 5, 2])?,
            ops::DepthToSpaceMode::ColumnRowDepth => x
                .split_dim(1, &[new_channels, block, block])?
                .permute(&[0, 1, 4, 2, 5, 3])?,
        };
        Ok(encoder.reshape(
            &blocks,
            &[batch, new_channels, height * block, width * block],
        )?)
    }))
}

fn space_to_depth(op: &ops::SpaceToDepth, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let (block, mode) = (op.block_size as usize, op.mode);
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let &[batch, channels, height, width] = x.shape() else {
            return unsupported("input is not 4D");
        };
        if block == 0 || !height.is_multiple_of(block) || !width.is_multiple_of(block) {
            return unsupported("height or width is not a multiple of the block size");
        }
        let (new_height, new_width) = (height / block, width / block);
        let perm = match mode {
            ops::DepthToSpaceMode::DepthColumnRow => [0, 3, 5, 1, 2, 4],
            ops::DepthToSpaceMode::ColumnRowDepth => [0, 1, 3, 5, 2, 4],
        };
        let blocks = x
            .split_dim(3, &[new_width, block])?
            .split_dim(2, &[new_height, block])?
            .permute(&perm)?;
        Ok(encoder.reshape(
            &blocks,
            &[batch, channels * block * block, new_height, new_width],
        )?)
    }))
}

fn expand(node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, shape) = (node.float(0)?, node.int(1)?);
    Ok(one_output(move |inputs, _encoder| {
        let x = inputs.tensor(x);
        let shape = inputs.int_vec(&shape)?;
        let shape = expand_output_shape(x.shape(), &shape.as_slice().into())?;
        Ok(x.broadcast(&shape)?)
    }))
}

fn flatten(op: &ops::Flatten, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let axis = op.axis;
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        Ok(encoder.reshape(x, &flattened_shape(x.shape(), axis)?)?)
    }))
}

fn gather(op: &ops::Gather, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, indices) = (node.float(0)?, node.int(1)?);
    let axis = op.axis;
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let axis = ops::resolve_axis(x.ndim(), axis)?;
        let size = x.shape()[axis];
        let indices = inputs.int(&indices)?;
        let resolved = indices
            .iter()
            .map(|&index| Ok(ops::try_resolve_index(size, index)? as i32))
            .collect::<std::result::Result<Vec<i32>, OpError>>()
            .map_err(|_| RunOpError::unsupported("invalid index"))?;
        if indices.ndim() == 0 {
            let index = resolved[0] as usize;
            Ok(x.slice(axis, index, index + 1)?.squeeze(axis)?)
        } else {
            Ok(encoder.gather(x, axis, &resolved, indices.shape())?)
        }
    }))
}

fn gather_elements(axis: isize, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, indices) = (node.float(0)?, node.tensor(1, DataType::Int32)?);
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let axis = ops::resolve_axis(x.ndim(), axis)?;
        Ok(encoder.gather_elements(x, inputs.tensor(indices), axis)?)
    }))
}

/// Select entries using indices for several dimensions.
fn gather_nd(batch_dims: usize, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, indices) = (node.float(0)?, node.int(1)?);
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let indices = inputs.int(&indices)?;
        let Some((&index_len, out_shape)) = indices.shape().split_last() else {
            return unsupported("indices are a scalar");
        };
        let n_dims = batch_dims + index_len;
        if index_len == 0
            || n_dims > x.ndim()
            || batch_dims > out_shape.len()
            || x.shape()[..batch_dims] != out_shape[..batch_dims]
        {
            return unsupported("shape of indices doesn't match the input");
        }

        // Combine the dimensions which are indexed, and convert the indices to match.
        let (outer_shape, entry_shape) = x.shape().split_at(n_dims);
        let index_shape = &outer_shape[batch_dims..];
        let batch_len: usize = index_shape.iter().product();
        let n_batches: usize = out_shape[..batch_dims].iter().product();
        let n_indices: usize = out_shape[batch_dims..].iter().product();
        let entries: usize = outer_shape.iter().product();
        if i32::try_from(entries).is_err() {
            return unsupported("tensor is too large");
        }
        let index_values = indices.to_vec();
        let mut resolved = Vec::with_capacity(n_batches * n_indices);
        for (i, index) in index_values.chunks(index_len).enumerate() {
            let mut entry = 0;
            for (&index, &size) in index.iter().zip(index_shape) {
                entry = entry * size + ops::try_resolve_index(size, index)?;
            }
            resolved.push((i / n_indices * batch_len + entry) as i32);
        }
        let x = encoder.reshape(x, &[&[entries], entry_shape].concat())?;
        Ok(encoder.gather(&x, 0, &resolved, out_shape)?)
    }))
}

fn scatter_elements(axis: isize, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let indices = node.tensor(1, DataType::Int32)?;
    let updates = node.float(2)?;
    Ok(one_output(move |inputs, encoder| {
        let [x, indices, updates] = [x, indices, updates].map(|input| inputs.tensor(input));
        let axis = ops::resolve_axis(x.ndim(), axis)?;
        Ok(encoder.scatter_elements(x, indices, updates, axis)?)
    }))
}

fn scatter_nd(op: &ops::ScatterND, node: &mut OpBuilder) -> Result<EncodeFn> {
    if op.reduction.is_some() {
        return unsupported("reduction is not supported");
    }
    let x = node.float(0)?;
    let indices = node.tensor(1, DataType::Int32)?;
    let updates = node.float(2)?;
    Ok(one_output(move |inputs, encoder| {
        let [x, indices, updates] = [x, indices, updates].map(|input| inputs.tensor(input));
        Ok(encoder.scatter_nd(x, indices, updates)?)
    }))
}

fn pad(op: &ops::Pad, node: &mut OpBuilder) -> Result<EncodeFn> {
    if node.has_input(3) {
        return unsupported("axes input is not supported");
    }
    let (x, padding) = (node.float(0)?, node.int(1)?);
    let mode = op.mode;
    let value = match mode {
        ops::PadMode::Constant => node.constant_scalar(2, 0.)?,
        ops::PadMode::Reflect | ops::PadMode::Edge | ops::PadMode::Wrap => 0.,
    };
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let padding = inputs.int_vec(&padding)?;
        if padding.len() != x.ndim() * 2 {
            return unsupported("invalid padding length");
        }
        let (starts, ends) = padding.split_at(x.ndim());

        // Negative padding removes elements.
        let mut inner = x.clone();
        for (dim, (start, end)) in starts.iter().zip(ends).enumerate() {
            let size = x.shape()[dim];
            let start = start.min(&0).unsigned_abs() as usize;
            let end = size.checked_sub(end.min(&0).unsigned_abs() as usize);
            match end {
                Some(end) if start <= end => inner = inner.slice(dim, start, end)?,
                _ => return unsupported("padding removes too many elements"),
            }
        }
        let added: Vec<_> = starts
            .iter()
            .zip(ends)
            .map(|(start, end)| (*start.max(&0) as usize, *end.max(&0) as usize))
            .collect();
        if mode == ops::PadMode::Constant {
            return Ok(encoder.pad(&inner, &added, value)?);
        }

        let mut result = inner;
        for (dim, (start, end)) in added.into_iter().enumerate() {
            if (start, end) == (0, 0) {
                continue;
            }
            let size = result.shape()[dim];
            if size == 0 {
                return unsupported("padded dimension is empty");
            }
            if let Some(indices) = mode.source_indices(size, start, end) {
                result = encoder.gather(&result, dim, &indices, &[indices.len()])?;
            }
        }
        Ok(result)
    }))
}

fn repeat_interleave(op: &ops::RepeatInterleave, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let (axis, repeats) = (op.axis, op.repeats);
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        if axis >= x.ndim() {
            return unsupported("axis is invalid");
        }
        let mut repeated_shape = x.shape().to_vec();
        repeated_shape.insert(axis + 1, repeats);
        let mut out_shape = x.shape().to_vec();
        out_shape[axis] *= repeats;

        let repeated = x.unsqueeze(axis + 1)?.broadcast(&repeated_shape)?;
        Ok(encoder.reshape(&repeated, &out_shape)?)
    }))
}

fn reshape(op: &ops::Reshape, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, shape) = (node.float(0)?, node.int(1)?);
    let allow_zero = op.allow_zero;
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let shape = inputs.int_vec(&shape)?;
        let shape = resolve_shape(
            x.shape(),
            &NdTensorView::from_data([shape.len()], shape.as_slice()),
            allow_zero,
        )?;
        Ok(encoder.reshape(x, &shape)?)
    }))
}

fn grid_sample(align_corners: bool, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, coords) = (node.float(0)?, node.float(1)?);
    Ok(one_output(move |inputs, encoder| {
        Ok(encoder.grid_sample(inputs.tensor(x), inputs.tensor(coords), align_corners)?)
    }))
}

/// Specifies the output size of a resize operation.
enum ResizeTarget {
    Scales(Vec<f32>),
    Sizes(IntInput),
}

fn resize(op: &ops::Resize, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let target = match node.constant_floats(2) {
        Some(scales) if !scales.is_empty() => ResizeTarget::Scales(scales.to_vec()),
        _ => ResizeTarget::Sizes(node.int(3)?),
    };
    let (mode, coord_mode, nearest_mode) = (op.mode, op.coord_mode, op.nearest_mode);
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let geometry = match &target {
            ResizeTarget::Scales(scales) => {
                let scales = NdTensorView::from_data([scales.len()], scales.as_slice());
                calc_output_size(x.shape(), ops::ResizeTarget::Scales(scales))?
            }
            ResizeTarget::Sizes(sizes) => {
                let sizes = inputs.int_vec(sizes)?;
                let sizes = NdTensorView::from_data([sizes.len()], sizes.as_slice());
                calc_output_size(x.shape(), ops::ResizeTarget::Sizes(sizes))?
            }
        };
        let interpolation = match mode {
            ops::ResizeMode::Nearest => None,
            ops::ResizeMode::Linear => Some(Interpolation::Linear),
            ops::ResizeMode::Cubic { coeff_a } => Some(Interpolation::Cubic { coeff: coeff_a }),
        };
        if let Some(interpolation) = interpolation {
            let (&[batch, channels, ..], &[out_batch, out_channels, _, _]) =
                (x.shape(), geometry.sizes.as_slice())
            else {
                return unsupported("linear and cubic resizes are only supported for 4D inputs");
            };
            if [batch, channels] != [out_batch, out_channels] {
                return unsupported("only the last two dimensions can be resized");
            }
            if x.shape() == geometry.sizes {
                return Ok(x.clone());
            }
            let axes = [2, 3].map(|axis| {
                let out_size = geometry.sizes[axis];
                let inv_scale = geometry.inv_scales[axis];
                let (scale, offset) =
                    input_coord_transform(inv_scale, coord_mode, x.shape()[axis], out_size);
                ResizeAxis {
                    out_size,
                    scale,
                    offset,
                }
            });
            return Ok(encoder.resize(x, axes, interpolation)?);
        }

        let mut result = x.clone();
        for (axis, &out_size) in geometry.sizes.iter().enumerate() {
            let in_size = x.shape()[axis];
            if in_size == out_size {
                continue;
            }
            let indices: Vec<i32> = (0..out_size)
                .map(|i| {
                    nearest_input_coord(
                        i,
                        geometry.inv_scales[axis],
                        nearest_mode,
                        coord_mode,
                        in_size,
                        out_size,
                    ) as i32
                })
                .collect();
            result = encoder.gather(&result, axis, &indices, &[out_size])?;
        }
        Ok(result)
    }))
}

fn reverse_sequence(op: &ops::ReverseSequence, node: &mut OpBuilder) -> Result<EncodeFn> {
    let time_first = match (op.batch_axis, op.time_axis) {
        (0, 1) => false,
        (1, 0) => true,
        _ => return unsupported("axes are not the first two"),
    };
    let (x, lengths) = (node.float(0)?, node.int(1)?);
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let lengths = inputs.int_vec(&lengths)?;
        if x.ndim() < 2 {
            return unsupported("input has too few dimensions");
        }
        let mut perm: Vec<usize> = (0..x.ndim()).collect();
        if time_first {
            perm.swap(0, 1);
        }
        let result = encoder.reverse_sequence(&x.permute(&perm)?, &lengths)?;
        Ok(result.permute(&perm)?)
    }))
}

fn slice(node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let (starts, ends) = (node.int(1)?, node.int(2)?);
    let (axes, steps) = (node.optional_int(3)?, node.optional_int(4)?);
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let starts = inputs.int_vec(&starts)?;
        let ends = inputs.int_vec(&ends)?;
        let axes = inputs.optional_int_vec(&axes)?;
        let steps = inputs.optional_int_vec(&steps)?;
        let ranges = slice_ranges(
            x.shape(),
            &starts.as_slice().into(),
            &ends.as_slice().into(),
            axes.as_ref().map(|axes| axes.as_slice().into()).as_ref(),
            steps.as_ref().map(|steps| steps.as_slice().into()).as_ref(),
        )?;

        let mut result = x.clone();
        for (axis, range) in ranges.into_iter().enumerate() {
            let size = x.shape()[axis];
            let step = range.step();
            let range = range.resolve_clamped(size);
            if step > 0 {
                result = result
                    .slice(axis, range.start, range.end)?
                    .step_by(axis, step as usize)?;
            } else {
                // `range` counts backwards from the last index.
                let indices: Vec<i32> = range
                    .step_by(step.unsigned_abs())
                    .map(|index| (size - 1 - index) as i32)
                    .collect();
                result = encoder.gather(&result, axis, &indices, &[indices.len()])?;
            }
        }
        Ok(result)
    }))
}

fn split(op: &ops::Split, node: &mut OpBuilder) -> Result<EncodeFn> {
    let n_outputs = node.outputs.len();
    if op
        .num_outputs
        .is_some_and(|num_outputs| num_outputs as usize != n_outputs)
    {
        return unsupported("some outputs are unused");
    }
    let (x, sizes) = (node.float(0)?, node.optional_int(1)?);
    let axis = op.axis;
    Ok(Box::new(move |inputs, _encoder| {
        let x = inputs.tensor(x);
        let axis = ops::resolve_axis(x.ndim(), axis)?;
        let sizes = inputs.optional_int_vec(&sizes)?;
        let sizes = match &sizes {
            Some(sizes) => SplitSizes::from(sizes.as_slice()),
            None => SplitSizes::NumSplits(n_outputs as u32),
        };
        let ranges = sizes.get_ranges(x.shape(), axis)?;
        if ranges.len() < n_outputs {
            return unsupported("too few split sizes");
        }
        Ok(ranges
            .into_iter()
            .map(|range| x.slice(axis, range.start, range.end))
            .collect::<std::result::Result<_, _>>()?)
    }))
}

fn squeeze(node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, axes) = (node.float(0)?, node.optional_int(1)?);
    Ok(one_output(move |inputs, _encoder| {
        let x = inputs.tensor(x);
        let axes = match &axes {
            Some(axes) => ops::resolve_axes(x.ndim(), inputs.int_vec(axes)?.iter())?.to_vec(),
            None => (0..x.ndim()).filter(|dim| x.shape()[*dim] == 1).collect(),
        };
        Ok(axes
            .iter()
            .rev()
            .try_fold(x.clone(), |x, axis| x.squeeze(*axis))?)
    }))
}

fn tile(node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, repeats) = (node.float(0)?, node.int(1)?);
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let repeats = inputs.sizes(&repeats)?;
        if repeats.len() != x.ndim() || repeats.contains(&0) {
            return unsupported("invalid repeats");
        }
        let mut result = x.clone();
        for (dim, repeats) in repeats.into_iter().enumerate() {
            if repeats > 1 {
                result = encoder.concat(&vec![result; repeats], dim)?;
            }
        }
        Ok(result)
    }))
}

fn transpose(op: &ops::Transpose, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let perm = op.perm.clone();
    Ok(one_output(move |inputs, _encoder| {
        let x = inputs.tensor(x);
        Ok(match &perm {
            Some(perm) => x.permute(perm)?,
            None => x.permute(&(0..x.ndim()).rev().collect::<Vec<_>>())?,
        })
    }))
}

fn trilu(upper: bool, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, k) = (node.float(0)?, node.optional_int(1)?);
    Ok(one_output(move |inputs, encoder| {
        let k = match &k {
            Some(k) => inputs.int_scalar(k)?,
            None => 0,
        };
        Ok(encoder.triangle(inputs.tensor(x), k, upper, 0.)?)
    }))
}

fn unsqueeze(node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, axes) = (node.float(0)?, node.int(1)?);
    Ok(one_output(move |inputs, _encoder| {
        let x = inputs.tensor(x);
        let axes = inputs.int_vec(&axes)?;
        let resolved = ops::resolve_axes(x.ndim() + axes.len(), axes.iter())?;
        if resolved.len() != axes.len() {
            return unsupported("axes are not unique");
        }
        Ok(resolved
            .iter()
            .try_fold(x.clone(), |x, axis| x.unsqueeze(*axis))?)
    }))
}

fn where_op(node: &mut OpBuilder) -> Result<EncodeFn> {
    let condition = node.tensor(0, DataType::Int32)?;
    let (x, y) = (node.float(1)?, node.float(2)?);
    Ok(one_output(move |inputs, encoder| {
        let [condition, x, y] = [condition, x, y].map(|input| inputs.tensor(input));
        Ok(encoder.select(condition, x, y)?)
    }))
}
