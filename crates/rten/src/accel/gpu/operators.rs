//! GPU implementations of operators.
//!
//! There is a function for each operator, or group of similar operators. When a
//! model is loaded, this checks whether the GPU supports the operator and
//! declares its inputs. It returns another function, which records the GPU
//! commands for the operator each time the model is run.

use std::borrow::Cow;

use rten_gpu::Tensor as GpuTensor;
use rten_gpu::{BinaryOp, Encoder, GpuError, PoolOp, ReduceOp, ResizeAxis, UnaryOp, Window};
use rten_shape_inference::einsum_parser::EinsumExpr;
use rten_tensor::prelude::*;
use rten_tensor::{NdTensorView, Tensor, TensorView};

use crate::accel::{AcceleratorError, HostValues, RunOpError};
use crate::graph::{Constant, Dimension, Graph, NodeId, OperatorNode, TypedConstant};
use crate::operator::{OpError, Operator};
use crate::ops;
use crate::ops::conv_transpose::conv_transpose_output_size_and_padding;
use crate::ops::layout::{expand_output_shape, flattened_shape, resolve_shape};
use crate::ops::pooling::{RoundMode, calc_output_size_and_padding};
use crate::ops::resize::{calc_output_size, input_coord_transform, nearest_input_coord};
use crate::ops::slice::slice_ranges;
use crate::ops::split::SplitSizes;
use crate::ops::transform_inputs::TransformInputs;
use crate::value::{DataType, ValueType, ValueView};

/// Matrix multiplications with at least this many weights are worth running on
/// the GPU.
const MIN_HEAVY_WEIGHTS: usize = 1 << 16;

/// Convolutions with at least this many weights are worth running on the GPU.
///
/// This is smaller than [`MIN_HEAVY_WEIGHTS`] because each weight is usually
/// used many more times.
const MIN_HEAVY_CONV_WEIGHTS: usize = 1 << 14;

type Result<T> = std::result::Result<T, RunOpError>;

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

/// Describes when it is worthwhile to run an operator on the GPU.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum OpSupport {
    /// The operator is only worth running on the GPU if an input is already
    /// there.
    Light,

    /// The operator does enough work to make copying its inputs to the GPU
    /// worthwhile.
    Heavy,
}

/// An operator that can run on the GPU.
pub struct GpuOp {
    /// Inputs which must be copied to the GPU before calling `encode`.
    pub inputs: Vec<GpuInput>,

    pub support: OpSupport,

    /// Records the operator's commands and returns its outputs.
    pub encode: EncodeFn,
}

/// A floating point input to a [`GpuOp`].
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

/// Check that a parameter, such as a bias, is a vector with the expected length.
///
/// This doesn't allow vectors with one element to be broadcast.
fn check_vector(param: &GpuTensor, len: usize) -> Result<()> {
    if param.shape() == [len] {
        Ok(())
    } else {
        unsupported("scale or bias has wrong shape")
    }
}

type EncodeFn = Box<dyn Fn(&InputValues, &mut Encoder) -> Result<Vec<GpuTensor>> + Send + Sync>;

/// Create an [`EncodeFn`] for an operator with one output.
fn one_output(
    encode: impl Fn(&InputValues, &mut Encoder) -> Result<GpuTensor> + Send + Sync + 'static,
) -> EncodeFn {
    Box::new(move |inputs, encoder| Ok(vec![encode(inputs, encoder)?]))
}

/// Refers to an operator's floating point input, which is stored on the GPU.
#[derive(Copy, Clone)]
struct FloatInput(usize);

/// Refers to an operator's integer input.
///
/// These are read by the CPU when the operator is recorded.
enum IntInput {
    Constant(Tensor<i32>),
    Value(NodeId),
}

/// Values of an operator's inputs.
pub struct InputValues<'a, 'v> {
    /// Tensors for each entry in [`GpuOp::inputs`].
    pub tensors: Vec<GpuTensor>,
    pub host_values: &'a HostValues<'v>,
}

impl InputValues<'_, '_> {
    fn float(&self, input: FloatInput) -> &GpuTensor {
        &self.tensors[input.0]
    }

    fn int<'b>(&'b self, input: &'b IntInput) -> Result<TensorView<'b, i32>> {
        match input {
            IntInput::Constant(value) => Ok(value.view()),
            IntInput::Value(id) => match (self.host_values)(*id) {
                Some(ValueView::Int32Tensor(view)) => Ok(view),
                _ => unsupported("expected integer input"),
            },
        }
    }

    /// Get the value of an input which should be a vector.
    fn int_vec(&self, input: &IntInput) -> Result<Vec<i32>> {
        Ok(self.int(input)?.to_vec())
    }

    /// Get the value of an input which should be a vector of sizes.
    fn sizes(&self, input: &IntInput) -> Result<Vec<usize>> {
        self.int_vec(input)?
            .into_iter()
            .map(|size| usize::try_from(size).map_err(|_| RunOpError::unsupported("invalid size")))
            .collect()
    }
}

/// An operator input, before its use is known.
struct Operand {
    id: NodeId,
    perm: Option<Vec<usize>>,
}

/// Provides details of an operator in a graph and collects information about how
/// to run it.
struct OpBuilder<'a> {
    graph: &'a Graph,
    operands: Vec<Option<Operand>>,
    n_outputs: usize,
    inputs: Vec<GpuInput>,
    support: OpSupport,
}

impl<'a> OpBuilder<'a> {
    fn has_input(&self, index: usize) -> bool {
        self.operands
            .get(index)
            .is_some_and(|input| input.is_some())
    }

    fn operand(&self, index: usize) -> Result<&Operand> {
        self.operands
            .get(index)
            .and_then(|operand| operand.as_ref())
            .ok_or_else(|| RunOpError::unsupported("missing input"))
    }

    /// Declare an input which contains floats.
    fn float(&mut self, index: usize) -> Result<FloatInput> {
        let Operand { id, perm } = self.operand(index)?;
        let (id, perm) = (*id, perm.clone());
        match self.graph.get_node(id).and_then(|node| node.dtype()) {
            Some(ValueType::Tensor(DataType::Float)) => {}
            Some(other) => return unsupported(format!("unsupported type {other}")),
            None => return unsupported("unknown type"),
        }
        self.inputs.push(GpuInput { id, perm });
        Ok(FloatInput(self.inputs.len() - 1))
    }

    fn optional_float(&mut self, index: usize) -> Result<Option<FloatInput>> {
        self.has_input(index).then(|| self.float(index)).transpose()
    }

    /// Declare an input which contains integers.
    fn int(&self, index: usize) -> Result<IntInput> {
        let operand = self.operand(index)?;
        if operand.perm.is_some() {
            return unsupported("transposed integer input");
        }
        if let Some(constant) = self.constant(index) {
            return match TypedConstant::<i32>::as_typed_view(constant) {
                Some(view) => Ok(IntInput::Constant(view.to_tensor())),
                None => unsupported("constant is not an integer"),
            };
        }
        match self
            .graph
            .get_node(operand.id)
            .and_then(|node| node.dtype())
        {
            Some(ValueType::Tensor(DataType::Int32)) => Ok(IntInput::Value(operand.id)),
            _ => unsupported("expected integer input"),
        }
    }

    fn optional_int(&self, index: usize) -> Result<Option<IntInput>> {
        self.has_input(index).then(|| self.int(index)).transpose()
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
        if self
            .constant(1)
            .is_some_and(|weights| weights.layout().len() >= min_weights)
        {
            self.support = OpSupport::Heavy;
        }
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
            .map(|id| id.map(|id| Operand { id, perm: None }))
            .collect(),
        n_outputs: op_node.output_ids().len(),
        inputs: Vec::new(),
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
        support: node.support,
        encode,
    })
}

fn encode_fn(op: &dyn Operator, node: &mut OpBuilder) -> Result<EncodeFn> {
    macro_rules! match_op {
        ($($type:ident($op:pat) => $encode:expr,)*) => {
            $(
                if let Some($op) = op.downcast_ref::<ops::$type>() {
                    return $encode;
                }
            )*
        };
    }

    match_op! {
        // Unary operators
        Abs(_) => unary(UnaryOp::Abs, node),
        Ceil(_) => unary(UnaryOp::Ceil, node),
        Clip(_) => {
            let min = node.constant_scalar(1, f32::NEG_INFINITY)?;
            let max = node.constant_scalar(2, f32::INFINITY)?;
            unary(UnaryOp::Clip { min, max }, node)
        },
        Cos(_) => unary(UnaryOp::Cos, node),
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
        Identity(_) => unary(UnaryOp::Identity, node),
        LeakyRelu(op) => unary(UnaryOp::LeakyRelu { alpha: op.alpha }, node),
        Log(_) => unary(UnaryOp::Log, node),
        Neg(_) => unary(UnaryOp::Neg, node),
        Reciprocal(_) => unary(UnaryOp::Reciprocal, node),
        Relu(_) => unary(UnaryOp::Relu, node),
        Sigmoid(_) => unary(UnaryOp::Sigmoid, node),
        Silu(_) => unary(UnaryOp::Silu, node),
        Sin(_) => unary(UnaryOp::Sin, node),
        Softplus(_) => unary(UnaryOp::Softplus, node),
        Sqrt(_) => unary(UnaryOp::Sqrt, node),
        Swish(op) => unary(UnaryOp::Swish { alpha: op.alpha }, node),
        Tanh(_) => unary(UnaryOp::Tanh, node),

        // Binary operators
        Add(_) => binary(BinaryOp::Add, node),
        Div(_) => binary(BinaryOp::Div, node),
        Max(_) => binary(BinaryOp::Max, node),
        Min(_) => binary(BinaryOp::Min, node),
        Mul(_) => binary(BinaryOp::Mul, node),
        Pow(_) => binary(BinaryOp::Pow, node),
        Sub(_) => binary(BinaryOp::Sub, node),

        // Matrix multiplication
        Einsum(op) => einsum(op, node),
        FusedMatMul(op) => matmul(op.alpha.unwrap_or(1.), node),
        Gemm(op) => gemm(op, node),
        GroupedQueryAttentionMatMul(op) => grouped_matmul(op, node),
        MatMul(_) => matmul(1., node),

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
        GlobalAveragePool(_) => global_average_pool(node),
        MaxPool(op) => {
            pool(PoolOp::Max, &op.kernel_size, &op.padding, &op.strides, op.ceil_mode, node)
        },

        // Normalization
        AddSoftmax(op) => softmax(-1, op.flush_nans_to_zero, true, node),
        InstanceNormalization(op) => instance_norm(op, node),
        LayerNormalization(op) => layer_norm(op.axis, op.epsilon, false, node),
        RMSNormalization(op) => layer_norm(op.axis, op.epsilon, true, node),
        Softmax(op) => softmax(op.axis, op.flush_nans_to_zero, false, node),

        // Reduction
        ReduceL2(op) => {
            reduce(ReduceOp::L2, &op.axes, op.keep_dims, op.noop_with_empty_axes, node)
        },
        ReduceMax(op) => {
            reduce(ReduceOp::Max, &op.axes, op.keep_dims, op.noop_with_empty_axes, node)
        },
        ReduceMean(op) => {
            reduce(ReduceOp::Mean, &op.axes, op.keep_dims, op.noop_with_empty_axes, node)
        },
        ReduceSum(op) => {
            reduce(ReduceOp::Sum, &op.axes, op.keep_dims, op.noop_with_empty_axes, node)
        },

        // Layout and indexing
        Concat(op) => concat(op, node),
        Expand(_) => expand(node),
        Flatten(op) => flatten(op, node),
        Gather(op) => gather(op, node),
        Pad(op) => pad(op, node),
        Reshape(op) => reshape(op, node),
        Resize(op) => resize(op, node),
        Slice(_) => slice(node),
        Split(op) => split(op, node),
        Squeeze(_) => squeeze(node),
        Tile(_) => tile(node),
        Transpose(op) => transpose(op, node),
        Unsqueeze(_) => unsqueeze(node),
        Where(_) => where_op(node),
    }
    unsupported("operator not supported")
}

fn unary(op: UnaryOp, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    Ok(one_output(move |inputs, encoder| {
        Ok(encoder.unary(op, inputs.float(x))?)
    }))
}

fn binary(op: BinaryOp, node: &mut OpBuilder) -> Result<EncodeFn> {
    if node.operands.len() != 2 {
        return unsupported("operator does not have two inputs");
    }
    let (x, y) = (node.float(0)?, node.float(1)?);
    Ok(one_output(move |inputs, encoder| {
        Ok(encoder.binary(op, inputs.float(x), inputs.float(y))?)
    }))
}

fn matmul(alpha: f32, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, y, bias) = (node.float(0)?, node.float(1)?, node.optional_float(2)?);
    for index in 0..2 {
        if node.dims(index)?.len() < 2 {
            return unsupported("vector inputs are not supported");
        }
    }
    node.set_support_from_weights(MIN_HEAVY_WEIGHTS);

    Ok(one_output(move |inputs, encoder| {
        let result = encoder.matmul(inputs.float(x), inputs.float(y), alpha)?;
        match bias {
            Some(bias) => {
                let bias = inputs.float(bias);
                check_vector(bias, result.shape()[result.ndim() - 1])?;
                Ok(encoder.binary(BinaryOp::Add, &result, bias)?)
            }
            None => Ok(result),
        }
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
        let (x, y) = (inputs.float(x), inputs.float(y));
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
        let result = encoder.matmul(
            &transpose(x, transpose_a)?,
            &transpose(y, transpose_b)?,
            alpha,
        )?;
        match bias {
            Some(bias) if beta != 0. => {
                // The bias can't change the shape of the output.
                let bias = inputs.float(bias).broadcast(result.shape())?;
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
        let (x, y) = (inputs.float(x), inputs.float(y));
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

/// A two-input einsum converted to a matrix multiplication.
struct EinsumMatMul {
    /// Order of the first input's dimensions for the matmul. This is batch
    /// dimensions, followed by row dimensions and then summed dimensions.
    a_perm: Vec<usize>,

    /// Order of the second input's dimensions. This is batch dimensions,
    /// followed by summed dimensions and then column dimensions.
    b_perm: Vec<usize>,

    n_batch: usize,
    n_sum: usize,

    /// Permutation of `[batch, row, column]` dimensions to the output order.
    out_perm: Vec<usize>,
}

impl EinsumMatMul {
    /// Return the matmul for an equation, or `None` if it is unsupported.
    fn new(equation: &str) -> Option<EinsumMatMul> {
        let expr = EinsumExpr::parse(equation).ok()?;
        let [a, b] = expr.inputs.as_slice() else {
            return None;
        };
        let out = &expr.output;
        // Repeated labels and `...` are not supported.
        let is_term = |term: &str| {
            term.chars()
                .enumerate()
                .all(|(i, c)| c.is_ascii_alphabetic() && term.find(c) == Some(i))
        };
        if !is_term(a) || !is_term(b) {
            return None;
        }

        let select = |term: &str, in_other: bool, in_out: bool, other: &str| -> Vec<char> {
            term.chars()
                .filter(|&c| other.contains(c) == in_other && out.contains(c) == in_out)
                .collect()
        };
        let batch = select(a, true, true, b);
        let sum = select(a, true, false, b);
        let rows = select(a, false, true, b);
        let cols = select(b, false, true, a);
        if batch.len() + sum.len() + rows.len() != a.len()
            || batch.len() + sum.len() + cols.len() != b.len()
            || batch.len() + rows.len() + cols.len() != out.len()
        {
            return None;
        }

        let perm = |term: &str, dims: [&[char]; 3]| -> Vec<usize> {
            dims.concat()
                .iter()
                .map(|&c| term.find(c).expect("should contain label"))
                .collect()
        };
        let result_dims: String = batch.iter().chain(&rows).chain(&cols).collect();
        Some(EinsumMatMul {
            a_perm: perm(a, [&batch, &rows, &sum]),
            b_perm: perm(b, [&batch, &sum, &cols]),
            n_batch: batch.len(),
            n_sum: sum.len(),
            out_perm: out
                .chars()
                .map(|c| result_dims.find(c).expect("should contain label"))
                .collect(),
        })
    }
}

fn einsum(op: &ops::Einsum, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, y) = (node.float(0)?, node.float(1)?);
    let Some(einsum) = EinsumMatMul::new(&op.equation) else {
        return unsupported("equation is not supported");
    };
    Ok(one_output(move |inputs, encoder| {
        let (x, y) = (inputs.float(x), inputs.float(y));
        if x.ndim() != einsum.a_perm.len() || y.ndim() != einsum.b_perm.len() {
            return unsupported("equation doesn't match input shapes");
        }
        let (x, y) = (x.permute(&einsum.a_perm)?, y.permute(&einsum.b_perm)?);
        let (batch, x_dims) = x.shape().split_at(einsum.n_batch);
        let (rows, x_sum) = x_dims.split_at(x_dims.len() - einsum.n_sum);
        let (y_batch, y_dims) = y.shape().split_at(einsum.n_batch);
        let (y_sum, cols) = y_dims.split_at(einsum.n_sum);
        if batch != y_batch || x_sum != y_sum {
            return unsupported("equation doesn't match input shapes");
        }
        let len = |dims: &[usize]| dims.iter().product::<usize>();
        let a = encoder.reshape(&x, &[len(batch), len(rows), len(x_sum)])?;
        let b = encoder.reshape(&y, &[len(batch), len(x_sum), len(cols)])?;
        let result = encoder.matmul(&a, &b, 1.)?;
        Ok(encoder
            .reshape(&result, &[batch, rows, cols].concat())?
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
    let to_2d = |values: &[usize]| match *values {
        [x] => Ok([1, x]),
        [y, x] => Ok([y, x]),
        _ => unsupported("only 1D and 2D convolution and pooling are supported"),
    };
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

/// Add a bias with an element for each channel to the output of a convolution.
fn add_channel_bias(
    result: GpuTensor,
    bias: Option<&GpuTensor>,
    encoder: &mut Encoder,
) -> Result<GpuTensor> {
    match bias {
        Some(bias) => {
            check_vector(bias, result.shape()[1])?;
            let bias = bias.unsqueeze(1)?.unsqueeze(2)?;
            Ok(encoder.binary(BinaryOp::Add, &result, &bias)?)
        }
        None => Ok(result),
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
        let x = inputs.float(x);
        let is_1d = x.ndim() == 3;
        let x = expand_1d_to_2d(x)?;
        let weights = expand_1d_to_2d(inputs.float(weights))?;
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
        let result = encoder.conv(&x, &weights, groups, &window)?;
        let result = add_channel_bias(result, bias.map(|bias| inputs.float(bias)), encoder)?;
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
        let x = inputs.float(x);
        let is_1d = x.ndim() == 3;
        let x = expand_1d_to_2d(x)?;
        let weights = expand_1d_to_2d(inputs.float(weights))?;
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
        let result = encoder.conv_transpose(&x, &weights, &window)?;
        let result = add_channel_bias(result, bias.map(|bias| inputs.float(bias)), encoder)?;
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
    let kernel_size = match *kernel_size {
        [w] => [1, w],
        [h, w] => [h, w],
        _ => return unsupported("only 1D and 2D pooling are supported"),
    };
    let round_mode = if ceil_mode {
        RoundMode::Ceil
    } else {
        RoundMode::Floor
    };
    let (padding, strides) = (padding.clone(), strides.to_vec());
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.float(x);
        let is_1d = x.ndim() == 3;
        let x = expand_1d_to_2d(x)?;
        let window = conv_window(
            x.shape(),
            kernel_size,
            &padding,
            &strides,
            &[1, 1],
            round_mode,
        )?;
        // The divisor for windows that extend past the end padding
        // is not the kernel size.
        if ceil_mode && op == PoolOp::AverageWithPadding {
            let floor_window = conv_window(
                x.shape(),
                kernel_size,
                &padding,
                &strides,
                &[1, 1],
                RoundMode::Floor,
            )?;
            if window != floor_window {
                return unsupported("`ceil_mode` with partial windows is not supported");
            }
        }
        let result = encoder.pool(op, &x, kernel_size, &window)?;
        Ok(if is_1d { result.squeeze(2)? } else { result })
    }))
}

fn global_average_pool(node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.float(x);
        let n_dims = x
            .ndim()
            .checked_sub(2)
            .ok_or_else(|| RunOpError::unsupported("input has too few dimensions"))?;
        let result = encoder.reduce(ReduceOp::Mean, x, n_dims)?;
        Ok((0..n_dims).try_fold(result, |result, _| result.unsqueeze(2))?)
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
        let x = inputs.float(x);
        let axis = ops::resolve_axis(x.ndim(), axis)?;
        let last = x.ndim() - 1;
        if axis != last {
            let mut perm: Vec<usize> = (0..x.ndim()).collect();
            perm.swap(axis, last);
            let result = encoder.softmax(&x.permute(&perm)?, None, flush_nans_to_zero)?;
            Ok(result.permute(&perm)?)
        } else {
            let bias = bias.map(|bias| inputs.float(bias));
            Ok(encoder.softmax(x, bias, flush_nans_to_zero)?)
        }
    }))
}

fn layer_norm(
    axis: isize,
    epsilon: Option<f32>,
    rms: bool,
    node: &mut OpBuilder,
) -> Result<EncodeFn> {
    let (x, scale, bias) = (
        node.float(0)?,
        node.optional_float(1)?,
        node.optional_float(2)?,
    );
    let dims = node.dims(0)?;
    let axis = ops::resolve_axis(dims.len(), axis)?;
    for index in 1..3 {
        if node.has_input(index) && node.dims(index)? != dims[axis..] {
            return unsupported("scale or bias has unsupported shape");
        }
    }
    let n_dims = dims.len() - axis;
    let epsilon = epsilon.unwrap_or(1e-5);

    Ok(one_output(move |inputs, encoder| {
        let scale = scale.map(|scale| inputs.float(scale));
        let bias = bias.map(|bias| inputs.float(bias));
        Ok(encoder.layer_norm(inputs.float(x), n_dims, scale, bias, epsilon, rms)?)
    }))
}

fn instance_norm(op: &ops::InstanceNormalization, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, scale, bias) = (node.float(0)?, node.float(1)?, node.float(2)?);
    let epsilon = op.epsilon.unwrap_or(1e-5);
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.float(x);
        let n_dims = x
            .ndim()
            .checked_sub(2)
            .ok_or_else(|| RunOpError::unsupported("input has too few dimensions"))?;
        let channels = x.shape()[1];
        let expand = |param: &GpuTensor| -> Result<GpuTensor> {
            check_vector(param, channels)?;
            Ok((0..n_dims).try_fold(param.clone(), |param, _| param.unsqueeze(1))?)
        };
        let result = encoder.layer_norm(x, n_dims, None, None, epsilon, false)?;
        let result = encoder.binary(BinaryOp::Mul, &result, &expand(inputs.float(scale))?)?;
        Ok(encoder.binary(BinaryOp::Add, &result, &expand(inputs.float(bias))?)?)
    }))
}

fn reduce(
    op: ReduceOp,
    axes: &Option<Vec<i32>>,
    keep_dims: bool,
    noop_with_empty_axes: bool,
    node: &mut OpBuilder,
) -> Result<EncodeFn> {
    if noop_with_empty_axes {
        return unsupported("`noop_with_empty_axes` is not supported");
    }
    let x = node.float(0)?;
    let axes = match (node.optional_int(1)?, axes) {
        (Some(axes), _) => Some(axes),
        (None, Some(axes)) => Some(IntInput::Constant(Tensor::from(axes.clone()))),
        (None, None) => None,
    };
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.float(x);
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

fn concat(op: &ops::Concat, node: &mut OpBuilder) -> Result<EncodeFn> {
    let xs = (0..node.operands.len())
        .map(|index| node.float(index))
        .collect::<Result<Vec<_>>>()?;
    if xs.is_empty() {
        return unsupported("missing input");
    }
    let axis = op.axis;
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.float(xs[0]);
        let axis = ops::resolve_axis(x.ndim(), axis)?;
        let tensors: Vec<GpuTensor> = xs.iter().map(|x| inputs.float(*x).clone()).collect();
        Ok(encoder.concat(&tensors, axis)?)
    }))
}

fn expand(node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, shape) = (node.float(0)?, node.int(1)?);
    Ok(one_output(move |inputs, _encoder| {
        let x = inputs.float(x);
        let shape = inputs.int_vec(&shape)?;
        let shape = expand_output_shape(x.shape(), &shape.as_slice().into())?;
        Ok(x.broadcast(&shape)?)
    }))
}

fn flatten(op: &ops::Flatten, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let axis = op.axis;
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.float(x);
        Ok(encoder.reshape(x, &flattened_shape(x.shape(), axis)?)?)
    }))
}

/// Select entries from an axis of a tensor.
///
/// The axis is replaced by the dimensions in `index_shape`. `indices` must
/// be valid for the axis.
fn gather_axis(
    x: &GpuTensor,
    axis: usize,
    indices: &[i32],
    index_shape: &[usize],
    encoder: &mut Encoder,
) -> Result<GpuTensor> {
    // Move the axis to the front, then move the index dimensions that
    // replace it back.
    let perm: Vec<usize> = std::iter::once(axis)
        .chain((0..x.ndim()).filter(|dim| *dim != axis))
        .collect();
    let result = encoder.gather(&x.permute(&perm)?, indices, index_shape)?;
    let n_index_dims = index_shape.len();
    let perm: Vec<usize> = (n_index_dims..n_index_dims + axis)
        .chain(0..n_index_dims)
        .chain(n_index_dims + axis..result.ndim())
        .collect();
    Ok(result.permute(&perm)?)
}

fn gather(op: &ops::Gather, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, indices) = (node.float(0)?, node.int(1)?);
    let axis = op.axis;
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.float(x);
        let axis = ops::resolve_axis(x.ndim(), axis)?;
        let size = x.shape()[axis];
        let indices = inputs.int(&indices)?;
        let resolved = indices
            .iter()
            .map(|&index| Ok(ops::resolve_axis(size, index as isize)? as i32))
            .collect::<std::result::Result<Vec<i32>, OpError>>()
            .map_err(|_| RunOpError::unsupported("invalid index"))?;
        if indices.ndim() == 0 {
            let index = resolved[0] as usize;
            Ok(x.slice(axis, index, index + 1)?.squeeze(axis)?)
        } else {
            gather_axis(x, axis, &resolved, indices.shape(), encoder)
        }
    }))
}

fn pad(op: &ops::Pad, node: &mut OpBuilder) -> Result<EncodeFn> {
    if !matches!(op.mode, ops::PadMode::Constant) || node.has_input(3) {
        return unsupported("padding mode is not supported");
    }
    let (x, padding) = (node.float(0)?, node.int(1)?);
    let value = node.constant_scalar(2, 0.)?;
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.float(x);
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
        Ok(encoder.pad(&inner, &added, value)?)
    }))
}

fn reshape(op: &ops::Reshape, node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, shape) = (node.float(0)?, node.int(1)?);
    let allow_zero = op.allow_zero;
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.float(x);
        let shape = inputs.int_vec(&shape)?;
        let shape = resolve_shape(
            x.shape(),
            &NdTensorView::from_data([shape.len()], shape.as_slice()),
            allow_zero,
        )?;
        Ok(encoder.reshape(x, &shape)?)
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
        let x = inputs.float(x);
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
        if matches!(mode, ops::ResizeMode::Linear) {
            let (&[batch, channels, ..], &[out_batch, out_channels, _, _]) =
                (x.shape(), geometry.sizes.as_slice())
            else {
                return unsupported("linear resize is only supported for 4D inputs");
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
            return Ok(encoder.resize_linear(x, axes)?);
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
            result = gather_axis(&result, axis, &indices, &[out_size], encoder)?;
        }
        Ok(result)
    }))
}

fn slice(node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let (starts, ends) = (node.int(1)?, node.int(2)?);
    let (axes, steps) = (node.optional_int(3)?, node.optional_int(4)?);
    Ok(one_output(move |inputs, encoder| {
        let x = inputs.float(x);
        let starts = inputs.int_vec(&starts)?;
        let ends = inputs.int_vec(&ends)?;
        let axes = axes.as_ref().map(|axes| inputs.int_vec(axes)).transpose()?;
        let steps = steps
            .as_ref()
            .map(|steps| inputs.int_vec(steps))
            .transpose()?;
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
                result = gather_axis(&result, axis, &indices, &[indices.len()], encoder)?;
            }
        }
        Ok(result)
    }))
}

fn split(op: &ops::Split, node: &mut OpBuilder) -> Result<EncodeFn> {
    let n_outputs = node.n_outputs;
    if op
        .num_outputs
        .is_some_and(|num_outputs| num_outputs as usize != n_outputs)
    {
        return unsupported("some outputs are unused");
    }
    let (x, sizes) = (node.float(0)?, node.optional_int(1)?);
    let axis = op.axis;
    Ok(Box::new(move |inputs, _encoder| {
        let x = inputs.float(x);
        let axis = ops::resolve_axis(x.ndim(), axis)?;
        let sizes = sizes
            .as_ref()
            .map(|sizes| inputs.int_vec(sizes))
            .transpose()?;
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
        let x = inputs.float(x);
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
        let x = inputs.float(x);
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
        let x = inputs.float(x);
        Ok(match &perm {
            Some(perm) => x.permute(perm)?,
            None => x.permute(&(0..x.ndim()).rev().collect::<Vec<_>>())?,
        })
    }))
}

fn unsqueeze(node: &mut OpBuilder) -> Result<EncodeFn> {
    let (x, axes) = (node.float(0)?, node.int(1)?);
    Ok(one_output(move |inputs, _encoder| {
        let x = inputs.float(x);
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
    let (condition, x, y) = (node.int(0)?, node.float(1)?, node.float(2)?);
    Ok(one_output(move |inputs, encoder| {
        let condition = inputs.int(&condition)?;
        let condition = encoder.tensor(condition.to_contiguous().data(), condition.shape())?;
        Ok(encoder.select(&condition, inputs.float(x), inputs.float(y))?)
    }))
}
