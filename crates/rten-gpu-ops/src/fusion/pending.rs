//! Operations which can be combined with the one that follows them.

use rten_gpu::{Encoder, GpuError, Grid, KernelCall, Tensor};

use crate::algorithms::conv::{Conv, conv};
use crate::algorithms::matmul::{Attention, Bias, MatMul, MatMulOptions, attention, matmul};
use crate::fusion::expression::{Expression, Value};
use crate::kernels::depthwise_conv::{DepthwiseConv, DepthwiseConvInputs, DepthwiseConvParams};
use crate::kernels::params::{AttentionParams, MatMulParams, WindowParams};
use crate::kernels::softmax::{Softmax, SoftmaxInputs, SoftmaxParams};
use crate::options::{BinaryOp, UnaryOp};

/// Matrices which are multiplied to compute scores in attention.
#[derive(Clone)]
pub(crate) struct ScoreInputs {
    pub q: Tensor,
    pub k: Tensor,
    pub params: MatMulParams,
}

/// Computes the output of a [`PendingOp`].
pub(crate) enum Computation {
    /// Computes `softmax(q @ k * scale + bias)`.
    AttentionWeights {
        scores: ScoreInputs,
        bias: Option<Tensor>,
        op: Softmax,
        params: SoftmaxParams,
        grid: Grid,
    },
    /// Multiplies the result of `AttentionWeights` by `v`.
    Attention {
        q: Tensor,
        k: Tensor,
        v: Tensor,
        bias: Option<Tensor>,
        flush_nans: bool,
        params: AttentionParams,
    },
    Conv {
        input: Tensor,
        weights: Tensor,
        bias: Option<Tensor>,
        addend: Option<Tensor>,

        /// Operation to apply to the output.
        activation: UnaryOp,
        batch: u32,
        groups: u32,
        params: WindowParams,
    },
    ConvDepthwise {
        input: Tensor,
        weights: Tensor,
        bias: Option<Tensor>,

        /// Operation to apply to the output.
        activation: UnaryOp,

        /// Size of the kernel, if threads compute tiles of the output.
        tiled_kernel: Option<usize>,
        params: WindowParams,
        grid: Grid,
    },
    Elementwise(Expression),
    MatMul {
        a: Tensor,
        b: Tensor,
        bias: Option<Bias>,

        /// This has the same shape as the output. If it is not contiguous, it is added by a
        /// separate command.
        addend: Option<Tensor>,

        /// Operation to apply to the output.
        activation: UnaryOp,
        params: MatMulParams,
    },
}

/// An operation which has not been passed to the encoder.
///
/// The tensors must be valid for the parameters, as described by the functions which record
/// each operation.
pub(crate) struct PendingOp {
    pub computation: Computation,

    /// A contiguous tensor.
    pub out: Tensor,
    pub label: Option<u32>,
}

impl PendingOp {
    pub fn new(computation: Computation, out: Tensor, label: Option<u32>) -> PendingOp {
        PendingOp {
            computation,
            out,
            label,
        }
    }

    /// Return true if `tensor` is the output of this operation and has the same shape.
    pub fn computes(&self, tensor: &Tensor) -> bool {
        self.out.has_same_data(tensor) && self.out.shape() == tensor.shape()
    }

    /// Return the tensors that this operation reads.
    pub fn inputs(&self) -> impl Iterator<Item = &Tensor> {
        let mut expr_inputs: &[Tensor] = &[];
        let inputs = match &self.computation {
            Computation::AttentionWeights { scores, bias, .. } => {
                [Some(&scores.q), Some(&scores.k), bias.as_ref(), None]
            }
            Computation::Attention { q, k, v, bias, .. } => {
                [Some(q), Some(k), Some(v), bias.as_ref()]
            }
            Computation::Conv {
                input,
                weights,
                bias,
                addend,
                ..
            } => [Some(input), Some(weights), bias.as_ref(), addend.as_ref()],
            Computation::ConvDepthwise {
                input,
                weights,
                bias,
                ..
            } => [Some(input), Some(weights), bias.as_ref(), None],
            Computation::Elementwise(expr) => {
                expr_inputs = expr.inputs();
                [None; 4]
            }
            Computation::MatMul {
                a, b, bias, addend, ..
            } => {
                let bias = bias.as_ref().map(|bias| bias.tensor());
                [Some(a), Some(b), bias, addend.as_ref()]
            }
        };
        inputs.into_iter().flatten().chain(expr_inputs)
    }

    /// Return true if this must run before a later operation that reads `inputs` and
    /// writes to `output`.
    pub fn must_run_before(&self, inputs: &[&Tensor], output: &Tensor) -> bool {
        inputs.iter().any(|input| input.shares_buffer(&self.out))
            || output.shares_buffer(&self.out)
            || self.inputs().any(|input| input.shares_buffer(output))
    }

    /// Return true if it may be possible to combine this operation with a later one.
    pub fn can_combine(&self) -> bool {
        !matches!(self.computation, Computation::Attention { .. })
    }

    /// Apply an activation to the output, if `tensor` has the same elements as the output
    /// and the operation supports it.
    ///
    /// Returns true if successful.
    pub fn set_activation(&mut self, new_activation: UnaryOp, tensor: &Tensor) -> bool {
        if !tensor.has_same_data(&self.out) {
            return false;
        }
        match &mut self.computation {
            Computation::Attention { .. } | Computation::AttentionWeights { .. } => false,
            Computation::Elementwise(expr) => expr.push_unary(new_activation),
            Computation::Conv { activation, .. }
            | Computation::ConvDepthwise { activation, .. }
            | Computation::MatMul { activation, .. } => {
                let can_set = *activation == UnaryOp::Identity;
                if can_set {
                    *activation = new_activation;
                }
                can_set
            }
        }
    }

    /// Add `other` to the output, if `tensor` has the same elements as the output, this is
    /// supported by the operation, and there is no activation or other tensor to add yet.
    ///
    /// Returns true if successful. In that case this operation must run after the one that
    /// computes `other`.
    pub fn set_addend(&mut self, other: &Tensor, tensor: &Tensor) -> bool {
        // The shape of `self.out` can be different, as some dimensions may have been merged.
        if !tensor.has_same_data(&self.out)
            || other.shape() != tensor.shape()
            || !other.is_contiguous()
            || other.shares_buffer(&self.out)
        {
            return false;
        }
        match &mut self.computation {
            Computation::Conv {
                addend: addend @ None,
                activation: UnaryOp::Identity,
                ..
            }
            | Computation::MatMul {
                addend: addend @ None,
                activation: UnaryOp::Identity,
                ..
            } => {
                *addend = Some(other.with_shape(self.out.shape()));
                true
            }
            _ => false,
        }
    }

    /// Add `mask` to the scores in attention, if this operation computes the scores.
    ///
    /// `mask` is broadcast to the shape of `scores`, which must have the same elements as the
    /// output.
    ///
    /// Returns true if successful. In that case this operation must run after the one that
    /// computes `mask`.
    pub fn set_mask(&mut self, mask: &Tensor, scores: &Tensor) -> bool {
        if !scores.has_same_data(&self.out) || mask.shares_buffer(&self.out) {
            return false;
        }
        let Computation::MatMul {
            bias: None,
            addend: addend @ None,
            activation: UnaryOp::Identity,
            ..
        } = &mut self.computation
        else {
            return false;
        };
        // The scores can have been reshaped to add or remove a batch dimension.
        let mask = mask
            .broadcast(scores.shape())
            .and_then(|mask| mask.replace_unit_dims(self.out.shape()));
        match mask {
            Ok(mask) => {
                *addend = Some(mask);
                true
            }
            Err(_) => false,
        }
    }

    /// Record the kernels for this operation.
    pub fn record(&self, enc: &mut Encoder, options: MatMulOptions) -> Result<(), GpuError> {
        let out = &self.out;
        match &self.computation {
            Computation::AttentionWeights {
                scores: ScoreInputs { q, k, params },
                bias,
                op,
                params: softmax_params,
                grid,
            } => {
                let score_op = MatMul {
                    a: q,
                    b: k,
                    out,
                    bias: None,
                    addend: None,
                    activation: UnaryOp::Identity,
                    params: *params,
                };
                matmul(enc, options, &score_op)?;
                let inputs = SoftmaxInputs {
                    a: out,
                    bias: bias.as_ref(),
                };
                let call = KernelCall::from_ng(op, inputs, softmax_params);
                // Safety: Each group of threads reads elements of one row before it
                // overwrites them.
                unsafe { enc.dispatch_in_place(&call, out, *grid) }
            }
            Computation::Attention {
                q,
                k,
                v,
                bias,
                flush_nans,
                params,
            } => {
                let op = Attention {
                    q,
                    k,
                    v,
                    out,
                    bias: bias.as_ref(),
                    flush_nans: *flush_nans,
                    params: *params,
                };
                attention(enc, options, &op)
            }
            Computation::Conv {
                input,
                weights,
                bias,
                addend,
                activation,
                batch,
                groups,
                params,
            } => {
                let op = Conv {
                    input,
                    weights,
                    out,
                    bias: bias.as_ref(),
                    addend: addend.as_ref(),
                    activation: *activation,
                    batch: *batch,
                    groups: *groups,
                    params: *params,
                };
                conv(enc, options, &op)
            }
            Computation::ConvDepthwise {
                input,
                weights,
                bias,
                activation,
                tiled_kernel,
                params,
                grid,
            } => {
                let kernel = DepthwiseConv {
                    tiled_kernel: *tiled_kernel,
                    has_bias: bias.is_some(),
                    activation: activation.without_args(),
                };
                let params = DepthwiseConvParams {
                    window: *params,
                    args: activation.args(),
                };
                let inputs = DepthwiseConvInputs {
                    a: input,
                    weights,
                    bias: bias.as_ref(),
                };
                enc.dispatch(&KernelCall::new(&kernel, inputs, &params), out, *grid)
            }
            Computation::Elementwise(expr) => {
                expr.with_kernel(|call, grid| enc.dispatch(call, out, grid))
            }
            Computation::MatMul {
                a,
                b,
                bias,
                addend,
                activation,
                params,
            } => {
                let op = MatMul {
                    a,
                    b,
                    out,
                    bias: bias.as_ref(),
                    addend: addend.as_ref(),
                    activation: *activation,
                    params: *params,
                };
                match addend {
                    // A mask which was not combined with a softmax must be added separately.
                    Some(mask) if !mask.is_contiguous() => {
                        let product = MatMul {
                            addend: None,
                            activation: UnaryOp::Identity,
                            ..op
                        };
                        matmul(enc, options, &product)?;
                        let (product, mask) = (Value::Tensor(out), Value::Tensor(mask));
                        let mut sum = Expression::binary(BinaryOp::Add, product, mask, out)?;
                        sum.push_unary(*activation);
                        sum.with_kernel(|call, grid| {
                            // Safety: Each thread reads and then writes one element of the output.
                            unsafe { enc.dispatch_in_place(call, out, grid) }
                        })
                    }
                    _ => matmul(enc, options, &op),
                }
            }
        }
    }
}
