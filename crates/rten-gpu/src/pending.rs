//! Operations which can be combined with the one that follows them.

use crate::GpuError;
use crate::device::{Attention, Commands, Conv, Grid, MatMul, MatMulBias};
use crate::elementwise::{BinaryOp, UnaryOp};
use crate::encoder::BufferPool;
use crate::interface::{
    AttentionParams, BINARY, CONV_DEPTHWISE, ElementwiseParams, MatMulParams, SOFTMAX,
    SoftmaxParams, WindowParams,
};
use crate::kernels::{DEPTHWISE_HAS_BIAS, binary_params};
use crate::rows::SoftmaxOp;
use crate::tensor::Tensor;

/// The bias of a matrix multiplication.
#[derive(Clone)]
pub(crate) enum Bias {
    /// Contains an element to add to each row.
    Rows(Tensor),

    /// Contains an element to add to each column.
    Columns(Tensor),
}

impl Bias {
    pub fn tensor(&self) -> &Tensor {
        match self {
            Self::Rows(bias) | Self::Columns(bias) => bias,
        }
    }
}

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
        op: SoftmaxOp,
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
    Binary {
        op: BinaryOp,
        a: Tensor,
        b: Tensor,
        params: ElementwiseParams,
        grid: Grid,
    },
    Conv {
        input: Tensor,
        weights: Tensor,
        bias: Option<Tensor>,
        addend: Option<Tensor>,
        batch: u32,
        groups: u32,
        params: WindowParams,
    },
    ConvDepthwise {
        input: Tensor,
        weights: Tensor,
        bias: Option<Tensor>,

        /// Size of the kernel, if threads compute tiles of the output.
        tiled_kernel: Option<i32>,
        params: WindowParams,
        grid: Grid,
    },
    MatMul {
        a: Tensor,
        b: Tensor,
        bias: Option<Bias>,

        /// This has the same shape as the output. If it is not contiguous, it is added by a
        /// separate command.
        addend: Option<Tensor>,
        params: MatMulParams,
    },
}

/// An operation which has not been passed to the backend.
///
/// The tensors must be valid for the parameters, as described by the methods of
/// [`Commands`].
pub(crate) struct PendingOp {
    pub computation: Computation,

    /// A contiguous tensor.
    pub out: Tensor,

    /// Operation to apply to the output.
    pub activation: UnaryOp,

    pub label: Option<u32>,
}

impl PendingOp {
    pub fn new(computation: Computation, out: Tensor, label: Option<u32>) -> PendingOp {
        PendingOp {
            computation,
            out,
            activation: UnaryOp::Identity,
            label,
        }
    }

    /// Return true if `tensor` is the output of this operation and has the same shape.
    pub fn computes(&self, tensor: &Tensor) -> bool {
        self.out.has_same_data(tensor) && self.out.shape() == tensor.shape()
    }

    /// Return the tensors that this operation reads.
    pub fn inputs(&self) -> impl Iterator<Item = &Tensor> {
        let inputs = match &self.computation {
            Computation::AttentionWeights { scores, bias, .. } => {
                [Some(&scores.q), Some(&scores.k), bias.as_ref(), None]
            }
            Computation::Attention { q, k, v, bias, .. } => {
                [Some(q), Some(k), Some(v), bias.as_ref()]
            }
            Computation::Binary { a, b, .. } => [Some(a), Some(b), None, None],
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
            Computation::MatMul {
                a, b, bias, addend, ..
            } => {
                let bias = bias.as_ref().map(|bias| bias.tensor());
                [Some(a), Some(b), bias, addend.as_ref()]
            }
        };
        inputs.into_iter().flatten()
    }

    /// Return true if this must run before a later operation that reads `inputs` and
    /// writes to `output`.
    pub fn must_run_before(&self, inputs: &[&Tensor], output: &Tensor) -> bool {
        inputs.iter().any(|input| input.shares_buffer(&self.out))
            || output.shares_buffer(&self.out)
            || self.inputs().any(|input| input.shares_buffer(output))
    }

    /// Return true if it may be possible to combine this operation with a later one.
    pub fn can_combine(&self, commands: &dyn Commands) -> bool {
        match self.computation {
            Computation::Binary { .. } | Computation::ConvDepthwise { .. } => true,
            // This can be combined with a matmul. It is only used if this is supported.
            Computation::AttentionWeights { .. } => true,
            Computation::Attention { .. } => false,
            Computation::Conv { .. } | Computation::MatMul { .. } => {
                commands.supports_combined_ops()
            }
        }
    }

    /// Apply an activation to the output, if `tensor` has the same elements as the output
    /// and there is no activation yet.
    ///
    /// Returns true if successful.
    pub fn set_activation(&mut self, activation: UnaryOp, tensor: &Tensor) -> bool {
        let is_attention = matches!(
            self.computation,
            Computation::Attention { .. } | Computation::AttentionWeights { .. }
        );
        if is_attention || self.activation != UnaryOp::Identity || !tensor.has_same_data(&self.out)
        {
            return false;
        }
        self.activation = activation;
        true
    }

    /// Add `other` to the output, if `tensor` has the same elements as the output, this is
    /// supported by the operation, and there is no activation or other tensor to add yet.
    ///
    /// Returns true if successful. In that case this operation must run after the one that
    /// computes `other`.
    pub fn set_addend(&mut self, other: &Tensor, tensor: &Tensor) -> bool {
        // The shape of `self.out` can be different, as some dimensions may have been merged.
        if self.activation != UnaryOp::Identity
            || !tensor.has_same_data(&self.out)
            || other.shape() != tensor.shape()
            || !other.is_contiguous()
            || other.shares_buffer(&self.out)
        {
            return false;
        }
        match &mut self.computation {
            Computation::Conv { addend, .. } | Computation::MatMul { addend, .. }
                if addend.is_none() =>
            {
                *addend = Some(other.with_shape(self.out.shape()));
                true
            }
            _ => false,
        }
    }

    /// Add `mask` to the scores in attention, if this operation computes the scores.
    ///
    /// `mask` is broadcast to the shape of `scores`, which must have the same elements as the
    /// output. `use_attention` returns true if the backend can combine a matrix
    /// multiplication and mask with later operations.
    ///
    /// Returns true if successful. In that case this operation must run after the one that
    /// computes `mask`.
    pub fn set_mask(
        &mut self,
        mask: &Tensor,
        scores: &Tensor,
        use_attention: impl Fn(&ScoreInputs, &Tensor) -> bool,
    ) -> bool {
        if self.activation != UnaryOp::Identity
            || !scores.has_same_data(&self.out)
            || mask.shares_buffer(&self.out)
        {
            return false;
        }
        let Computation::MatMul {
            a,
            b,
            bias: None,
            addend: addend @ None,
            params,
        } = &mut self.computation
        else {
            return false;
        };
        let inputs = ScoreInputs {
            q: a.clone(),
            k: b.clone(),
            params: *params,
        };
        // The scores can have been reshaped to add or remove a batch dimension.
        let mask = mask
            .broadcast(scores.shape())
            .and_then(|mask| mask.replace_unit_dims(self.out.shape()));
        match mask {
            Ok(mask) if use_attention(&inputs, &mask) => {
                *addend = Some(mask);
                true
            }
            _ => false,
        }
    }

    /// Pass the operation to the backend.
    ///
    /// # Safety
    ///
    /// The requirements for buffers are the same as for [`Commands::dispatch`]. `pool` must
    /// not be dropped until the command has completed.
    pub unsafe fn record(
        &self,
        commands: &mut dyn Commands,
        pool: &mut BufferPool,
    ) -> Result<(), GpuError> {
        let (out, activation) = (self.out.data(), self.activation);
        // Safety: The caller ensures that the buffers can be used. `PendingOp`s are only
        // created with valid parameters.
        unsafe {
            match &self.computation {
                Computation::AttentionWeights {
                    scores: ScoreInputs { q, k, params },
                    bias,
                    op,
                    params: softmax_params,
                    grid,
                } => {
                    let matmul = MatMul {
                        a: q.data(),
                        b: k.data(),
                        out,
                        bias: None,
                        addend: None,
                        activation: UnaryOp::Identity,
                        params: *params,
                    };
                    commands.matmul(&matmul, pool)?;
                    // Each thread reads elements before it overwrites them, and doesn't access
                    // elements that other threads write to.
                    let bias = bias.as_ref().map_or(out, |bias| bias.data());
                    let buffers = [out, bias, out];
                    SOFTMAX.dispatch(commands, op.code(), buffers, softmax_params, *grid)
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
                        q: q.data(),
                        k: k.data(),
                        v: v.data(),
                        out,
                        bias: bias.as_ref().map(|bias| bias.data()),
                        flush_nans: *flush_nans,
                        params: *params,
                    };
                    commands.attention(&op)
                }
                Computation::Binary {
                    op,
                    a,
                    b,
                    params,
                    grid,
                } => {
                    let params = ElementwiseParams {
                        args: activation.args(),
                        ..*params
                    };
                    let variant = op.code() | (activation.code() << 8);
                    BINARY.dispatch(commands, variant, [a.data(), b.data(), out], &params, *grid)
                }
                Computation::Conv {
                    input,
                    weights,
                    bias,
                    addend,
                    batch,
                    groups,
                    params,
                } => {
                    let op = Conv {
                        input: input.data(),
                        weights: weights.data(),
                        out,
                        bias: bias.as_ref().map(|bias| bias.data()),
                        addend: addend.as_ref().map(|addend| addend.data()),
                        activation,
                        batch: *batch,
                        groups: *groups,
                        params: *params,
                    };
                    commands.conv(&op, pool)
                }
                Computation::ConvDepthwise {
                    input,
                    weights,
                    bias,
                    tiled_kernel,
                    params,
                    grid,
                } => {
                    let mut variant = tiled_kernel.unwrap_or(0) | (activation.code() << 8);
                    if bias.is_some() {
                        variant |= DEPTHWISE_HAS_BIAS;
                    }
                    let params = WindowParams {
                        args: activation.args(),
                        ..*params
                    };
                    // Pass any buffer in place of the bias if there isn't one.
                    let bias = bias.as_ref().unwrap_or(input);
                    let buffers = [input.data(), weights.data(), bias.data(), out];
                    CONV_DEPTHWISE.dispatch(commands, variant, buffers, &params, *grid)
                }
                Computation::MatMul {
                    a,
                    b,
                    bias,
                    addend,
                    params,
                } => {
                    // A mask which was not combined with a softmax must be added separately.
                    let (contiguous_addend, mask) = match addend {
                        Some(addend) if !addend.is_contiguous() => (None, Some(addend)),
                        addend => (addend.as_ref(), None),
                    };
                    let op = MatMul {
                        a: a.data(),
                        b: b.data(),
                        out,
                        bias: bias.as_ref().map(|bias| match bias {
                            Bias::Rows(bias) => MatMulBias::Rows(bias.data()),
                            Bias::Columns(bias) => MatMulBias::Columns(bias.data()),
                        }),
                        addend: contiguous_addend.map(|addend| addend.data()),
                        activation: if mask.is_some() {
                            UnaryOp::Identity
                        } else {
                            activation
                        },
                        params: *params,
                    };
                    commands.matmul(&op, pool)?;
                    let Some(mask) = mask else {
                        return Ok(());
                    };
                    let (params, grid) = binary_params(&self.out, &self.out, mask)?;
                    let params = ElementwiseParams {
                        args: activation.args(),
                        ..params
                    };
                    let variant = BinaryOp::Add.code() | (activation.code() << 8);
                    // Each thread reads and then writes one element of the output.
                    BINARY.dispatch(commands, variant, [out, mask.data(), out], &params, grid)
                }
            }
        }
    }
}
