//! Operations which can be combined with the one that follows them.

use crate::GpuError;
use crate::device::{Commands, Conv, Grid, MatMul, MatMulBias};
use crate::elementwise::{BinaryOp, UnaryOp};
use crate::encoder::BufferPool;
use crate::interface::{BINARY, ElementwiseParams, MatMulParams, WindowParams};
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

/// Computes the output of a [`PendingOp`].
pub(crate) enum Computation {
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
        batch: u32,
        groups: u32,
        params: WindowParams,
    },
    MatMul {
        a: Tensor,
        b: Tensor,
        bias: Option<Bias>,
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

    /// Return the tensors that this operation reads.
    pub fn inputs(&self) -> impl Iterator<Item = &Tensor> {
        let (a, b, bias) = match &self.computation {
            Computation::Binary { a, b, .. } => (a, b, None),
            Computation::Conv {
                input,
                weights,
                bias,
                ..
            } => (input, weights, bias.as_ref()),
            Computation::MatMul { a, b, bias, .. } => {
                (a, b, bias.as_ref().map(|bias| bias.tensor()))
            }
        };
        [a, b].into_iter().chain(bias)
    }

    /// Return true if this must run before a later operation that reads `inputs` and
    /// writes to `output`.
    pub fn must_run_before(&self, inputs: &[&Tensor], output: &Tensor) -> bool {
        inputs.iter().any(|input| input.shares_buffer(&self.out))
            || output.shares_buffer(&self.out)
            || self.inputs().any(|input| input.shares_buffer(output))
    }

    /// Return true if the backend can combine this operation with an activation.
    pub fn supports_activation(&self, commands: &dyn Commands) -> bool {
        match self.computation {
            Computation::Binary { .. } => true,
            Computation::Conv { .. } | Computation::MatMul { .. } => {
                commands.supports_bias_and_activation()
            }
        }
    }

    /// Apply an activation to the output, if `tensor` has the same elements as the output
    /// and there is no activation yet.
    ///
    /// Returns true if successful.
    pub fn set_activation(&mut self, activation: UnaryOp, tensor: &Tensor) -> bool {
        if self.activation != UnaryOp::Identity || !tensor.has_same_data(&self.out) {
            return false;
        }
        self.activation = activation;
        true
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
                    batch,
                    groups,
                    params,
                } => {
                    let op = Conv {
                        input: input.data(),
                        weights: weights.data(),
                        out,
                        bias: bias.as_ref().map(|bias| bias.data()),
                        activation,
                        batch: *batch,
                        groups: *groups,
                        params: *params,
                    };
                    commands.conv(&op, pool)
                }
                Computation::MatMul { a, b, bias, params } => {
                    let op = MatMul {
                        a: a.data(),
                        b: b.data(),
                        out,
                        bias: bias.as_ref().map(|bias| match bias {
                            Bias::Rows(bias) => MatMulBias::Rows(bias.data()),
                            Bias::Columns(bias) => MatMulBias::Columns(bias.data()),
                        }),
                        activation,
                        params: *params,
                    };
                    commands.matmul(&op, pool)
                }
            }
        }
    }
}
