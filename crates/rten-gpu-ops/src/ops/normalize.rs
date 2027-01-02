//! Softmax and normalization.

use rten_gpu::{DimVec, GpuError, Grid, KernelCall, Tensor};

use super::reduce::reduce_params;
use crate::fusion::pending::{Computation, PendingOp, ScoreInputs};
use crate::kernels::batch_norm::{BatchNorm, BatchNormInputs, BatchNormParams};
use crate::kernels::layer_norm::{LayerNorm, LayerNormInputs, LayerNormParams};
use crate::kernels::reduce::{LpNorm, ReduceInputs};
use crate::kernels::softmax::{Softmax, SoftmaxInputs, SoftmaxParams};
use crate::op_encoder::OpEncoder;
use crate::options::UnaryOp;
use crate::shape::{merge_dims, split_last_array, split_last_dims, to_u32};

/// Return the parameters and grid for computing `softmax(a + bias)`.
fn softmax_params(a: &Tensor, bias: Option<&Tensor>) -> Result<(SoftmaxParams, Grid), GpuError> {
    let (row_len, outer_shape) = a
        .shape()
        .split_last()
        .ok_or(GpuError::InvalidArgument("softmax input is a scalar"))?;
    let bias_strides = match bias {
        Some(bias) => bias.broadcast_strides(a.shape())?,
        None => DimVec::from_iter(std::iter::repeat_n(0, a.ndim())),
    };
    let (bias_outer_strides, [bias_stride]) = split_last_array(&bias_strides)?;
    let (merged_shape, [bias_outer_strides]) = merge_dims(outer_shape, [bias_outer_strides])?;
    let params = SoftmaxParams {
        row_len: to_u32(*row_len)?,
        bias_stride: to_u32(bias_stride)?,
        outer_shape: merged_shape,
        bias_outer_strides,
    };
    let grid = Grid::Rows {
        count: outer_shape.iter().product(),
        row_len: *row_len,
    };
    Ok((params, grid))
}

impl OpEncoder<'_> {
    /// Compute `softmax(a + bias)` over the last dimension.
    ///
    /// `bias` is broadcast to the shape of `a`. If `flush_nans_to_zero` is true,
    /// NaNs in the output are replaced by zeros.
    pub fn softmax(
        &mut self,
        a: &Tensor,
        bias: Option<&Tensor>,
        flush_nans_to_zero: bool,
    ) -> Result<Tensor, GpuError> {
        let op = Softmax {
            has_bias: bias.is_some(),
            flush_nans: flush_nans_to_zero,
            log: false,
        };
        self.softmax_op(op, a, bias)
    }

    /// Compute [`softmax`](Self::softmax) for an input whose content is not needed
    /// afterwards.
    ///
    /// This can overwrite `a` and any tensors which share its buffer. If `a` is the result
    /// of a matmul, passing the output of this to [`matmul_overwrite`](Self::matmul_overwrite)
    /// allows the three operations to be combined.
    pub fn softmax_overwrite(
        &mut self,
        a: &Tensor,
        bias: Option<&Tensor>,
        flush_nans_to_zero: bool,
    ) -> Result<Tensor, GpuError> {
        let can_combine = |op: &PendingOp| {
            matches!(
                &op.computation,
                Computation::MatMul {
                    bias: None,
                    addend,
                    activation: UnaryOp::Identity,
                    ..
                } if addend.is_none() || bias.is_none()
            )
        };
        if let Some(bias) = bias {
            // Check this before removing the pending operation.
            bias.broadcast(a.shape())?;
        }
        let pending = self
            .pending
            .iter()
            .position(|op| op.computes(a) && can_combine(op))
            .map(|index| self.pending.remove(index));
        let Some(PendingOp {
            computation:
                Computation::MatMul {
                    a: q,
                    b: k,
                    addend,
                    params: matmul_params,
                    ..
                },
            out,
            label,
            ..
        }) = pending
        else {
            return self.softmax(a, bias, flush_nans_to_zero);
        };
        let bias = bias.cloned().or(addend);
        let (params, grid) = softmax_params(a, bias.as_ref())?;
        let op = Softmax {
            has_bias: bias.is_some(),
            flush_nans: flush_nans_to_zero,
            log: false,
        };
        let computation = Computation::AttentionWeights {
            scores: ScoreInputs {
                q,
                k,
                params: matmul_params,
            },
            bias,
            op,
            params,
            grid,
        };
        self.defer_op(PendingOp::new(computation, out.clone(), label))?;
        Ok(out)
    }

    /// Compute the logarithm of `softmax(a)` over the last dimension.
    pub fn log_softmax(&mut self, a: &Tensor) -> Result<Tensor, GpuError> {
        let op = Softmax {
            has_bias: false,
            flush_nans: false,
            log: true,
        };
        self.softmax_op(op, a, None)
    }

    fn softmax_op(
        &mut self,
        op: Softmax,
        a: &Tensor,
        bias: Option<&Tensor>,
    ) -> Result<Tensor, GpuError> {
        let (params, grid) = softmax_params(a, bias)?;
        let a = self.contiguous(a)?;
        let out = self.alloc(a.shape())?;
        let inputs = SoftmaxInputs { a: &a, bias };
        self.dispatch_call(&KernelCall::from_ng(&op, inputs, &params), &out, grid)?;
        Ok(out)
    }

    /// Normalize the last `n_dims` dimensions of a tensor to have a mean of zero
    /// and standard deviation of one, then multiply by `scale` and add `bias`.
    ///
    /// If `rms` is true, values are divided by their root mean square instead.
    ///
    /// Fails if `scale` or `bias` is not contiguous, or its shape doesn't match the
    /// normalized dimensions, or if `n_dims` exceeds the number of dimensions.
    pub fn layer_norm(
        &mut self,
        a: &Tensor,
        n_dims: usize,
        scale: Option<&Tensor>,
        bias: Option<&Tensor>,
        epsilon: f32,
        rms: bool,
    ) -> Result<Tensor, GpuError> {
        let (_, row_shape) = split_last_dims(a.shape(), n_dims)?;
        let is_param = |param: &Tensor| param.is_contiguous() && param.shape() == row_shape;
        if !scale.is_none_or(is_param) || !bias.is_none_or(is_param) {
            return Err(GpuError::Unsupported("layer norm scale or bias shape"));
        }
        let op = LayerNorm {
            has_scale: scale.is_some(),
            has_bias: bias.is_some(),
            rms,
            is_instance_norm: false,
        };
        self.normalize(op, a, n_dims, 0, [scale, bias], epsilon)
    }

    /// Normalize each channel of a tensor with shape `[N, C, ...]`, then multiply by `scale`
    /// and add `bias`, which have an element for each channel.
    pub fn instance_norm(
        &mut self,
        a: &Tensor,
        scale: &Tensor,
        bias: &Tensor,
        epsilon: f32,
    ) -> Result<Tensor, GpuError> {
        let &[_, channels, ..] = a.shape() else {
            return Err(GpuError::InvalidArgument("input has too few dimensions"));
        };
        if scale.shape() != [channels] || bias.shape() != [channels] {
            return Err(GpuError::InvalidArgument("scale or bias has wrong shape"));
        }
        let (scale, bias) = (self.contiguous(scale)?, self.contiguous(bias)?);
        let op = LayerNorm {
            has_scale: true,
            has_bias: true,
            rms: false,
            is_instance_norm: true,
        };
        let params = [Some(&scale), Some(&bias)];
        self.normalize(op, a, a.ndim() - 2, channels, params, epsilon)
    }

    /// Normalize the last `n_dims` dimensions.
    ///
    /// The scale and bias must be contiguous and have the size that `op` requires. `channels`
    /// is only used for instance normalization.
    fn normalize(
        &mut self,
        op: LayerNorm,
        a: &Tensor,
        n_dims: usize,
        channels: usize,
        [scale, bias]: [Option<&Tensor>; 2],
        epsilon: f32,
    ) -> Result<Tensor, GpuError> {
        let (outer_shape, row_shape) = split_last_dims(a.shape(), n_dims)?;
        let n_rows: usize = outer_shape.iter().product();
        let row_len: usize = row_shape.iter().product();
        let a = self.contiguous(a)?;
        let out = self.alloc(a.shape())?;
        let params = LayerNormParams {
            row_len: to_u32(row_len)?,
            channels: to_u32(channels)?,
            epsilon,
        };
        let inputs = LayerNormInputs { a: &a, scale, bias };
        let grid = Grid::Rows {
            count: n_rows,
            row_len,
        };
        self.dispatch_call(&KernelCall::from_ng(&op, inputs, &params), &out, grid)?;
        Ok(out)
    }

    /// Normalize each channel of a tensor with shape `[N, C, ...]` using a known mean and variance,
    /// then multiply by a scale and add a bias.
    ///
    /// `weights` contains the scale, bias, mean and variance, which have an element for each
    /// channel.
    pub fn batch_norm(
        &mut self,
        a: &Tensor,
        weights: [&Tensor; 4],
        epsilon: f32,
    ) -> Result<Tensor, GpuError> {
        let &[batch, channels, ref channel_shape @ ..] = a.shape() else {
            return Err(GpuError::InvalidArgument("input has too few dimensions"));
        };
        if weights.iter().any(|x| x.shape() != [channels]) {
            return Err(GpuError::InvalidArgument(
                "batch norm weights have wrong shape",
            ));
        }
        let [scale, bias, mean, variance] = weights;
        let a = self.contiguous(a)?;
        let scale = self.contiguous(scale)?;
        let bias = self.contiguous(bias)?;
        let mean = self.contiguous(mean)?;
        let variance = self.contiguous(variance)?;
        let out = self.alloc(a.shape())?;
        let channel_len = channel_shape.iter().product();
        let params = BatchNormParams {
            channels: to_u32(channels)?,
            channel_len: to_u32(channel_len)?,
            epsilon,
        };
        let grid = Grid::Elements([channel_len, channels, batch]);
        let inputs = BatchNormInputs {
            a: &a,
            scale: &scale,
            bias: &bias,
            mean: &mean,
            variance: &variance,
        };
        self.dispatch_call(
            &KernelCall::from_ng(&BatchNorm, inputs, &params),
            &out,
            grid,
        )?;
        Ok(out)
    }

    /// Divide each vector in the last dimension by its L2 norm, or its L1 norm if `l1` is true.
    ///
    /// Vectors whose norm is zero are set to zero.
    pub fn lp_norm(&mut self, a: &Tensor, l1: bool) -> Result<Tensor, GpuError> {
        let (outer_shape, [row_len]) = split_last_array(a.shape())?;
        let (params, grid) = reduce_params(outer_shape, row_len)?;
        let a = self.contiguous(a)?;
        let out = self.alloc(a.shape())?;
        let op = LpNorm { l1 };
        let call = KernelCall::from_ng(&op, ReduceInputs { a: &a }, &params);
        self.dispatch_call(&call, &out, grid)?;
        Ok(out)
    }
}
