//! Convolutions.

use rten_gpu::{GpuError, Grid, KernelCall, Tensor};

use crate::algorithms::matmul::Bias;
use crate::fusion::pending::Computation;
use crate::kernels::depthwise_conv::{DEPTHWISE_MAX_TILED_KERNEL, DEPTHWISE_TILE};
use crate::kernels::images::{Col2Im, Col2ImInputs};
use crate::kernels::params::WindowParams;
use crate::op_encoder::OpEncoder;
use crate::options::{BinaryOp, UnaryOp, Window};
use crate::shape::to_u32;

impl OpEncoder<'_> {
    /// Convolve an `[N, C, H, W]` input with `[O, C / groups, H, W]` kernels.
    ///
    /// `bias` contains a value to add to each output channel.
    ///
    /// Fails if `groups` is zero or doesn't divide the number of channels.
    pub fn conv(
        &mut self,
        a: &Tensor,
        weights: &Tensor,
        bias: Option<&Tensor>,
        groups: usize,
        window: &Window,
    ) -> Result<Tensor, GpuError> {
        if let Some(bias) = bias {
            if bias.shape() != &weights.shape()[..1] {
                return Err(GpuError::InvalidArgument("conv bias has wrong shape"));
            }
            // Add the bias separately if there are several groups, except in depthwise
            // convolutions. The kernels for matrix multiplications add the same bias to each group.
            let is_depthwise = weights.shape().get(1) == Some(&1);
            if groups > 1 && !is_depthwise {
                let result = self.conv(a, weights, None, groups, window)?;
                let bias = bias.unsqueeze(1)?.unsqueeze(2)?;
                return self.binary(BinaryOp::Add, &result, &bias);
            }
        }

        let (
            &[batch, in_channels, in_h, in_w],
            &[out_channels, group_in_channels, kernel_h, kernel_w],
        ) = (a.shape(), weights.shape())
        else {
            return Err(GpuError::InvalidArgument("conv inputs are not 4D"));
        };
        if groups == 0
            || group_in_channels * groups != in_channels
            || !out_channels.is_multiple_of(groups)
        {
            return Err(GpuError::InvalidArgument("conv channels don't match"));
        }
        let a = self.contiguous(a)?;
        let weights = self.contiguous(weights)?;
        let bias = bias.map(|bias| self.contiguous(bias)).transpose()?;
        let [out_h, out_w] = window.out_size;
        let out = self.alloc(&[batch, out_channels, out_h, out_w])?;
        let params = WindowParams::new(
            [in_channels, in_h, in_w],
            out_channels,
            [kernel_h, kernel_w],
            window,
        )?;

        if group_in_channels == 1 && groups > 1 {
            // Use tiles if this allows input elements to be used for several outputs.
            let is_tiled = kernel_h == kernel_w
                && kernel_w <= DEPTHWISE_MAX_TILED_KERNEL
                && window.strides == [1, 1]
                && window.dilations == [1, 1];
            let [tile_h, tile_w] = if is_tiled { DEPTHWISE_TILE } else { [1, 1] };
            let grid = [
                out_w.div_ceil(tile_w),
                out_h.div_ceil(tile_h),
                batch * out_channels,
            ];
            let computation = Computation::ConvDepthwise {
                input: a,
                weights,
                bias,
                activation: UnaryOp::Identity,
                tiled_kernel: is_tiled.then_some(kernel_w),
                params,
                grid: Grid::Elements(grid),
            };
            self.defer(computation, &out)?;
            return Ok(out);
        }

        let is_pointwise = [kernel_h, kernel_w] == [1, 1]
            && window.strides == [1, 1]
            && window.pad_start == [0, 0]
            && window.out_size == [in_h, in_w];
        if is_pointwise {
            let group_out_channels = out_channels / groups;
            let in_len = in_h * in_w;
            self.matmul_into(
                &weights.with_shape(&[groups, group_out_channels, group_in_channels]),
                &a.with_shape(&[batch, groups, group_in_channels, in_len]),
                &out.with_shape(&[batch, groups, group_out_channels, in_len]),
                1.,
                bias.map(Bias::Rows),
            )?;
            return Ok(out);
        }

        // Backends can calculate offsets in the weights as 32-bit integers.
        to_u32(weights.len())?;
        let computation = Computation::Conv {
            input: a,
            weights,
            bias,
            addend: None,
            activation: UnaryOp::Identity,
            batch: to_u32(batch)?,
            groups: to_u32(groups)?,
            params,
        };
        self.defer(computation, &out)?;
        Ok(out)
    }

    /// Compute the transposed convolution of an `[N, C, H, W]` input with
    /// `[C, O, H, W]` kernels.
    pub fn conv_transpose(
        &mut self,
        a: &Tensor,
        weights: &Tensor,
        bias: Option<&Tensor>,
        window: &Window,
    ) -> Result<Tensor, GpuError> {
        let (
            &[batch, in_channels, in_h, in_w],
            &[kernel_channels, out_channels, kernel_h, kernel_w],
        ) = (a.shape(), weights.shape())
        else {
            return Err(GpuError::InvalidArgument("conv inputs are not 4D"));
        };
        if kernel_channels != in_channels {
            return Err(GpuError::InvalidArgument("conv channels don't match"));
        }
        if bias.is_some_and(|bias| bias.shape() != [out_channels]) {
            return Err(GpuError::InvalidArgument("conv bias has wrong shape"));
        }
        if window.dilations != [1, 1] {
            return Err(GpuError::Unsupported("dilated transposed conv"));
        }
        let [out_h, out_w] = window.out_size;
        let params = WindowParams::new(
            [in_channels, in_h, in_w],
            out_channels,
            [kernel_h, kernel_w],
            window,
        )?;

        // Multiply each input position by the kernels, then add the products which contribute
        // to each output position.
        let kernel_len = kernel_h * kernel_w;
        let a = self.reshape(a, &[batch, in_channels, in_h * in_w])?;
        let weights = self
            .reshape(weights, &[in_channels, out_channels * kernel_len])?
            .permute(&[1, 0])?;
        let columns = self.matmul(&weights, &a, 1.)?;
        let bias = bias.map(|bias| self.contiguous(bias)).transpose()?;
        let out = self.alloc(&[batch, out_channels, out_h, out_w])?;
        let op = Col2Im {
            has_bias: bias.is_some(),
        };
        let inputs = Col2ImInputs {
            a: &columns,
            bias: bias.as_ref(),
        };
        let params = (&params).into();
        let call = KernelCall::from_ng(&op, inputs, &params);
        let grid = Grid::Elements([out_w, out_h, batch * out_channels]);
        self.dispatch_call(&call, &out, grid)?;
        Ok(out)
    }
}
