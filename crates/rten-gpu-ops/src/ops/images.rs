//! Pooling and resampling of images.

use rten_gpu::{GpuError, Grid, KernelCall, Tensor};

use crate::kernels::images::{
    GridSample, GridSampleInputs, GridSampleParams, ImageInputs, Pool, Resize, ResizeParams,
};
use crate::kernels::params::WindowParams;
use crate::op_encoder::OpEncoder;
use crate::options::{Interpolation, PoolOp, ResizeAxis, Window};
use crate::shape::to_u32;

impl OpEncoder<'_> {
    /// Apply pooling to the last two dimensions of an `[N, C, H, W]` input.
    pub fn pool(
        &mut self,
        op: PoolOp,
        a: &Tensor,
        kernel_size: [usize; 2],
        window: &Window,
    ) -> Result<Tensor, GpuError> {
        let &[batch, channels, in_h, in_w] = a.shape() else {
            return Err(GpuError::InvalidArgument("pool input is not 4D"));
        };
        if window.dilations != [1, 1] {
            return Err(GpuError::Unsupported("dilated pooling"));
        }
        let a = self.contiguous(a)?;
        let [out_h, out_w] = window.out_size;
        let out = self.alloc(&[batch, channels, out_h, out_w])?;
        let params = WindowParams::new([channels, in_h, in_w], channels, kernel_size, window)?;
        let grid = Grid::Elements([out_w, out_h, batch * channels]);
        let op = Pool { op };
        let params = (&params).into();
        let call = KernelCall::from_ng(&op, ImageInputs { a: &a }, &params);
        self.dispatch_call(&call, &out, grid)?;
        Ok(out)
    }

    /// Sample an `[N, C, H, W]` input at positions given by a grid, using bilinear
    /// interpolation. Pixels outside the input are zero.
    ///
    /// `coords` has shape `[N, out_h, out_w, 2]` and contains X and Y coordinates in the range
    /// `[-1, 1]`. These refer to the centers of pixels at the edges if `align_corners` is
    /// true, or their outer edges otherwise.
    pub fn grid_sample(
        &mut self,
        a: &Tensor,
        coords: &Tensor,
        align_corners: bool,
    ) -> Result<Tensor, GpuError> {
        let (&[batch, channels, in_h, in_w], &[coords_batch, out_h, out_w, 2]) =
            (a.shape(), coords.shape())
        else {
            return Err(GpuError::InvalidArgument(
                "grid_sample inputs have wrong shape",
            ));
        };
        if batch != coords_batch {
            return Err(GpuError::InvalidArgument("batch sizes don't match"));
        }
        let out_shape = [batch, channels, out_h, out_w];
        if in_h * in_w == 0 {
            // All positions are outside of the input.
            return self.fill(&out_shape, 0.);
        }
        let a = self.contiguous(a)?;
        let coords = self.contiguous(coords)?;
        let out = self.alloc(&out_shape)?;
        let scale = |size: usize| size as f32 - if align_corners { 1. } else { 0. };
        let params = GridSampleParams {
            channels: to_u32(channels)?,
            in_h: to_u32(in_h)?,
            in_w: to_u32(in_w)?,
            out_h: to_u32(out_h)?,
            out_w: to_u32(out_w)?,
            scale_y: scale(in_h),
            scale_x: scale(in_w),
            offset: if align_corners { 0. } else { -0.5 },
        };
        let grid = Grid::Elements([out_w, out_h, batch * channels]);
        let inputs = GridSampleInputs {
            a: &a,
            coords: &coords,
        };
        let call = KernelCall::from_ng(&GridSample, inputs, &params);
        self.dispatch_call(&call, &out, grid)?;
        Ok(out)
    }

    /// Resize the last two dimensions of an `[N, C, H, W]` input.
    ///
    /// `axes` describes how to resize the height and width.
    pub fn resize(
        &mut self,
        a: &Tensor,
        axes: [ResizeAxis; 2],
        interpolation: Interpolation,
    ) -> Result<Tensor, GpuError> {
        let &[batch, channels, in_h, in_w] = a.shape() else {
            return Err(GpuError::InvalidArgument("resize input is not 4D"));
        };
        let [y, x] = axes;
        if in_h * in_w == 0 && y.out_size * x.out_size != 0 {
            return Err(GpuError::InvalidArgument("resize input is empty"));
        }
        // The kernel can only clamp coordinates which are not NaN.
        let is_finite = |axis: &ResizeAxis| axis.scale.is_finite() && axis.offset.is_finite();
        if !axes.iter().all(is_finite) {
            return Err(GpuError::InvalidArgument("resize scale is not finite"));
        }
        let a = self.contiguous(a)?;
        let out = self.alloc(&[batch, channels, y.out_size, x.out_size])?;
        let params = ResizeParams {
            in_h: to_u32(in_h)?,
            in_w: to_u32(in_w)?,
            out_h: to_u32(y.out_size)?,
            out_w: to_u32(x.out_size)?,
            scale_y: y.scale,
            scale_x: x.scale,
            offset_y: y.offset,
            offset_x: x.offset,
            cubic_coeff: match interpolation {
                Interpolation::Linear => 0.,
                Interpolation::Cubic { coeff } => coeff,
            },
        };
        let op = Resize {
            cubic: matches!(interpolation, Interpolation::Cubic { .. }),
        };
        let grid = Grid::Elements([x.out_size, y.out_size, batch * channels]);
        let call = KernelCall::from_ng(&op, ImageInputs { a: &a }, &params);
        self.dispatch_call(&call, &out, grid)?;
        Ok(out)
    }
}
