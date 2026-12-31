//! Rotary position embeddings.

use rten_gpu::{GpuError, Grid, Tensor};

use crate::kernels::positions::{RotaryEmbedding, RotaryEmbeddingInputs, RotaryEmbeddingParams};
use crate::op_encoder::OpEncoder;
use crate::shape::{innermost_first, to_u32};

impl OpEncoder<'_> {
    /// Apply rotary position embeddings to a `[batch, seq, heads, size]` tensor.
    ///
    /// `cos` and `sin` have shape `[batch, seq, pairs]`, and are broadcast to the first two
    /// dimensions of `a`. The first `pairs * 2` elements of each vector are rotated. If
    /// `interleaved` is true, pairs are adjacent elements. Otherwise, element `i` is paired with
    /// element `i + pairs`.
    pub fn rotary_embedding(
        &mut self,
        a: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        interleaved: bool,
    ) -> Result<Tensor, GpuError> {
        let &[batch, seq_len, heads, size] = a.shape() else {
            return Err(GpuError::InvalidArgument("input is not 4D"));
        };
        let pairs = cos.shape().last().copied().unwrap_or(0);
        if pairs == 0 || pairs > size / 2 {
            return Err(GpuError::InvalidArgument("invalid number of rotated pairs"));
        }
        let angle_shape = [batch, seq_len, pairs];
        let params = RotaryEmbeddingParams {
            shape: innermost_first(a.shape())?,
            a_strides: innermost_first(a.strides())?,
            pairs: to_u32(pairs)?,
            cos_strides: innermost_first(&cos.broadcast_strides(&angle_shape)?)?,
            sin_strides: innermost_first(&sin.broadcast_strides(&angle_shape)?)?,
        };
        let out = self.alloc(a.shape())?;
        let grid = Grid::Elements([size, heads, seq_len * batch]);
        let op = RotaryEmbedding { interleaved };
        self.dispatch(
            &op,
            RotaryEmbeddingInputs { a, cos, sin },
            &out,
            &params,
            grid,
        )?;
        Ok(out)
    }
}
