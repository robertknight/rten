//! Matrix multiplication and attention.

use rten_gpu::{DimVec, GpuError, Tensor};

use crate::algorithms::matmul::Bias;
use crate::fusion::pending::{Computation, PendingOp, ScoreInputs};
use crate::kernels::params::{AttentionParams, MatMulParams};
use crate::op_encoder::OpEncoder;
use crate::options::UnaryOp;
use crate::shape::{broadcast_shapes, matrix_strides, merge_dims, split_last_dims, to_u32};

/// Return parameters for computing `softmax(q @ k * alpha + bias) @ v`.
///
/// `matmul` contains the parameters for computing the scores, and `scores_shape` is their
/// shape.
fn attention_params(
    q: &Tensor,
    k: &Tensor,
    matmul: &MatMulParams,
    scores_shape: &[usize],
    bias: Option<&Tensor>,
    v: &Tensor,
) -> Result<AttentionParams, GpuError> {
    let (batch_shape, _) = split_last_dims(scores_shape, 2)?;
    let (q_strides, q_batch_strides) = matrix_strides(q, batch_shape)?;
    let (k_strides, k_batch_strides) = matrix_strides(k, batch_shape)?;
    let (v_strides, v_batch_strides) = matrix_strides(v, batch_shape)?;
    let (bias_strides, bias_batch_strides) = match bias {
        Some(bias) => matrix_strides(&bias.broadcast(scores_shape)?, batch_shape)?,
        None => (
            [0, 0],
            DimVec::from_iter(std::iter::repeat_n(0, batch_shape.len())),
        ),
    };
    let (batch_shape, batch_strides) = merge_dims(
        batch_shape,
        [
            &q_batch_strides,
            &k_batch_strides,
            &v_batch_strides,
            &bias_batch_strides,
        ],
    )?;
    let [
        q_batch_strides,
        k_batch_strides,
        v_batch_strides,
        bias_batch_strides,
    ] = batch_strides;
    Ok(AttentionParams {
        scale: matmul.alpha,
        out_scale: 1.,
        rows: matmul.rows,
        keys: matmul.cols,
        depth: matmul.depth,
        q_strides,
        k_strides,
        v_strides,
        bias_strides,
        batch_shape,
        q_batch_strides,
        k_batch_strides,
        v_batch_strides,
        bias_batch_strides,
    })
}

impl OpEncoder<'_> {
    /// Multiply the matrices in the last two dimensions of `a` and `b`, and
    /// scale the result by `alpha`.
    ///
    /// Other dimensions are broadcast together. The result is filled with zeros if
    /// the dimension that is summed over is empty.
    pub fn matmul(&mut self, a: &Tensor, b: &Tensor, alpha: f32) -> Result<Tensor, GpuError> {
        self.matmul_add(a, b, alpha, None)
    }

    /// Compute [`matmul`](Self::matmul) and add `bias`, which contains an element for each
    /// column of the matrices in the output.
    pub fn matmul_add(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        alpha: f32,
        bias: Option<&Tensor>,
    ) -> Result<Tensor, GpuError> {
        let ([a_batch @ .., rows, depth], [b_batch @ .., b_rows, cols]) = (a.shape(), b.shape())
        else {
            return Err(GpuError::Unsupported("matmul with vector input"));
        };
        if depth != b_rows {
            return Err(GpuError::InvalidArgument("matmul shapes don't match"));
        }
        if bias.is_some_and(|bias| bias.shape() != [*cols]) {
            return Err(GpuError::InvalidArgument("matmul bias has wrong shape"));
        }
        let bias = bias.map(|bias| self.contiguous(bias)).transpose()?;
        let bias = bias.map(Bias::Columns);
        let batch_shape = broadcast_shapes(a_batch, b_batch)?;
        let out = self.alloc(&[&batch_shape, &[*rows, *cols][..]].concat())?;

        // If there is one `b` matrix, combine batches of `a` into one matrix.
        // This avoids partial tiles at the end of each batch.
        if b.ndim() == 2 && a.ndim() > 2 && a.is_contiguous() {
            let total_rows = a_batch.iter().product::<usize>() * rows;
            self.matmul_into(
                &a.with_shape(&[total_rows, *depth]),
                b,
                &out.with_shape(&[total_rows, *cols]),
                alpha,
                bias,
            )?;
        } else {
            self.matmul_into(a, b, &out, alpha, bias)?;
        }
        Ok(out)
    }

    /// Compute [`matmul`](Self::matmul) for an input `a` whose content is not needed
    /// afterwards.
    ///
    /// This can overwrite `a` and any tensors which share its buffer. It can be combined with
    /// the operations which compute `a`. See [`softmax_overwrite`](Self::softmax_overwrite).
    pub fn matmul_overwrite(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        alpha: f32,
    ) -> Result<Tensor, GpuError> {
        let attention = self.pending.iter().enumerate().find_map(|(index, op)| {
            let Computation::AttentionWeights {
                scores: ScoreInputs { q, k, params },
                bias,
                op: softmax,
                ..
            } = &op.computation
            else {
                return None;
            };
            let (_, v_shape) = split_last_dims(b.shape(), 2).ok()?;
            if !op.computes(a) || v_shape != [params.cols as usize, params.depth as usize] {
                return None;
            }
            // This fails if `v` has batch dimensions that the scores don't.
            let params = attention_params(q, k, params, a.shape(), bias.as_ref(), b).ok()?;
            let params = AttentionParams {
                out_scale: alpha,
                ..params
            };
            if !self.matmul_options.method.use_attention(&params) {
                return None;
            }
            let computation = Computation::Attention {
                q: q.clone(),
                k: k.clone(),
                v: b.clone(),
                bias: bias.clone(),
                flush_nans: softmax.flush_nans,
                params,
            };
            Some((index, computation, op.label))
        });
        let Some((index, computation, label)) = attention else {
            return self.matmul(a, b, alpha);
        };
        let (batch_shape, _) = split_last_dims(a.shape(), 1)?;
        let depth = b.shape()[b.ndim() - 1];
        let out = self.alloc(&[batch_shape, &[depth]].concat())?;
        self.pending.remove(index);
        self.defer_op(PendingOp::new(computation, out.clone(), label))?;
        Ok(out)
    }

    /// Set `out` to `a @ b * alpha + bias`.
    ///
    /// `out` and `bias` must be contiguous. `bias` must have the expected length.
    pub(crate) fn matmul_into(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        out: &Tensor,
        alpha: f32,
        bias: Option<Bias>,
    ) -> Result<(), GpuError> {
        let a = self.supported_matrix(a)?;
        let b = self.supported_matrix(b)?;

        let ([.., depth], [batch_shape @ .., rows, cols]) = (a.shape(), out.shape()) else {
            unreachable!("inputs have at least two dims");
        };
        let (a_strides, a_batch_strides) = matrix_strides(&a, batch_shape)?;
        let (b_strides, b_batch_strides) = matrix_strides(&b, batch_shape)?;
        let (merged_batch, [a_batch_strides, b_batch_strides]) =
            merge_dims(batch_shape, [&a_batch_strides, &b_batch_strides])?;

        let computation = Computation::MatMul {
            a: a.clone(),
            b: b.clone(),
            bias,
            addend: None,
            activation: UnaryOp::Identity,
            params: MatMulParams {
                alpha,
                rows: to_u32(*rows)?,
                cols: to_u32(*cols)?,
                depth: to_u32(*depth)?,
                a_strides,
                b_strides,
                batch_shape: merged_batch,
                a_batch_strides,
                b_batch_strides,
            },
        };
        self.defer(computation, out)
    }

    /// Copy a matmul input if the backend doesn't support its strides.
    fn supported_matrix(&mut self, x: &Tensor) -> Result<Tensor, GpuError> {
        let (&[.., rows, cols], &[.., row_stride, col_stride]) = (x.shape(), x.strides()) else {
            unreachable!("inputs have at least two dims");
        };
        if self
            .matmul_options
            .method
            .supports_matrix(rows, cols, [row_stride, col_stride])
        {
            Ok(x.clone())
        } else {
            self.contiguous(x)
        }
    }
}
