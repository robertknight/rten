//! ONNX Runtime contrib attention operators.

use rten_parallel::iter::{IntoParallelIterator, ParallelIterator};

use rten_base::bit_set::BitSet;
use rten_gemm::GemmExecutor;
use rten_shape_inference::ops as shape_ops;
use rten_tensor::prelude::*;
use rten_tensor::{NdTensor, NdTensorView, TensorView};

use crate::buffer_pool::{AutoReturn, BufferPool};
use crate::infer_shapes::{InferShapes, impl_infer_shapes};
use crate::operator::{
    InPlaceInputs, OpError, OpRunContext, Operator, OutputList, OutputType, OutputTypeList,
    OutputTypesContext,
};
use crate::ops::{binary_elementwise::add, embedding::rotary_embedding};

use super::{
    BROADCAST_ERROR, PastCache, apply_softcap, causal_mask_row, concat_past_kv,
    merge_attention_heads, sdpa_head, sdpa_multi_head, split_attention_heads, take_past_kv,
};

/// `query` input for MultiHeadAttention which can be either the query tensor
/// or packed QKV tensors.
enum MhaQuery<'a> {
    /// Tensor of shape (batch, kv_seq, num_heads, 3, head_dim)
    Packed(NdTensorView<'a, f32, 5>),
    /// Tensor of shape (batch, seq, hidden) where hidden = num_heads * head_dim
    Unpacked(NdTensorView<'a, f32, 3>),
}

impl<'a> MhaQuery<'a> {
    fn new(query: TensorView<'a, f32>) -> Result<Self, OpError> {
        match query.ndim() {
            5 => Ok(Self::Packed(query.nd_view())),
            3 => Ok(Self::Unpacked(query.nd_view())),
            _ => Err(OpError::invalid_value("query must have 3 or 5 dims")),
        }
    }
}

/// Fused multi-head attention contrib operator.
///
/// See
/// <https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#commicrosoftmultiheadattention>.
#[derive(Debug)]
pub struct MultiHeadAttention {
    pub mask_filter_value: f32,
    pub num_heads: u32,
    pub scale: Option<f32>,
    pub unidirectional: bool,
}

impl MultiHeadAttention {
    fn run_impl(
        &self,
        ctx: &OpRunContext,
        past_key: Option<PastCache>,
        past_value: Option<PastCache>,
    ) -> Result<OutputList, OpError> {
        ctx.outputs().check_unsupported(3, "qk")?;

        // (batch, seq, hidden) or (batch, kv_seq, num_heads, 3, head_size)
        let query: TensorView<f32> = ctx.inputs().require_as(0)?;
        let query = MhaQuery::new(query)?;

        // (batch, kv_seq, hidden). Spec says it can be 4D or 5D as well, but
        // this is not supported.
        let key: Option<NdTensorView<f32, 3>> = ctx.inputs().get_as(1)?;

        // (batch, kv_seq, hidden). Spec says it can be 4D as well, but this is
        // not supported.
        let value: Option<NdTensorView<f32, 3>> = ctx.inputs().get_as(2)?;
        let bias: Option<NdTensorView<f32, 1>> = ctx.inputs().get_as(3)?;

        // (batch, kv_seq). Spec says it can be 1D or 3D, but this is not supported.
        let key_padding_mask: Option<NdTensorView<i32, 2>> = ctx.inputs().get_as(4)?;

        // (batch or 1, num_heads or 1, seq, total_seq)
        let attention_bias: Option<NdTensorView<f32, 4>> = ctx.inputs().get_as(5)?;

        let past_seq_len: Option<NdTensorView<i32, 0>> = ctx.inputs().get_as(8)?;
        if past_seq_len.is_some() {
            return Err(OpError::unsupported_value("past_seq_len is not supported"));
        }

        let cache_indirection: Option<NdTensorView<i32, 3>> = ctx.inputs().get_as(9)?;
        if cache_indirection.is_some() {
            return Err(OpError::unsupported_value(
                "cache_indirection is not supported",
            ));
        }

        let num_heads = self.num_heads as usize;
        if num_heads == 0 {
            return Err(OpError::invalid_value("num_heads must be positive"));
        }

        let (query, key, value, batch_size, seq_len, head_size) = match query {
            MhaQuery::Packed(query) => {
                let [batch_size, kv_seq_len, q_num_heads, three, head_size] = query.shape();

                if key.is_some() {
                    return Err(OpError::invalid_value(
                        "key must be None when query is packed",
                    ));
                }
                if value.is_some() {
                    return Err(OpError::invalid_value(
                        "value must be None when query is packed",
                    ));
                }
                if bias.is_some() {
                    return Err(OpError::invalid_value(
                        "bias is not supported with packed QKV format",
                    ));
                }
                if three != 3 {
                    return Err(OpError::invalid_value(
                        "4th dimension of packed qkv input must be 3",
                    ));
                }
                if q_num_heads != num_heads {
                    return Err(OpError::invalid_value(
                        "2nd dimension of packed qkv input must be equal to number of attention heads",
                    ));
                }
                let q = query.slice((.., .., .., 0, ..));
                let k = query.slice((.., .., .., 1, ..));
                let v = query.slice((.., .., .., 2, ..));

                (
                    // (batch, kv_seq, num_heads, head) => (batch, num_heads, kv_seq, head)
                    q.permuted([0, 2, 1, 3]).as_cow(),
                    k.permuted([0, 2, 1, 3]).as_cow(),
                    v.permuted([0, 2, 1, 3]).as_cow(),
                    batch_size,
                    kv_seq_len,
                    head_size,
                )
            }
            MhaQuery::Unpacked(query) => {
                let [batch_size, seq_len, hidden] = query.shape();
                if hidden % num_heads != 0 {
                    return Err(OpError::incompatible_input_shapes(
                        "Hidden size must be divisible by number of attention heads",
                    ));
                }
                let head_size = hidden / num_heads;

                let (key, value) = match (key, value) {
                    (None, _) => (query, query), // Reference impl ignores if value is some
                    (Some(key), Some(value)) => (key, value),
                    (Some(_), None) => {
                        return Err(OpError::invalid_value(
                            "value input must be set if key input is present",
                        ));
                    }
                };

                let [key_batch, key_seq_len, key_hidden] = key.shape();
                let [value_batch, value_seq_len, v_hidden] = value.shape();
                if key_batch != batch_size
                    || value_batch != batch_size
                    || value_seq_len != key_seq_len
                {
                    return Err(OpError::incompatible_input_shapes(
                        "Key and value batch or sequence lengths do not match",
                    ));
                }
                if key_hidden != hidden {
                    return Err(OpError::incompatible_input_shapes(
                        "Key hidden size does not match query hidden size",
                    ));
                }
                if v_hidden % num_heads != 0 {
                    return Err(OpError::incompatible_input_shapes(
                        "Value hidden size must be divisible by number of attention heads",
                    ));
                }
                let v_head_size = v_hidden / num_heads;

                let (query, key, value) = if let Some(bias) = bias {
                    if bias.shape() != [hidden * 2 + v_hidden] {
                        return Err(OpError::incompatible_input_shapes(
                            "Bias shape does not match QKV hidden sizes",
                        ));
                    }
                    let q_bias = bias.slice(..hidden);
                    let k_bias = bias.slice(hidden..(hidden * 2));
                    let v_bias = bias.slice((hidden * 2)..);

                    let query = add(ctx.pool(), query.as_dyn(), q_bias.as_dyn())?
                        .into_rank::<3>()
                        .unwrap();
                    let key = add(ctx.pool(), key.as_dyn(), k_bias.as_dyn())?
                        .into_rank::<3>()
                        .unwrap();
                    let value = add(ctx.pool(), value.as_dyn(), v_bias.as_dyn())?
                        .into_rank::<3>()
                        .unwrap();
                    (
                        split_attention_heads(ctx.pool(), query.into_cow(), num_heads, head_size)?,
                        split_attention_heads(ctx.pool(), key.into_cow(), num_heads, head_size)?,
                        split_attention_heads(
                            ctx.pool(),
                            value.into_cow(),
                            num_heads,
                            v_head_size,
                        )?,
                    )
                } else {
                    (
                        split_attention_heads(ctx.pool(), query.as_cow(), num_heads, head_size)?,
                        split_attention_heads(ctx.pool(), key.as_cow(), num_heads, head_size)?,
                        split_attention_heads(ctx.pool(), value.as_cow(), num_heads, v_head_size)?,
                    )
                };

                (query, key, value, batch_size, seq_len, head_size)
            }
        };

        // (batch, num_heads, seq, head_size)
        let query = query.auto_return(ctx.pool());
        // (batch, num_heads, kv_seq, head_size)
        let mut key = key.auto_return(ctx.pool());
        // (batch, num_heads, kv_seq, v_head_size)
        let mut value = value.auto_return(ctx.pool());

        // Concatenate present and past KV.
        let past_len = concat_past_kv(ctx.pool(), past_key, past_value, &mut key, &mut value)?;

        // Compute attention output per (batch, head):
        //   out = softmax(scale · Q Kᵀ + bias, masked) · V
        let total_seq_len = key.size(2);
        let scale = self
            .scale
            .unwrap_or_else(|| 1.0 / (head_size as f32).sqrt());

        // Validate attention bias.
        let attention_bias = attention_bias
            .map(|ab| ab.try_broadcast([batch_size, num_heads, seq_len, total_seq_len]))
            .transpose()
            .map_err(|_| BROADCAST_ERROR)?;

        // Validate key padding mask.
        if let Some(key_padding_mask) = key_padding_mask
            && key_padding_mask.shape() != [batch_size, total_seq_len]
        {
            return Err(OpError::incompatible_input_shapes(
                "key_padding_mask shape does not match key sequence length",
            ));
        }

        let gemm = GemmExecutor::new();
        let pool = ctx.pool();
        let attn_out = sdpa_multi_head(
            pool,
            &gemm,
            scale,
            query.view(),
            key.view(),
            value.view(),
            |b, h, row, q_idx| {
                // Add the broadcast attention bias for this query row.
                if let Some(bias) = attention_bias.as_ref() {
                    let bias = bias.slice([b, h, q_idx]);
                    row.iter_mut().zip(bias.iter()).for_each(|(x, b)| {
                        *x += b;
                    });
                }

                // Mask future positions for causal attention.
                if self.unidirectional {
                    causal_mask_row(row, past_len as isize, q_idx, self.mask_filter_value);
                }

                // Mask padded key positions.
                if let Some(key_padding_mask) = key_padding_mask {
                    for (key_idx, x) in row.iter_mut().enumerate() {
                        if key_padding_mask[[b, key_idx]] == 0 {
                            *x = self.mask_filter_value;
                        }
                    }
                }
            },
        );

        let output = merge_attention_heads(pool, attn_out);

        let mut outputs: OutputList = [output.into()].into();
        if ctx.outputs().is_used(1) || ctx.outputs().is_used(2) {
            outputs.push(key.take().into_owned_in(pool).into());
        }
        if ctx.outputs().is_used(2) {
            outputs.push(value.take().into_owned_in(pool).into());
        }
        Ok(outputs)
    }
}

impl Operator for MultiHeadAttention {
    fn name(&self) -> &str {
        "MultiHeadAttention"
    }

    fn max_inputs(&self) -> Option<usize> {
        Some(10)
    }

    fn max_outputs(&self) -> Option<usize> {
        // Outputs are output, present_key, present_value, qk. The `qk` output
        // is not yet implemented.
        Some(4)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        // (batch, num_heads, past_seq, head_size)
        let past_key: Option<NdTensorView<f32, 4>> = ctx.inputs().get_as(6)?;
        let past_value: Option<NdTensorView<f32, 4>> = ctx.inputs().get_as(7)?;
        self.run_impl(
            ctx,
            past_key.map(PastCache::View),
            past_value.map(PastCache::View),
        )
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        // past_key and past_value.
        BitSet::from_indices([6, 7])
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        let (past_key, past_value) = take_past_kv(in_place, 6, 7)?;
        self.run_impl(ctx, past_key, past_value)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some([OutputType::CopyFromInput(0)].into())
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(self)
    }
}

impl_infer_shapes!(
    MultiHeadAttention,
    op,
    shape_ops::MultiHeadAttention {
        num_heads: op.num_heads,
    }
);

/// Build the present key or value cache for grouped-query attention.
///
/// `new` contains the new key or value tokens with shape `(batch, seq,
/// kv_heads, head_size)`. `past`, if present, has shape `(batch, kv_heads,
/// past_seq, head_size)`. `past_len(b)` is the offset at which batch `b`'s new
/// tokens are written (which can be less than `past_seq` when the cache is
/// right-padded). The result has shape `(batch, kv_heads, present_seq,
/// head_size)`.
///
/// The `past` cache is extended in-place if possible.
fn gqa_present_cache(
    pool: &BufferPool,
    past: Option<PastCache>,
    new: NdTensorView<f32, 4>,
    past_len: impl Fn(usize) -> usize,
    present_seq: usize,
) -> NdTensor<f32, 4> {
    let [batch, seq, kv_heads, head_size] = new.shape();
    let past_seq = past.as_ref().map(|p| p.shape()[2]).unwrap_or(0);
    let is_append = (0..batch).all(|b| past_len(b) == past_seq);

    // Extend owned past cache in-place if possible.
    let past = match past {
        Some(PastCache::Owned(mut past)) if is_append && past.has_capacity(2, present_seq) => {
            // `new` is (batch, seq, kv_heads, head_size); the cache is
            // (batch, kv_heads, seq, head_size).
            past.append(2, &new.permuted([0, 2, 1, 3]))
                .expect("cache has capacity");
            return past;
        }
        past => past,
    };

    // Otherwise allocate a new present cache with both past and new tokens.
    let mut present = NdTensor::zeros_in(pool, [batch, kv_heads, present_seq, head_size]);
    {
        let past = past.as_ref().map(|p| p.view());
        for b in 0..batch {
            let past_b = past_len(b);
            for h in 0..kv_heads {
                if let Some(past) = past.as_ref() {
                    present
                        .slice_mut((b, h, ..past_b))
                        .copy_from(&past.slice((b, h, ..past_b)));
                }
                present
                    .slice_mut((b, h, past_b..past_b + seq))
                    .copy_from(&new.slice((b, .., h)));
            }
        }
    }

    // Return the old owned buffer to the pool.
    if let Some(PastCache::Owned(past)) = past {
        past.auto_return(pool);
    }

    present
}

/// Fused grouped-query attention contrib operator.
///
/// See
/// <https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.GroupQueryAttention>.
#[derive(Debug)]
pub struct GroupQueryAttention {
    pub num_heads: u32,
    pub kv_num_heads: u32,
    pub scale: Option<f32>,
    pub do_rotary: bool,
    pub rotary_interleaved: bool,
    /// Left window size for local (sliding-window) attention, or `None` if
    /// unused.
    pub local_window_size: Option<u32>,
    pub softcap: f32,
    pub smooth_softmax: bool,
}

impl GroupQueryAttention {
    fn run_impl(
        &self,
        ctx: &OpRunContext,
        past_key: Option<PastCache>,
        past_value: Option<PastCache>,
    ) -> Result<OutputList, OpError> {
        ctx.outputs().check_unsupported(3, "output_qk")?;

        let inputs = ctx.inputs();

        // (batch, seq, q_hidden)
        let query: NdTensorView<f32, 3> = inputs.require_as(0)?;
        // (batch, seq, kv_hidden). Absent if Q, K and V are packed into
        // `query`.
        let key: Option<NdTensorView<f32, 3>> = inputs.get_as(1)?;
        let value: Option<NdTensorView<f32, 3>> = inputs.get_as(2)?;

        // (batch,). Equal to total_sequence_lengths - 1.
        //
        // For ONNX Runtime compatibility, accept `(batch, 1)` as well.
        let mut seqlens_k: TensorView<i32> = inputs.require_as(5)?;
        while seqlens_k.ndim() > 1 && seqlens_k.size(seqlens_k.ndim() - 1) == 1 {
            seqlens_k.remove_axis(seqlens_k.ndim() - 1);
        }
        let seqlens_k = seqlens_k
            .into_rank::<1>()
            .map_err(|_| OpError::unsupported_value("seqlens_k must be a vector"))?;

        // Maximum total sequence length (past + new) across the batch.
        //
        // This should be a scalar. For ONNX Runtime compatibility, accept any
        // tensor with one element.
        let total_seqlen: TensorView<i32> = inputs.require_as(6)?;
        let total_sequence_length = total_seqlen
            .item()
            .copied()
            .ok_or_else(|| OpError::invalid_value("total_sequence_length must have one element"))?;
        // (max_seq, head_size / 2)
        let cos_cache: Option<NdTensorView<f32, 2>> = inputs.get_as(7)?;
        let sin_cache: Option<NdTensorView<f32, 2>> = inputs.get_as(8)?;
        // (batch, seq)
        let position_ids: Option<NdTensorView<i32, 2>> = inputs.get_as(9)?;
        // (batch or 1, num_heads or 1, seq, total_seq)
        let attention_bias: Option<NdTensorView<f32, 4>> = inputs.get_as(10)?;
        let head_sink: Option<NdTensorView<f32, 1>> = inputs.get_as(11)?;

        if head_sink.is_some() {
            return Err(OpError::unsupported_value("head_sink is not supported"));
        }
        if self.smooth_softmax {
            return Err(OpError::unsupported_value(
                "smooth_softmax is not supported",
            ));
        }

        let num_heads = self.num_heads as usize;
        let kv_num_heads = self.kv_num_heads as usize;
        if num_heads == 0 || kv_num_heads == 0 {
            return Err(OpError::invalid_value(
                "num_heads and kv_num_heads must be positive",
            ));
        }
        if !num_heads.is_multiple_of(kv_num_heads) {
            return Err(OpError::invalid_value(
                "num_heads must be a multiple of kv_num_heads",
            ));
        }

        // Reshape of `query` used by the packed QKV path. Declared outside the
        // match so that views of it outlive the arm that creates it.
        let packed_heads;

        // Split Q, K and V into per-head views of shape
        // (batch, seq, heads, head_size).
        let (query, key, value) = match (key, value) {
            (Some(key), Some(value)) => {
                let [batch, seq, q_hidden] = query.shape();
                if !q_hidden.is_multiple_of(num_heads) {
                    return Err(OpError::incompatible_input_shapes(
                        "query hidden size must be divisible by num_heads",
                    ));
                }
                let head_size = q_hidden / num_heads;

                let [key_batch, kv_seq, kv_hidden] = key.shape();
                let [value_batch, value_seq, value_hidden] = value.shape();
                if key_batch != batch || value_batch != batch {
                    return Err(OpError::incompatible_input_shapes(
                        "key and value batch size must match query",
                    ));
                }
                if kv_seq != value_seq || kv_hidden != value_hidden {
                    return Err(OpError::incompatible_input_shapes(
                        "key and value must have the same shape",
                    ));
                }
                if kv_hidden != kv_num_heads * head_size {
                    return Err(OpError::incompatible_input_shapes(
                        "key hidden size must equal kv_num_heads * head_size",
                    ));
                }
                // Shared KV buffer mode (kv_seq == 0) and cross attention are
                // not supported. New key/value sequence length must match the
                // query.
                if kv_seq != seq {
                    return Err(OpError::unsupported_value(
                        "key sequence length must match query sequence length",
                    ));
                }

                (
                    query.reshaped([batch, seq, num_heads, head_size]),
                    key.reshaped([batch, seq, kv_num_heads, head_size]),
                    value.reshaped([batch, seq, kv_num_heads, head_size]),
                )
            }
            // In the packed QKV format the `key` and `value` inputs are absent
            // and `query` contains the Q, K and V heads concatenated along the
            // hidden axis.
            (None, None) => {
                let [batch, seq, packed_hidden] = query.shape();
                let total_heads = num_heads + 2 * kv_num_heads;
                if !packed_hidden.is_multiple_of(total_heads) {
                    return Err(OpError::incompatible_input_shapes(
                        "packed query hidden size must be divisible by num_heads + 2 * kv_num_heads",
                    ));
                }
                let head_size = packed_hidden / total_heads;
                packed_heads = query.reshaped([batch, seq, total_heads, head_size]);
                (
                    packed_heads.slice((.., .., ..num_heads)).as_cow(),
                    packed_heads
                        .slice((.., .., num_heads..num_heads + kv_num_heads))
                        .as_cow(),
                    packed_heads
                        .slice((.., .., num_heads + kv_num_heads..))
                        .as_cow(),
                )
            }
            _ => {
                return Err(OpError::invalid_value(
                    "key and value must both be present or both absent",
                ));
            }
        };
        let [batch, seq, _, head_size] = query.shape();

        // Resolve per-batch sequence lengths.
        if seqlens_k.len() != batch {
            return Err(OpError::incompatible_input_shapes(
                "seqlens_k must have batch_size elements",
            ));
        }

        if total_sequence_length <= 0 {
            return Err(OpError::invalid_value(
                "total_sequence_length must be positive",
            ));
        }
        let total_sequence_length = total_sequence_length as usize;

        let past_seq = match (&past_key, &past_value) {
            (Some(past_key), Some(past_value)) => {
                let [pk_batch, pk_heads, pk_seq, pk_head_size] = past_key.shape();
                let [pv_batch, pv_heads, pv_seq, pv_head_size] = past_value.shape();
                if pk_batch != batch
                    || pv_batch != batch
                    || pk_heads != kv_num_heads
                    || pv_heads != kv_num_heads
                    || pk_head_size != head_size
                    || pv_head_size != head_size
                    || pk_seq != pv_seq
                {
                    return Err(OpError::incompatible_input_shapes(
                        "past_key/past_value shape does not match",
                    ));
                }
                pk_seq
            }
            (None, None) => 0,
            _ => {
                return Err(OpError::invalid_value(
                    "past_key and past_value must both be present or both absent",
                ));
            }
        };

        let present_seq = past_seq + seq;
        let is_first_prompt = seq == total_sequence_length;
        let is_subsequent_prompt = seq > 1 && seq != total_sequence_length;

        if is_subsequent_prompt && batch != 1 {
            return Err(OpError::unsupported_value(
                "batch size must be 1 when sequence_length > 1 and a past context is given",
            ));
        }
        if !is_first_prompt && !is_subsequent_prompt && seq != 1 {
            return Err(OpError::invalid_value(
                "sequence_length must be 1 when query is not a prompt",
            ));
        }

        for &len in seqlens_k.iter() {
            if len < 0 || len as usize >= present_seq {
                return Err(OpError::invalid_value("seqlens_k entry is out of range"));
            }
            if (len as usize + 1) < seq {
                return Err(OpError::invalid_value(
                    "seqlens_k entry is too small for the query sequence length",
                ));
            }
        }

        // Validate attention bias.
        if let Some(bias) = attention_bias.as_ref() {
            let [bias_batch, bias_heads, bias_seq, bias_total] = bias.shape();
            if (bias_batch != 1 && bias_batch != batch)
                || (bias_heads != 1 && bias_heads != num_heads)
                || bias_seq < seq
                || bias_total < present_seq
            {
                return Err(OpError::incompatible_input_shapes(
                    "attention_bias shape is incompatible with query/key shapes",
                ));
            }
        }

        let past_len = |batch_idx: usize| -> usize {
            if is_first_prompt {
                0
            } else {
                (seqlens_k[batch_idx] as usize + 1) - seq
            }
        };

        let scale = self
            .scale
            .unwrap_or_else(|| 1.0 / (head_size as f32).sqrt());

        // Apply rotary embeddings to Q and K
        let (rotary_q, rotary_k) = if self.do_rotary {
            let (Some(cos), Some(sin)) = (cos_cache, sin_cache) else {
                return Err(OpError::invalid_value(
                    "cos_cache and sin_cache are required when do_rotary is set",
                ));
            };
            let rotary_dim = cos.size(1) * 2;

            // Position of each token.
            let pos_ids = if let Some(position_ids) = position_ids {
                position_ids.as_cow()
            } else {
                NdTensor::from_fn([batch, seq], |[b, s]| (past_len(b) + s) as i32).into_cow()
            };

            // `rotary_embedding` takes a (batch, heads, seq, head_size) input
            // when given a 4D tensor, and returns the result in that layout.
            //
            // TODO - These two calls each gather the cos/sin caches with the
            // same `pos_ids`. Gather once and reuse.
            let q = rotary_embedding(
                ctx.pool(),
                // (batch, seq, heads, head_size) => (batch, heads, seq, head_size)
                query.permuted([0, 2, 1, 3]).as_dyn(),
                cos.as_dyn(),
                sin.as_dyn(),
                Some(pos_ids.view()),
                self.rotary_interleaved,
                num_heads,
                rotary_dim,
            )?;
            let k = rotary_embedding(
                ctx.pool(),
                // (batch, seq, heads, head_size) => (batch, heads, seq, head_size)
                key.permuted([0, 2, 1, 3]).as_dyn(),
                cos.as_dyn(),
                sin.as_dyn(),
                Some(pos_ids.view()),
                self.rotary_interleaved,
                kv_num_heads,
                rotary_dim,
            )?;
            (Some(q), Some(k))
        } else {
            (None, None)
        };

        // Restore the (batch, seq, heads, head_size) layout of the rotated
        // tensors.
        let query = rotary_q
            .as_ref()
            // (batch, heads, seq, head_size) => (batch, seq, heads, head_size)
            .map(|q| q.nd_view::<4>().permuted([0, 2, 1, 3]))
            .unwrap_or(query.view());
        let key = rotary_k
            .as_ref()
            // (batch, heads, seq, head_size) => (batch, seq, heads, head_size)
            .map(|k| k.nd_view::<4>().permuted([0, 2, 1, 3]))
            .unwrap_or(key.view());

        // (batch, seq, num_heads, head_size) => (batch, num_heads, seq, head_size)
        let query = query.permuted([0, 2, 1, 3]);

        // Build the present key/value caches in BNSH layout by concatenating the
        // past cache with the new key/value tokens. When the past caches are
        // owned and have spare capacity, they are extended in place.

        let present_key =
            gqa_present_cache(ctx.pool(), past_key, key.view(), past_len, present_seq);
        let present_value =
            gqa_present_cache(ctx.pool(), past_value, value.view(), past_len, present_seq);

        // Compute attention output
        let kv_factor = num_heads / kv_num_heads;
        let mut attn_out = NdTensor::uninit_in(ctx.pool(), [batch, num_heads, seq, head_size]);
        let attention_bias = attention_bias.map(|b| b.to_contiguous_in(ctx.pool()));

        let gemm = GemmExecutor::<f32>::new();
        let pool = ctx.pool();
        attn_out
            .inner_iter_mut::<2>()
            .into_par_iter()
            .enumerate()
            .for_each(|(i, out)| {
                let b = i / num_heads;
                let h = i % num_heads;
                let kv_head = h / kv_factor;
                let kv_len = (seqlens_k[b] + 1) as usize;
                let causal_past = past_len(b);

                let q_head = query.slice([b, h]);
                let k_head = present_key.slice((b, kv_head, ..kv_len));
                let v_head = present_value.slice((b, kv_head, ..kv_len));
                let head_bias = attention_bias.as_ref().map(|bias| {
                    let bb = if bias.size(0) == 1 { 0 } else { b };
                    let hh = if bias.size(1) == 1 { 0 } else { h };
                    bias.slice([bb, hh])
                });

                sdpa_head(pool, &gemm, scale, q_head, k_head, v_head, out, |row, s| {
                    let bias = head_bias.as_ref().map(|bs| bs.slice(s).data().unwrap());
                    let seq_causal = causal_past + s + 1;
                    let (start, window) = match self.local_window_size {
                        Some(local) if seq_causal > local as usize => {
                            let local = local as usize;
                            (seq_causal - local, local)
                        }
                        _ => (0, seq_causal),
                    };

                    let attended = &mut row[start..start + window];

                    apply_softcap(attended, self.softcap);

                    if let Some(bias) = bias {
                        for (x, b) in attended.iter_mut().zip(&bias[start..start + window]) {
                            *x += b;
                        }
                    }

                    for x in &mut row[..start] {
                        *x = f32::NEG_INFINITY;
                    }
                    for x in &mut row[seq_causal..] {
                        *x = f32::NEG_INFINITY;
                    }
                });
            });

        // Safety: every (seq, head_size) block was written by the GEMM above.
        let attn_out = unsafe { attn_out.assume_init() };

        // (batch, num_heads, seq, head_size) -> (batch, seq, num_heads * head_size).
        let output = merge_attention_heads(ctx.pool(), attn_out);

        let mut outputs: OutputList = [output.into()].into();
        if ctx.outputs().is_used(1) || ctx.outputs().is_used(2) {
            outputs.push(present_key.into());
            outputs.push(present_value.into());
        }
        Ok(outputs)
    }
}

impl Operator for GroupQueryAttention {
    fn name(&self) -> &str {
        "GroupQueryAttention"
    }

    fn max_inputs(&self) -> Option<usize> {
        // Spec defines up to 16 inputs. Quantization scale and Q/K norm weight
        // inputs (12-15) are not supported.
        Some(12)
    }

    fn max_outputs(&self) -> Option<usize> {
        // Outputs are output, present_key, present_value, output_qk. The
        // `output_qk` output is not implemented.
        Some(4)
    }

    fn run(&self, ctx: &OpRunContext) -> Result<OutputList, OpError> {
        // (batch, kv_num_heads, past_seq, head_size)
        let past_key: Option<NdTensorView<f32, 4>> = ctx.inputs().get_as(3)?;
        let past_value: Option<NdTensorView<f32, 4>> = ctx.inputs().get_as(4)?;
        self.run_impl(
            ctx,
            past_key.map(PastCache::View),
            past_value.map(PastCache::View),
        )
    }

    fn in_place_inputs(&self) -> BitSet<u16> {
        // past_key and past_value.
        BitSet::from_indices([3, 4])
    }

    fn run_in_place(
        &self,
        in_place: InPlaceInputs,
        ctx: &OpRunContext,
    ) -> Result<OutputList, OpError> {
        let (past_key, past_value) = take_past_kv(in_place, 3, 4)?;
        self.run_impl(ctx, past_key, past_value)
    }

    fn output_types(&self, _ctx: &OutputTypesContext) -> Option<OutputTypeList> {
        Some(
            [
                OutputType::CopyFromInput(0),
                OutputType::CopyFromInput(0),
                OutputType::CopyFromInput(0),
            ]
            .into_iter()
            .collect(),
        )
    }

    fn as_infer_shapes(&self) -> Option<&dyn InferShapes> {
        Some(self)
    }
}

impl_infer_shapes!(
    GroupQueryAttention,
    op,
    shape_ops::GroupQueryAttention {
        num_heads: op.num_heads,
        kv_num_heads: op.kv_num_heads,
    }
);

#[cfg(test)]
mod tests {
    use rten_base::bit_set::BitSet;
    use rten_simd::SimdOp;
    use rten_tensor::prelude::*;
    use rten_tensor::rng::XorShiftRng;
    use rten_tensor::test_util::expect_equal;
    use rten_tensor::{NdTensor, Tensor};
    use rten_testing::TestCases;
    use rten_vecmath::Softmax as SoftmaxSimd;

    use super::super::tests::check_in_place_kv_cache;
    use super::{GroupQueryAttention, MultiHeadAttention};
    use crate::buffer_pool::BufferPool;
    use crate::operator::{InputList, OpError, OpRunContext, Operator, OperatorExt, OutputMask};
    use crate::value::ValueView;

    /// Reference implementation of causal grouped-query attention.
    #[allow(clippy::too_many_arguments)]
    fn reference_gqa(
        query: &NdTensor<f32, 3>,
        key: &NdTensor<f32, 3>,
        value: &NdTensor<f32, 3>,
        past_key: Option<&NdTensor<f32, 4>>,
        past_value: Option<&NdTensor<f32, 4>>,
        num_heads: usize,
        kv_num_heads: usize,
        scale: f32,
    ) -> NdTensor<f32, 3> {
        let [batch, seq, q_hidden] = query.shape();
        let head_size = q_hidden / num_heads;
        let past_seq = past_key.map(|p| p.size(2)).unwrap_or(0);
        let total = past_seq + seq;
        let kv_factor = num_heads / kv_num_heads;

        // Build the full key/value caches: (batch, kv_num_heads, total, head_size).
        let gather = |new: &NdTensor<f32, 3>, past: Option<&NdTensor<f32, 4>>| {
            NdTensor::from_fn([batch, kv_num_heads, total, head_size], |[b, h, t, d]| {
                if t < past_seq {
                    past.unwrap()[[b, h, t, d]]
                } else {
                    new[[b, t - past_seq, h * head_size + d]]
                }
            })
        };
        let k_full = gather(key, past_key);
        let v_full = gather(value, past_value);

        let mut out = NdTensor::zeros([batch, seq, q_hidden]);
        for b in 0..batch {
            for n in 0..num_heads {
                let kv_head = n / kv_factor;
                for s in 0..seq {
                    // Causal limit: query at position `past_seq + s` attends to
                    // key positions `0..=past_seq + s`.
                    let limit = past_seq + s + 1;
                    let mut scores = vec![0.0f32; limit];
                    for (t, score) in scores.iter_mut().enumerate() {
                        let mut dot = 0.0;
                        for d in 0..head_size {
                            dot += query[[b, s, n * head_size + d]] * k_full[[b, kv_head, t, d]];
                        }
                        *score = dot * scale;
                    }

                    SoftmaxSimd::new_mut(&mut scores).dispatch();

                    for d in 0..head_size {
                        let mut acc = 0.0;
                        for (t, score) in scores.iter().enumerate() {
                            acc += score * v_full[[b, kv_head, t, d]];
                        }
                        out[[b, s, n * head_size + d]] = acc;
                    }
                }
            }
        }
        out
    }

    /// Run [`GroupQueryAttention`] with the given inputs, returning all outputs.
    fn run_gqa(
        op: &GroupQueryAttention,
        query: &NdTensor<f32, 3>,
        key: &NdTensor<f32, 3>,
        value: &NdTensor<f32, 3>,
        past_key: Option<&NdTensor<f32, 4>>,
        past_value: Option<&NdTensor<f32, 4>>,
        seqlens_k: &NdTensor<i32, 1>,
        total_seqlen: i32,
    ) -> Result<Vec<Tensor>, OpError> {
        let total = NdTensor::from_scalar(total_seqlen);
        let inputs = [
            Some(ValueView::from(query.view())),
            Some(ValueView::from(key.view())),
            Some(ValueView::from(value.view())),
            past_key.map(|p| ValueView::from(p.view())),
            past_value.map(|p| ValueView::from(p.view())),
            Some(ValueView::from(seqlens_k.view())),
            Some(ValueView::from(total.view())),
        ];
        let input_list = InputList::from_optional(&inputs);
        let pool = BufferPool::new();
        let ctx = OpRunContext::new(&pool, &input_list, OutputMask::all_used(3));
        op.run(&ctx)
            .map(|outputs| outputs.into_iter().map(|o| o.try_into().unwrap()).collect())
    }

    fn default_gqa(num_heads: u32, kv_num_heads: u32, scale: Option<f32>) -> GroupQueryAttention {
        GroupQueryAttention {
            num_heads,
            kv_num_heads,
            scale,
            do_rotary: false,
            rotary_interleaved: false,
            local_window_size: None,
            softcap: 0.0,
            smooth_softmax: false,
        }
    }

    #[test]
    fn test_group_query_attention() {
        #[derive(Debug)]
        struct Case {
            num_heads: u32,
            kv_num_heads: u32,
            seq: usize,
            past_seq: usize,
            batch: usize,
            scale: Option<f32>,
        }

        let cases = [
            // Multi-head self-attention prompt (no past, no grouping).
            Case {
                num_heads: 2,
                kv_num_heads: 2,
                seq: 4,
                past_seq: 0,
                batch: 1,
                scale: None,
            },
            // Grouped-query prompt: 4 query heads share 2 KV heads.
            Case {
                num_heads: 4,
                kv_num_heads: 2,
                seq: 3,
                past_seq: 0,
                batch: 1,
                scale: Some(0.3),
            },
            // Multi-query decode: 1 new token, several past tokens, 1 KV head.
            Case {
                num_heads: 4,
                kv_num_heads: 1,
                seq: 1,
                past_seq: 5,
                batch: 1,
                scale: None,
            },
            // Subsequent prompt: new tokens appended to an existing cache.
            Case {
                num_heads: 4,
                kv_num_heads: 2,
                seq: 3,
                past_seq: 2,
                batch: 1,
                scale: None,
            },
            // Multiple batch items.
            Case {
                num_heads: 2,
                kv_num_heads: 1,
                seq: 3,
                past_seq: 0,
                batch: 2,
                scale: None,
            },
        ];

        cases.test_each(|case| {
            let &Case {
                num_heads,
                kv_num_heads,
                seq,
                past_seq,
                batch,
                scale,
            } = case;
            let head_size = 8;
            let q_hidden = num_heads as usize * head_size;
            let kv_hidden = kv_num_heads as usize * head_size;
            let total = past_seq + seq;

            let mut rng = XorShiftRng::new(1234);
            let query = NdTensor::<f32, 3>::rand([batch, seq, q_hidden], &mut rng);
            let key = NdTensor::<f32, 3>::rand([batch, seq, kv_hidden], &mut rng);
            let value = NdTensor::<f32, 3>::rand([batch, seq, kv_hidden], &mut rng);
            let (past_key, past_value) = if past_seq > 0 {
                (
                    Some(NdTensor::<f32, 4>::rand(
                        [batch, kv_num_heads as usize, past_seq, head_size],
                        &mut rng,
                    )),
                    Some(NdTensor::<f32, 4>::rand(
                        [batch, kv_num_heads as usize, past_seq, head_size],
                        &mut rng,
                    )),
                )
            } else {
                (None, None)
            };
            let seqlens_k = NdTensor::<i32, 1>::full([batch], total as i32 - 1);

            let op = default_gqa(num_heads, kv_num_heads, scale);
            let resolved_scale = scale.unwrap_or(1.0 / (head_size as f32).sqrt());
            let outputs = run_gqa(
                &op,
                &query,
                &key,
                &value,
                past_key.as_ref(),
                past_value.as_ref(),
                &seqlens_k,
                total as i32,
            )
            .unwrap();

            let expected = reference_gqa(
                &query,
                &key,
                &value,
                past_key.as_ref(),
                past_value.as_ref(),
                num_heads as usize,
                kv_num_heads as usize,
                resolved_scale,
            );
            expect_equal(&outputs[0].nd_view::<3>(), &expected.view()).unwrap();

            assert_eq!(outputs[0].shape(), [batch, seq, q_hidden]);
            assert_eq!(
                outputs[1].shape(),
                [batch, kv_num_heads as usize, total, head_size]
            );
            assert_eq!(
                outputs[2].shape(),
                [batch, kv_num_heads as usize, total, head_size]
            );
        });
    }

    #[test]
    fn test_group_query_attention_present_cache() {
        let op = default_gqa(2, 1, Some(1.0));
        let query = NdTensor::<f32, 3>::zeros([1, 1, 16]);
        let key = NdTensor::from([[[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]]);
        let value = NdTensor::from([[[8.0f32, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]]]);
        let past_key = NdTensor::<f32, 4>::zeros([1, 1, 2, 8]);
        let past_value =
            NdTensor::<f32, 4>::from_fn([1, 1, 2, 8], |[_, _, t, d]| (t * 8 + d) as f32);
        let seqlens_k = NdTensor::from([2i32]); // total - 1 = 2

        let outputs = run_gqa(
            &op,
            &query,
            &key,
            &value,
            Some(&past_key),
            Some(&past_value),
            &seqlens_k,
            3,
        )
        .unwrap();

        let present_key = outputs[1].nd_view::<4>();

        // The present cache should contain the past cache followed by the new
        // key/value tokens.
        assert_eq!(present_key.slice((0, 0, 0)).to_vec(), vec![0.0; 8]);
        assert_eq!(present_key.slice((0, 0, 1)).to_vec(), vec![0.0; 8]);
        assert_eq!(
            present_key.slice((0, 0, 2)).to_vec(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
    }

    #[test]
    fn test_group_query_attention_packed_qkv() {
        let (num_heads, kv_num_heads, head_size) = (4u32, 2u32, 8);
        let (batch, seq) = (1, 3);
        let q_hidden = num_heads as usize * head_size;
        let kv_hidden = kv_num_heads as usize * head_size;

        let mut rng = XorShiftRng::new(1234);
        let packed = NdTensor::<f32, 3>::rand([batch, seq, q_hidden + 2 * kv_hidden], &mut rng);

        // Q, K and V occupy consecutive slices of the hidden axis.
        let query = packed.slice((.., .., ..q_hidden)).to_tensor();
        let key = packed
            .slice((.., .., q_hidden..q_hidden + kv_hidden))
            .to_tensor();
        let value = packed.slice((.., .., q_hidden + kv_hidden..)).to_tensor();

        let op = default_gqa(num_heads, kv_num_heads, None);
        let seqlens_k = NdTensor::<i32, 1>::full([batch], seq as i32 - 1);
        let total = NdTensor::from_scalar(seq as i32);

        let inputs = [
            Some(ValueView::from(packed.view())),
            None, // key
            None, // value
            None, // past_key
            None, // past_value
            Some(ValueView::from(seqlens_k.view())),
            Some(ValueView::from(total.view())),
        ];
        let input_list = InputList::from_optional(&inputs);
        let pool = BufferPool::new();
        let ctx = OpRunContext::new(&pool, &input_list, OutputMask::all_used(3));
        let packed_outputs: Vec<Tensor> = op
            .run(&ctx)
            .unwrap()
            .into_iter()
            .map(|o| o.try_into().unwrap())
            .collect();

        // The packed inputs must produce the same result as the equivalent
        // separate Q, K and V inputs.
        let outputs = run_gqa(
            &op, &query, &key, &value, None, None, &seqlens_k, seq as i32,
        )
        .unwrap();

        assert_eq!(packed_outputs[0].shape(), [batch, seq, q_hidden]);
        for (packed, separate) in packed_outputs.iter().zip(&outputs) {
            expect_equal(&packed.view(), &separate.view()).unwrap();
        }
    }

    #[test]
    fn test_group_query_attention_total_sequence_length() {
        let mut rng = XorShiftRng::new(1234);
        let query = NdTensor::<f32, 3>::rand([1, 2, 16], &mut rng);
        let key = NdTensor::<f32, 3>::rand([1, 2, 8], &mut rng);
        let value = NdTensor::<f32, 3>::rand([1, 2, 8], &mut rng);
        let seqlens_k = NdTensor::from([1i32]);
        let op = default_gqa(2, 1, None);

        let run = |total_seqlen: Tensor<i32>| {
            let inputs = [
                Some(ValueView::from(query.view())),
                Some(ValueView::from(key.view())),
                Some(ValueView::from(value.view())),
                None,
                None,
                Some(ValueView::from(seqlens_k.view())),
                Some(ValueView::from(total_seqlen.view())),
            ];
            op.run_simple::<_, Tensor>(InputList::from_optional(&inputs))
        };

        // A vector with one element is equivalent to a scalar.
        let expected = run(Tensor::from(2)).unwrap();
        assert_eq!(run(Tensor::from([2])).unwrap(), expected);

        assert_eq!(
            run(Tensor::from([2, 2])).err().unwrap(),
            OpError::invalid_value("total_sequence_length must have one element")
        );
    }

    #[test]
    fn test_group_query_attention_rejects_unsupported() {
        let query = NdTensor::<f32, 3>::zeros([1, 2, 16]);
        let key = NdTensor::<f32, 3>::zeros([1, 2, 8]);
        let value = NdTensor::<f32, 3>::zeros([1, 2, 8]);
        let seqlens_k = NdTensor::from([1i32]);

        // smooth_softmax is not supported.
        let mut op = default_gqa(2, 1, None);
        op.smooth_softmax = true;
        let result = run_gqa(&op, &query, &key, &value, None, None, &seqlens_k, 2);
        assert_eq!(
            result.err().unwrap(),
            OpError::unsupported_value("smooth_softmax is not supported")
        );

        // num_heads must be a multiple of kv_num_heads.
        let op = default_gqa(3, 2, None);
        let result = run_gqa(&op, &query, &key, &value, None, None, &seqlens_k, 2);
        assert_eq!(
            result.err().unwrap(),
            OpError::invalid_value("num_heads must be a multiple of kv_num_heads")
        );

        // Inconsistent seqlens_k / total_sequence_length
        let op = default_gqa(2, 1, None);
        let result = run_gqa(
            &op,
            &query,
            &key,
            &value,
            None,
            None,
            &NdTensor::from([0i32]),
            1,
        );
        assert_eq!(
            result.err().unwrap(),
            OpError::invalid_value("seqlens_k entry is too small for the query sequence length")
        );

        // First-prompt query (seq == total_sequence_length) whose seqlens_k entry
        // is smaller than the sequence length.
        let op = default_gqa(2, 1, None);
        let result = run_gqa(
            &op,
            &query,
            &key,
            &value,
            None,
            None,
            &NdTensor::from([0i32]),
            2,
        );
        assert_eq!(
            result.err().unwrap(),
            OpError::invalid_value("seqlens_k entry is too small for the query sequence length")
        );

        // seqlens_k implies a past context larger than the supplied past_key
        // cache (past_seq = 2 but seqlens_k = 9 => 8 past tokens for a 1-token
        // decode query).
        let op = default_gqa(2, 1, None);
        let q1 = NdTensor::<f32, 3>::zeros([1, 1, 16]);
        let k1 = NdTensor::<f32, 3>::zeros([1, 1, 8]);
        let v1 = NdTensor::<f32, 3>::zeros([1, 1, 8]);
        let past_key = NdTensor::<f32, 4>::zeros([1, 1, 2, 8]);
        let past_value = NdTensor::<f32, 4>::zeros([1, 1, 2, 8]);
        let result = run_gqa(
            &op,
            &q1,
            &k1,
            &v1,
            Some(&past_key),
            Some(&past_value),
            &NdTensor::from([9i32]),
            10,
        );
        assert_eq!(
            result.err().unwrap(),
            OpError::invalid_value("seqlens_k entry is out of range")
        );
    }

    #[test]
    fn test_group_query_attention_omits_unrequested_kv_cache() {
        let op = default_gqa(2, 1, None);
        let query = NdTensor::<f32, 3>::zeros([1, 2, 16]);
        let key = NdTensor::<f32, 3>::zeros([1, 2, 8]);
        let value = NdTensor::<f32, 3>::zeros([1, 2, 8]);
        let seqlens_k = NdTensor::from([1i32]);
        let total = NdTensor::from_scalar(2i32);
        let input_vec = [
            Some(ValueView::from(query.view())),
            Some(ValueView::from(key.view())),
            Some(ValueView::from(value.view())),
            None,
            None,
            Some(ValueView::from(seqlens_k.view())),
            Some(ValueView::from(total.view())),
        ];
        let input_list = InputList::from_optional(&input_vec);
        let pool = BufferPool::new();

        // When only the first output is requested, the present KV caches are not
        // materialized as outputs.
        let ctx = OpRunContext::new(
            &pool,
            &input_list,
            OutputMask::new(BitSet::from_indices([0]), 3),
        );
        let outputs = op.run(&ctx).unwrap();
        assert_eq!(outputs.len(), 1);

        // When a KV-cache output is requested, all three outputs are returned.
        let ctx = OpRunContext::new(
            &pool,
            &input_list,
            OutputMask::new(BitSet::from_indices([0, 1]), 3),
        );
        let outputs = op.run(&ctx).unwrap();
        assert_eq!(outputs.len(), 3);
    }

    #[test]
    fn test_group_query_attention_validates_attention_bias() {
        // Run GQA with an `attention_bias` input (index 10).
        let run_with_bias = |bias: &NdTensor<f32, 4>| -> Result<Vec<Tensor>, OpError> {
            let op = default_gqa(2, 1, None);
            let query = NdTensor::<f32, 3>::zeros([1, 2, 16]);
            let key = NdTensor::<f32, 3>::zeros([1, 2, 8]);
            let value = NdTensor::<f32, 3>::zeros([1, 2, 8]);
            let seqlens_k = NdTensor::from([1i32]);
            let total = NdTensor::from_scalar(2i32);
            let inputs = [
                Some(ValueView::from(query.view())),
                Some(ValueView::from(key.view())),
                Some(ValueView::from(value.view())),
                None, // past_key
                None, // past_value
                Some(ValueView::from(seqlens_k.view())),
                Some(ValueView::from(total.view())),
                None, // cos_cache
                None, // sin_cache
                None, // position_ids
                Some(ValueView::from(bias.view())),
            ];
            let input_list = InputList::from_optional(&inputs);
            let pool = BufferPool::new();
            let ctx = OpRunContext::new(&pool, &input_list, OutputMask::all_used(3));
            op.run(&ctx)
                .map(|outputs| outputs.into_iter().map(|o| o.try_into().unwrap()).collect())
        };

        // A bias covering (1, 1, seq, total_seq) broadcasts over batch and heads.
        let bias = NdTensor::<f32, 4>::zeros([1, 1, 2, 2]);
        assert!(run_with_bias(&bias).is_ok());

        // Bias with incorrect `seq` length.
        let bias = NdTensor::<f32, 4>::zeros([1, 1, 1, 2]);
        assert_eq!(
            run_with_bias(&bias).err().unwrap(),
            OpError::incompatible_input_shapes(
                "attention_bias shape is incompatible with query/key shapes"
            )
        );

        // Bias with incorrect `total_seq` length.
        let bias = NdTensor::<f32, 4>::zeros([1, 1, 2, 1]);
        assert_eq!(
            run_with_bias(&bias).err().unwrap(),
            OpError::incompatible_input_shapes(
                "attention_bias shape is incompatible with query/key shapes"
            )
        );

        // Bias with batch/head dims that cannot broadcast to actual size.
        let bias = NdTensor::<f32, 4>::zeros([1, 3, 2, 2]);
        assert_eq!(
            run_with_bias(&bias).err().unwrap(),
            OpError::incompatible_input_shapes(
                "attention_bias shape is incompatible with query/key shapes"
            )
        );
    }

    #[test]
    fn test_multihead_attention_self_attention() {
        let op = MultiHeadAttention {
            mask_filter_value: -10000.0,
            num_heads: 1,
            scale: Some(1.0),
            unidirectional: false,
        };
        let query = Tensor::from_data(&[1, 2, 2], vec![1., 0., 0., 1.]);

        let result: Tensor = op.run_simple(query.view()).unwrap();
        let e = std::f32::consts::E;
        let expected = Tensor::from_data(
            &[1, 2, 2],
            vec![
                e / (e + 1.0),
                1.0 / (e + 1.0),
                1.0 / (e + 1.0),
                e / (e + 1.0),
            ],
        );
        expect_equal(&result, &expected).unwrap();
    }

    #[test]
    fn test_multihead_attention_packed_qkv() {
        let op = MultiHeadAttention {
            mask_filter_value: -10000.0,
            num_heads: 1,
            scale: Some(1.0),
            unidirectional: false,
        };
        let packed = Tensor::from_data(
            &[1, 2, 1, 3, 2],
            vec![1., 0., 1., 0., 1., 0., 0., 1., 0., 1., 0., 1.],
        );

        let result: Tensor = op.run_simple(packed.view()).unwrap();
        let e = std::f32::consts::E;
        let expected = Tensor::from_data(
            &[1, 2, 2],
            vec![
                e / (e + 1.0),
                1.0 / (e + 1.0),
                1.0 / (e + 1.0),
                e / (e + 1.0),
            ],
        );
        expect_equal(&result, &expected).unwrap();
    }

    #[test]
    fn test_multihead_attention_key_padding_mask() {
        let op = MultiHeadAttention {
            mask_filter_value: -10000.0,
            num_heads: 1,
            scale: Some(1.0),
            unidirectional: false,
        };
        let query = Tensor::from_data(&[1, 2, 2], vec![1., 0., 0., 1.]);
        // Key position 0 is masked out, so both queries attend only to
        // key/value position 1.
        let key_padding_mask = Tensor::from_data(&[1, 2], vec![0i32, 1]);
        let inputs = [
            Some(ValueView::from(query.view())),
            None,
            None,
            None,
            Some(ValueView::from(key_padding_mask.view())),
        ];
        let input_list = InputList::from_optional(&inputs);
        let pool = BufferPool::new();
        let ctx = OpRunContext::new(&pool, &input_list, OutputMask::all_used(1));

        let mut outputs = op.run(&ctx).unwrap();
        let result: Tensor = outputs.remove(0).try_into().unwrap();
        let expected = Tensor::from_data(&[1, 2, 2], vec![0., 1., 0., 1.]);
        expect_equal(&result, &expected).unwrap();
    }

    // Test scenarios where the key/value sequence is shorter than the query.
    // This happens in cross-attention where the encoder output is shorter than
    // the query.
    #[test]
    fn test_multihead_attention_kv_shorter_than_query() {
        #[derive(Debug)]
        struct Case {
            unidirectional: bool,
        }

        let cases = [
            // Without causal masking. This is normal for cross-attention.
            Case {
                unidirectional: false,
            },
            // With causal masking. This doesn't make sense for cross-attention,
            // but at least it shouldn't panic.
            Case {
                unidirectional: true,
            },
        ];

        cases.test_each(|case| {
            let op = MultiHeadAttention {
                mask_filter_value: -10000.0,
                num_heads: 1,
                scale: Some(1.0),
                unidirectional: case.unidirectional,
            };
            // Query sequence of length 3.
            let query = Tensor::from([[[1., 0.], [1., 0.], [1., 0.]]]);
            // Key/value sequences of length 2.
            let key = Tensor::from([[[1., 0.], [1., 0.]]]);
            let value = Tensor::from([[[5., 6.], [7., 8.]]]);

            let result: Tensor = op
                .run_simple((query.view(), key.view(), value.view()))
                .unwrap();

            assert_eq!(result.shape(), [1, 3, 2]);
            assert!(result.iter().all(|x| x.is_finite()));

            if case.unidirectional {
                // Query 0 attends only to key 0 (upper-left causal) -> value row 0.
                let expected = Tensor::from([[[5., 6.], [6., 7.], [6., 7.]]]);
                expect_equal(&result, &expected).unwrap();
            } else {
                // The keys are identical, so each query attends equally to both, and
                // every output row is the mean of the two value rows.
                let expected = Tensor::from([[[6., 7.], [6., 7.], [6., 7.]]]);
                expect_equal(&result, &expected).unwrap();
            }
        });
    }

    #[test]
    fn test_multihead_attention_attention_bias() {
        let op = MultiHeadAttention {
            mask_filter_value: -10000.0,
            num_heads: 1,
            scale: Some(1.0),
            unidirectional: false,
        };
        let query = Tensor::from_data(&[1, 2, 2], vec![1., 0., 0., 1.]);

        let run_with_bias = |bias: &Tensor| -> Tensor {
            let inputs = [
                Some(ValueView::from(query.view())),
                None, // key
                None, // value
                None, // bias
                None, // key_padding_mask
                Some(ValueView::from(bias.view())),
            ];
            let input_list = InputList::from_optional(&inputs);
            let pool = BufferPool::new();
            let ctx = OpRunContext::new(&pool, &input_list, OutputMask::all_used(1));
            let mut outputs = op.run(&ctx).unwrap();
            outputs.remove(0).try_into().unwrap()
        };

        // A full (1, 1, seq, total_seq) bias is added per (query, key) position.
        // The self-attention scores are the identity matrix; adding
        // [[0, 1], [1, 0]] makes both rows uniform, so each query attends
        // equally to both values.
        let bias = Tensor::from_data(&[1, 1, 2, 2], vec![0., 1., 1., 0.]);
        let result = run_with_bias(&bias);
        let expected = Tensor::from_data(&[1, 2, 2], vec![0.5, 0.5, 0.5, 0.5]);
        expect_equal(&result, &expected).unwrap();

        // A bias that broadcasts over the key dimension (last dim == 1) adds a
        // constant to each score row, which softmax leaves unchanged, so the
        // result matches plain self-attention.
        let bias = Tensor::from_data(&[1, 1, 2, 1], vec![3., -2.]);
        let result = run_with_bias(&bias);
        let e = std::f32::consts::E;
        let expected = Tensor::from_data(
            &[1, 2, 2],
            vec![
                e / (e + 1.0),
                1.0 / (e + 1.0),
                1.0 / (e + 1.0),
                e / (e + 1.0),
            ],
        );
        expect_equal(&result, &expected).unwrap();
    }

    #[test]
    fn test_multihead_attention_ort_cross_attention_head_size_8() {
        // Ported from ONNX Runtime's MultiHeadAttentionTest.CrossAttention_Batch1_HeadSize8
        // fixture in testdata/attention/attention_test_data.txt.
        let op = MultiHeadAttention {
            mask_filter_value: -10000.0,
            num_heads: 2,
            scale: None,
            unidirectional: false,
        };
        let query = Tensor::from_data(
            &[1, 2, 16],
            vec![
                0.747_146_1,
                -2.497_892_1,
                -0.11628322,
                1.330_386,
                0.82568336,
                0.076_855,
                2.475_62,
                2.611_355_8,
                1.552_781_6,
                -1.856_357_7,
                0.36962336,
                0.87219834,
                0.698_272_6,
                0.95257485,
                -0.77894646,
                1.462_184,
                1.295_347_3,
                2.140_513,
                1.098_952_2,
                1.391_645_3,
                -0.014_711_8,
                -1.401_485_4,
                -0.508_254_2,
                0.26134527,
                -0.70491123,
                0.63738143,
                2.137_081_4,
                0.05667466,
                -0.44220763,
                0.852_544_4,
                2.008_443_6,
                -1.234_130_4,
            ],
        );
        let key = Tensor::from_data(
            &[1, 3, 16],
            vec![
                1.704_554_1,
                0.07344571,
                0.18893155,
                -1.483_901_9,
                -0.861_553_2,
                0.10993601,
                -0.29869685,
                0.73800445,
                0.94670546,
                -1.367_125_4,
                -0.413_288_6,
                0.88237023,
                1.624_474_8,
                0.803_962_3,
                -1.382_069_6,
                1.625_463,
                -1.615_468_4,
                -0.562_131_3,
                -0.23501799,
                0.89255226,
                -1.959_879_9,
                0.851_928_8,
                -0.06520678,
                -1.328_497_6,
                2.074_576_4,
                -0.08192353,
                -2.032_605,
                0.581_909_5,
                2.225_354_2,
                -0.607_546_7,
                1.145_383_8,
                0.22928622,
                -0.11596665,
                -0.571_446_8,
                -0.23428933,
                -0.684_049_3,
                -1.468_754_5,
                1.327_638_9,
                0.28525546,
                -0.11347114,
                1.631_998_1,
                -1.449_674,
                -2.547_073_4,
                0.780_838_7,
                -0.191_090_9,
                0.595_089_2,
                0.58886564,
                0.813_808_8,
            ],
        );
        let value = Tensor::from_data(
            &[1, 3, 16],
            vec![
                0.20429733,
                -0.570_362_9,
                0.22116289,
                0.07601038,
                1.798_983_1,
                0.621_825_2,
                0.488_153_7,
                -1.592_843_9,
                0.33195397,
                0.34822315,
                0.543_155_8,
                1.064_681_2,
                1.345_005_5,
                -0.09528533,
                -1.304_590_6,
                -0.07034321,
                -1.348_775_6,
                1.588_681_5,
                -1.449_481,
                0.747_929_6,
                0.919_227_4,
                -0.568_110_5,
                0.59939134,
                -1.107_492_9,
                1.363_711_8,
                -0.896_730_7,
                -0.28341034,
                0.934_978_9,
                1.629_867,
                -0.83026254,
                -0.20963377,
                -2.142_843_2,
                -0.952_425_3,
                0.37379366,
                1.178_159_5,
                -0.55676895,
                0.74420613,
                0.58715403,
                -0.43127203,
                0.627_064_5,
                0.50881875,
                2.143_873_2,
                0.857_873,
                2.322_734_6,
                -0.04902139,
                -0.04061748,
                1.550_047_3,
                -0.25090796,
            ],
        );
        let bias = Tensor::from_data(
            &[48],
            vec![
                -0.381_243_4,
                0.02696526,
                -0.11914945,
                -0.43795273,
                -0.349_481_7,
                -0.19608477,
                0.19725692,
                0.39987487,
                0.04772711,
                -0.03419551,
                -0.30606642,
                0.426_562_3,
                -0.23178342,
                -0.13692456,
                -0.04889601,
                0.48739988,
                0.27079183,
                0.42074734,
                -0.40314156,
                -0.437_266_6,
                0.27376485,
                -0.38174152,
                -0.437_004_7,
                0.38040614,
                -0.40546918,
                0.06927037,
                0.16979086,
                0.41458064,
                0.07120579,
                -0.08055863,
                0.12095112,
                -0.279_886_6,
                -0.10567203,
                0.26791072,
                -0.08976898,
                0.31341976,
                0.06027532,
                0.14307594,
                0.31587386,
                0.16180152,
                0.347_852_3,
                0.00531715,
                -0.35168743,
                -0.11641458,
                0.39196932,
                0.44535065,
                0.43545735,
                0.15593112,
            ],
        );

        let result: Tensor = op
            .run_simple((query.view(), key.view(), value.view(), bias.view()))
            .unwrap();
        let expected = Tensor::from_data(
            &[1, 2, 16],
            vec![
                -0.61998826,
                0.38731366,
                0.38371456,
                0.17248757,
                1.266_091_1,
                0.610_973_3,
                0.38864893,
                -0.34083632,
                0.785_832_6,
                0.67860925,
                0.20943914,
                1.223_617_7,
                1.440_911_8,
                0.31527188,
                -0.155_269_8,
                -0.08799548,
                -0.25185302,
                0.10573119,
                0.01646931,
                0.40613887,
                1.613_156_9,
                0.597_761_6,
                0.709_799_2,
                -1.100_250_2,
                1.163_153_3,
                0.47766802,
                -0.03506046,
                1.338_268_8,
                1.362_422,
                0.06935713,
                0.582_797_1,
                -0.823_804_9,
            ],
        );
        expect_equal(&result, &expected).unwrap();

        let result: Tensor = op
            .run_simple((query.view(), key.view(), value.view()))
            .unwrap();
        let expected = Tensor::from_data(
            &[1, 2, 16],
            vec![
                -0.515_699_2,
                0.132_327_1,
                0.43551767,
                -0.12155488,
                1.211_653_2,
                0.45272583,
                0.08948315,
                -0.533_002_1,
                0.443_462_7,
                0.592_713_3,
                0.53993183,
                1.292_209_3,
                1.103_574_9,
                -0.14063509,
                -0.68309224,
                -0.261_370_9,
                -0.15928616,
                -0.139_848_4,
                0.07850466,
                0.10540886,
                1.547_932_9,
                0.43936923,
                0.40107274,
                -1.269_468_7,
                0.868_070_9,
                0.27874026,
                0.24483341,
                1.365_246_7,
                1.078_339_5,
                -0.42526853,
                0.03085684,
                -1.097_034_5,
            ],
        );
        expect_equal(&result, &expected).unwrap();
    }

    #[test]
    fn test_multihead_attention_in_place_kv_cache() {
        let batch = 1;
        let num_heads = 2;
        let head_size = 4;
        let hidden = num_heads * head_size;
        let past_seq = 3;
        let seq = 1;

        let mut rng = XorShiftRng::new(1234);
        let query = NdTensor::<f32, 3>::rand([batch, seq, hidden], &mut rng);
        let key = NdTensor::<f32, 3>::rand([batch, seq, hidden], &mut rng);
        let value = NdTensor::<f32, 3>::rand([batch, seq, hidden], &mut rng);
        let past_key = NdTensor::<f32, 4>::rand([batch, num_heads, past_seq, head_size], &mut rng);
        let past_value =
            NdTensor::<f32, 4>::rand([batch, num_heads, past_seq, head_size], &mut rng);

        let op = MultiHeadAttention {
            mask_filter_value: -10000.0,
            num_heads: num_heads as u32,
            scale: None,
            unidirectional: true,
        };

        // past_key and past_value occupy inputs 6 and 7.
        let inputs = [
            Some(ValueView::from(query.view())),
            Some(ValueView::from(key.view())),
            Some(ValueView::from(value.view())),
            None,
            None,
            None,
            Some(ValueView::from(past_key.view())),
            Some(ValueView::from(past_value.view())),
        ];

        check_in_place_kv_cache(&op, &inputs, 6, 7, Some(past_seq + seq));
    }

    #[test]
    fn test_group_query_attention_in_place_kv_cache() {
        let batch = 1;
        let num_heads = 2;
        let kv_num_heads = 1;
        let head_size = 8;
        let past_seq = 3;
        let seq = 1;
        let total = past_seq + seq;

        let mut rng = XorShiftRng::new(1234);
        let query = NdTensor::<f32, 3>::rand([batch, seq, num_heads * head_size], &mut rng);
        let key = NdTensor::<f32, 3>::rand([batch, seq, kv_num_heads * head_size], &mut rng);
        let value = NdTensor::<f32, 3>::rand([batch, seq, kv_num_heads * head_size], &mut rng);
        let past_key =
            NdTensor::<f32, 4>::rand([batch, kv_num_heads, past_seq, head_size], &mut rng);
        let past_value =
            NdTensor::<f32, 4>::rand([batch, kv_num_heads, past_seq, head_size], &mut rng);
        let seqlens_k = NdTensor::<i32, 1>::full([batch], total as i32 - 1);
        let total_seqlen = NdTensor::from_scalar(total as i32);

        let op = default_gqa(num_heads as u32, kv_num_heads as u32, None);

        // past_key and past_value occupy inputs 3 and 4.
        let inputs = [
            Some(ValueView::from(query.view())),
            Some(ValueView::from(key.view())),
            Some(ValueView::from(value.view())),
            Some(ValueView::from(past_key.view())),
            Some(ValueView::from(past_value.view())),
            Some(ValueView::from(seqlens_k.view())),
            Some(ValueView::from(total_seqlen.view())),
        ];

        check_in_place_kv_cache(&op, &inputs, 3, 4, Some(total));
    }
}
