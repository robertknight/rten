//! Attention operators.

use rten_gpu::Tensor as GpuTensor;
use rten_gpu_ops::{BinaryOp, OpEncoder, UnaryOp};
use rten_tensor::TensorView;
use rten_tensor::prelude::*;

use super::operators::{EncodeFn, OpBuilder, Result, TensorInput, unsupported};
use crate::accel::RunOpError;
use crate::ops;
use crate::value::{DataType, ValueType};

/// Queries, keys and values with shape `[batch, heads, seq, head_size]`.
///
/// Queries can have more heads than the keys and values. In that case groups of consecutive heads
/// use the same keys and values.
struct AttentionInputs {
    query: GpuTensor,
    key: GpuTensor,
    value: GpuTensor,
}

impl AttentionInputs {
    /// Add the keys and values from previous steps before the current ones.
    fn append_to_past(
        &mut self,
        past: [Option<&GpuTensor>; 2],
        encoder: &mut OpEncoder,
    ) -> Result<()> {
        match past {
            [Some(past_key), Some(past_value)] => {
                self.key = encoder.concat(&[past_key.clone(), self.key.clone()], 2)?;
                self.value = encoder.concat(&[past_value.clone(), self.value.clone()], 2)?;
                Ok(())
            }
            [None, None] => Ok(()),
            _ => unsupported("past key and value must both be present or both absent"),
        }
    }

    /// Return the shape of the attention scores, or an error if the inputs' shapes don't match.
    fn scores_shape(&self) -> Result<[usize; 4]> {
        let (&[batch, heads, seq, size], &[_, kv_heads, kv_seq, key_size], &[.., value_size]) =
            (self.query.shape(), self.key.shape(), self.value.shape())
        else {
            return unsupported("inputs are not 4D");
        };
        if self.key.shape() != [batch, kv_heads, kv_seq, size]
            || self.value.shape() != [batch, kv_heads, kv_seq, value_size]
            || key_size != size
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
        {
            return unsupported("shapes of query, key and value don't match");
        }
        Ok([batch, heads, seq, kv_seq])
    }

    /// Return the number of heads in the keys, and the number of query heads which use each one, if
    /// this is more than one.
    fn groups(&self) -> Option<[usize; 2]> {
        let (heads, kv_heads) = (self.query.shape()[1], self.key.shape()[1]);
        (heads != kv_heads).then_some([kv_heads, heads / kv_heads])
    }

    /// Split the heads of a query or mask into groups which use the same keys and values.
    fn split_groups(&self, x: &GpuTensor) -> Result<GpuTensor> {
        match self.groups() {
            Some(groups) => Ok(x.split_dim(1, &groups)?),
            None => Ok(x.clone()),
        }
    }

    /// Reshape keys or values so that they are broadcast to each group from
    /// [`split_groups`](Self::split_groups).
    fn expand_groups(&self, x: &GpuTensor) -> Result<GpuTensor> {
        match self.groups() {
            Some(_) => Ok(x.unsqueeze(2)?),
            None => Ok(x.clone()),
        }
    }

    /// Compute `query @ key^T * scale`.
    ///
    /// `scale` depends on the size of the heads by default. If `softcap` is not zero, it limits the
    /// magnitude of the scores.
    fn scores(
        &self,
        scale: Option<f32>,
        softcap: f32,
        encoder: &mut OpEncoder,
    ) -> Result<GpuTensor> {
        self.scores_shape()?;
        let scale = scale.unwrap_or_else(|| 1. / (self.query.shape()[3] as f32).sqrt());
        let query = self.split_groups(&self.query)?;
        let key = self.expand_groups(&self.key.permute(&[0, 1, 3, 2])?)?;
        if softcap > 0. {
            let scores = encoder.matmul(&query, &key, scale / softcap)?;
            let scores = encoder.unary_overwrite(UnaryOp::Tanh, &scores)?;
            let softcap = encoder.tensor(&[softcap], &[])?;
            Ok(encoder.binary(BinaryOp::Mul, &scores, &softcap)?)
        } else {
            Ok(encoder.matmul(&query, &key, scale)?)
        }
    }

    /// Compute `softmax(scores + mask) @ value`.
    ///
    /// This can overwrite `scores`, which must have the shape returned by [`scores`](Self::scores).
    /// The mask is broadcast to [`scores_shape`](Self::scores_shape). The result has shape
    /// `[batch, heads, seq, head_size]`.
    fn weighted_values(
        &self,
        scores: &GpuTensor,
        mask: Option<&GpuTensor>,
        encoder: &mut OpEncoder,
    ) -> Result<GpuTensor> {
        let scores_shape @ [batch, heads, seq, _] = self.scores_shape()?;
        let mask = mask
            .map(|mask| self.split_groups(&mask.broadcast(&scores_shape)?))
            .transpose()?;
        let weights = encoder.softmax_overwrite(scores, mask.as_ref(), true)?;
        let result = encoder.matmul_overwrite(&weights, &self.expand_groups(&self.value)?, 1.)?;
        let value_size = self.value.shape()[3];
        Ok(encoder.reshape(&result, &[batch, heads, seq, value_size])?)
    }
}

/// Return the number of steps in the keys and values from previous steps.
fn past_len([past_key, _]: [Option<&GpuTensor>; 2]) -> Result<usize> {
    match past_key.map(|key| key.shape()) {
        Some(&[_, _, past_len, _]) => Ok(past_len),
        Some(_) => unsupported("past key is not 4D"),
        None => Ok(0),
    }
}

/// Convert a tensor with shape `[batch, seq, heads * head_size]` to
/// `[batch, heads, seq, head_size]`.
fn split_heads(x: &GpuTensor, heads: usize) -> Result<GpuTensor> {
    let &[_, _, hidden_size] = x.shape() else {
        return unsupported("input is not 3D");
    };
    if heads == 0 || !hidden_size.is_multiple_of(heads) {
        return unsupported("hidden size is not a multiple of the number of heads");
    }
    Ok(x.split_dim(2, &[heads, hidden_size / heads])?
        .permute(&[0, 2, 1, 3])?)
}

/// Convert a tensor with shape `[batch, heads, seq, head_size]` to
/// `[batch, seq, heads * head_size]`.
fn merge_heads(x: &GpuTensor, encoder: &mut OpEncoder) -> Result<GpuTensor> {
    let &[batch, heads, seq, size] = x.shape() else {
        return unsupported("input is not 4D");
    };
    Ok(encoder.reshape(&x.permute(&[0, 2, 1, 3])?, &[batch, seq, heads * size])?)
}

/// Create a mask for a `[seq, kv_seq]` matrix of scores, which is negative infinity on or above a
/// diagonal, or on or below it if `upper` is false, and zero elsewhere.
///
/// See [`OpEncoder::triangle`] for the meaning of `diagonal`. Returns `None` if the mask would only
/// contain zeros.
fn diagonal_mask(
    [seq, kv_seq]: [usize; 2],
    diagonal: isize,
    upper: bool,
    encoder: &mut OpEncoder,
) -> Result<Option<GpuTensor>> {
    let is_empty = if upper {
        diagonal >= kv_seq as isize
    } else {
        diagonal <= -(seq as isize)
    };
    if is_empty {
        return Ok(None);
    }
    let diagonal =
        i32::try_from(diagonal).map_err(|_| RunOpError::unsupported("sequence is too long"))?;
    let mask = encoder.fill_triangle([seq, kv_seq], diagonal, upper, f32::NEG_INFINITY)?;
    Ok(Some(mask))
}

/// Add masks which can be broadcast together.
fn add_masks(
    masks: impl IntoIterator<Item = Option<GpuTensor>>,
    encoder: &mut OpEncoder,
) -> Result<Option<GpuTensor>> {
    let mut masks = masks.into_iter().flatten();
    let Some(first) = masks.next() else {
        return Ok(None);
    };
    let sum = masks.try_fold(first, |sum, mask| {
        encoder.binary(BinaryOp::Add, &sum, &mask)
    })?;
    Ok(Some(sum))
}

fn check_outputs(node: &OpBuilder) -> Result<()> {
    if node.outputs.len() > 3 {
        return unsupported("output for attention scores is not supported");
    }
    Ok(())
}

/// Return the key and value inputs of an operator whose first input can contain these instead.
#[cfg(feature = "contrib")]
fn optional_key_value(node: &mut OpBuilder) -> Result<Option<[TensorInput; 2]>> {
    if node.has_input(1) {
        Ok(Some([node.float(1)?, node.float(2)?]))
    } else {
        Ok(None)
    }
}

pub fn attention(op: &ops::Attention, node: &mut OpBuilder) -> Result<EncodeFn> {
    check_outputs(node)?;
    let (query, key, value) = (node.float(0)?, node.float(1)?, node.float(2)?);
    let mask_is_bool = node.has_input(3) && node.dtype(3)? == ValueType::Tensor(DataType::Int32);
    let mask = if mask_is_bool {
        Some(node.tensor(3, DataType::Int32)?)
    } else {
        node.optional_float(3)?
    };
    let past = [node.optional_float(4)?, node.optional_float(5)?];
    let key_lengths = node.optional_int(6)?;
    if key_lengths.is_some() && past.iter().any(|past| past.is_some()) {
        return unsupported("sequence lengths can't be combined with a past key and value");
    }
    let &ops::Attention {
        is_causal,
        kv_num_heads,
        q_num_heads,
        scale,
        softcap,
    } = op;

    Ok(Box::new(move |inputs, encoder| {
        let [query, key, value] = [query, key, value].map(|input| inputs.tensor(input).clone());
        let is_3d = query.ndim() == 3;
        let mut attention = if is_3d {
            let (Some(q_heads), Some(kv_heads)) = (q_num_heads, kv_num_heads) else {
                return unsupported("number of heads is missing");
            };
            AttentionInputs {
                query: split_heads(&query, q_heads as usize)?,
                key: split_heads(&key, kv_heads as usize)?,
                value: split_heads(&value, kv_heads as usize)?,
            }
        } else {
            AttentionInputs { query, key, value }
        };
        let past = past.map(|input| input.map(|input| inputs.tensor(input)));
        let past_len = past_len(past)?;
        attention.append_to_past(past, encoder)?;
        let [batch, _, seq, kv_seq] = attention.scores_shape()?;

        let mask = mask.map(|mask| inputs.tensor(mask).clone());
        let mask = match mask {
            Some(mask) if mask_is_bool => {
                let zero = encoder.tensor(&[0f32], &[])?;
                let masked = encoder.tensor(&[f32::NEG_INFINITY], &[])?;
                Some(encoder.select(&mask, &zero, &masked)?)
            }
            mask => mask,
        };
        let position_mask = match &key_lengths {
            Some(lengths) => {
                let lengths = inputs.sizes(lengths)?;
                if lengths.len() != batch || lengths.iter().any(|len| *len > kv_seq) {
                    return unsupported("invalid sequence lengths");
                }
                // For causal attention, the last query is for the last key which isn't padding.
                let rows = if is_causal { seq } else { 1 };
                let mut data = Vec::with_capacity(batch * rows * kv_seq);
                for len in lengths {
                    for row in 1..=rows {
                        let visible = (len + row).saturating_sub(rows);
                        data.extend(
                            (0..kv_seq).map(
                                |col| {
                                    if col < visible { 0. } else { f32::NEG_INFINITY }
                                },
                            ),
                        );
                    }
                }
                Some(encoder.tensor(&data, &[batch, 1, rows, kv_seq])?)
            }
            None if is_causal => {
                diagonal_mask([seq, kv_seq], past_len as isize + 1, true, encoder)?
            }
            None => None,
        };
        let mask = add_masks([mask, position_mask], encoder)?;

        let scores = attention.scores(scale, softcap, encoder)?;
        let result = attention.weighted_values(&scores, mask.as_ref(), encoder)?;
        let result = if is_3d {
            merge_heads(&result, encoder)?
        } else {
            result
        };
        Ok(vec![result, attention.key, attention.value])
    }))
}

#[cfg(feature = "contrib")]
pub fn multi_head_attention(
    op: &ops::MultiHeadAttention,
    node: &mut OpBuilder,
) -> Result<EncodeFn> {
    check_outputs(node)?;
    if node.has_input(8) || node.has_input(9) {
        return unsupported("past sequence length and cache indirection are not supported");
    }
    let query = node.float(0)?;
    let key_value = optional_key_value(node)?;
    let bias = node.optional_float(3)?;
    let has_padding_mask = node.has_input(4);
    let padding_mask = has_padding_mask
        .then(|| node.tensor(4, DataType::Int32))
        .transpose()?;
    let score_bias = node.optional_float(5)?;
    let past = [node.optional_float(6)?, node.optional_float(7)?];
    let &ops::MultiHeadAttention {
        mask_filter_value,
        num_heads,
        scale,
        unidirectional,
    } = op;
    let heads = num_heads as usize;

    Ok(Box::new(move |inputs, encoder| {
        let query = inputs.tensor(query);
        let mut attention = if let &[_, _, packed_heads, 3, _] = query.shape() {
            // The input contains a query, key and value for each head.
            if packed_heads != heads || key_value.is_some() || bias.is_some() {
                return unsupported("invalid inputs for packed query, key and value");
            }
            let part = |index| -> Result<GpuTensor> {
                Ok(query
                    .slice(3, index, index + 1)?
                    .squeeze(3)?
                    .permute(&[0, 2, 1, 3])?)
            };
            AttentionInputs {
                query: part(0)?,
                key: part(1)?,
                value: part(2)?,
            }
        } else {
            let [key, value] = match key_value {
                Some(key_value) => key_value.map(|input| inputs.tensor(input)),
                None => [query, query],
            };
            let mut parts = [query, key, value].map(|x| x.clone());
            if let Some(bias) = bias {
                // The bias contains a vector for each input.
                let bias = inputs.tensor(bias);
                let mut start = 0;
                for x in &mut parts {
                    let end = start + x.shape().last().copied().unwrap_or(0);
                    *x = encoder.binary(BinaryOp::Add, x, &bias.slice(0, start, end)?)?;
                    start = end;
                }
                if bias.shape() != [start] {
                    return unsupported("bias has the wrong shape");
                }
            }
            let [query, key, value] = &parts;
            AttentionInputs {
                query: split_heads(query, heads)?,
                key: split_heads(key, heads)?,
                value: split_heads(value, heads)?,
            }
        };
        let past = past.map(|input| input.map(|input| inputs.tensor(input)));
        let past_len = past_len(past)?;
        attention.append_to_past(past, encoder)?;
        let [batch, _, _, kv_seq] = attention.scores_shape()?;

        let padding_mask = match padding_mask.map(|mask| inputs.tensor(mask)) {
            Some(mask) if mask.shape() != [batch, kv_seq] => {
                return unsupported("padding mask has unsupported shape");
            }
            Some(mask) => Some(mask.split_dim(0, &[batch, 1, 1])?),
            None => None,
        };
        let mut mask = score_bias.map(|bias| inputs.tensor(bias));
        let mut scores = attention.scores(scale, 0., encoder)?;
        let is_causal = unidirectional && kv_seq > past_len + 1;
        if is_causal || padding_mask.is_some() {
            // Masked scores are replaced by a value which can be finite, so this isn't the same as
            // adding a mask.
            if let Some(bias) = mask.take() {
                let bias = bias.broadcast(scores.shape())?;
                scores = encoder.binary(BinaryOp::Add, &scores, &bias)?;
            }
            if is_causal {
                let last_visible = i32::try_from(past_len)
                    .map_err(|_| RunOpError::unsupported("sequence is too long"))?;
                scores = encoder.triangle(&scores, last_visible, false, mask_filter_value)?;
            }
            if let Some(is_visible) = padding_mask {
                let filter = encoder.tensor(&[mask_filter_value], &[])?;
                scores = encoder.select(&is_visible, &scores, &filter)?;
            }
        }
        let result = attention.weighted_values(&scores, mask, encoder)?;
        let result = merge_heads(&result, encoder)?;
        Ok(vec![result, attention.key, attention.value])
    }))
}

#[cfg(feature = "contrib")]
pub fn group_query_attention(
    op: &ops::GroupQueryAttention,
    node: &mut OpBuilder,
) -> Result<EncodeFn> {
    check_outputs(node)?;
    if node.has_input(11) || op.smooth_softmax {
        return unsupported("head sink and smooth softmax are not supported");
    }
    let query = node.float(0)?;
    let key_value = optional_key_value(node)?;
    let past = [node.optional_float(3)?, node.optional_float(4)?];
    let (last_positions, total_len) = (node.int(5)?, node.int(6)?);
    let rotary = if op.do_rotary {
        let caches = [node.float(7)?, node.float(8)?];
        Some((caches, node.optional_int(9)?, op.rotary_interleaved))
    } else {
        None
    };
    let score_bias = node.optional_float(10)?;
    let (heads, kv_heads) = (op.num_heads as usize, op.kv_num_heads as usize);
    let (scale, softcap, window) = (op.scale, op.softcap, op.local_window_size);

    Ok(Box::new(move |inputs, encoder| {
        let query = inputs.tensor(query);
        let mut attention = match key_value {
            Some(key_value) => {
                let [key, value] = key_value.map(|input| inputs.tensor(input));
                AttentionInputs {
                    query: split_heads(query, heads)?,
                    key: split_heads(key, kv_heads)?,
                    value: split_heads(value, kv_heads)?,
                }
            }
            None => {
                let packed = split_heads(query, heads + 2 * kv_heads)?;
                let key_start = heads;
                let value_start = key_start + kv_heads;
                AttentionInputs {
                    query: packed.slice(1, 0, key_start)?,
                    key: packed.slice(1, key_start, value_start)?,
                    value: packed.slice(1, value_start, value_start + kv_heads)?,
                }
            }
        };
        let [batch, _, seq, new_len] = attention.scores_shape()?;
        if seq != new_len || attention.value.shape() != attention.key.shape() {
            return unsupported("query, key and value have different lengths");
        }

        let past = past.map(|input| input.map(|input| inputs.tensor(input)));
        let past_len = past_len(past)?;
        let kv_seq = past_len + seq;

        // Sequences of different lengths have padding between the past and new tokens.
        let is_append = |last: &i32| usize::try_from(*last).is_ok_and(|last| last + 1 == kv_seq);
        let last_positions = inputs.int_vec(&last_positions)?;
        let total_len = inputs.sizes(&total_len)?;
        if last_positions.len() != batch
            || !last_positions.iter().all(is_append)
            || total_len != [kv_seq]
        {
            return unsupported("padded sequences are not supported");
        }

        if let Some((caches, position_ids, interleaved)) = &rotary {
            let caches = caches.map(|cache| inputs.tensor(cache));
            let [cos, sin] = match position_ids {
                Some(ids) => gather_positions(caches, &inputs.int(ids)?, encoder)?,
                None => slice_positions(caches, past_len, seq)?,
            };
            for x in [&mut attention.query, &mut attention.key] {
                *x = encoder
                    .rotary_embedding(&x.permute(&[0, 2, 1, 3])?, &cos, &sin, *interleaved)?
                    .permute(&[0, 2, 1, 3])?;
            }
        }
        attention.append_to_past(past, encoder)?;

        let score_bias = match score_bias.map(|bias| inputs.tensor(bias)) {
            // The bias can be larger than the scores.
            Some(bias) if bias.ndim() == 4 => Some(bias.slice(2, 0, seq)?.slice(3, 0, kv_seq)?),
            Some(_) => return unsupported("attention bias is not 4D"),
            None => None,
        };
        let past_len = past_len as isize;
        let causal_mask = diagonal_mask([seq, kv_seq], past_len + 1, true, encoder)?;
        let window_mask = match window {
            Some(window) => {
                diagonal_mask([seq, kv_seq], past_len - window as isize, false, encoder)?
            }
            None => None,
        };
        let mask = add_masks([score_bias, causal_mask, window_mask], encoder)?;

        let scores = attention.scores(scale, softcap, encoder)?;
        let result = attention.weighted_values(&scores, mask.as_ref(), encoder)?;
        let result = merge_heads(&result, encoder)?;
        Ok(vec![result, attention.key, attention.value])
    }))
}

/// Select the entry for each position from the cosines and sines for all positions.
///
/// `ids` has shape `[batch, seq]`. The batch size can be one if all sequences have the same
/// positions.
fn gather_positions(
    [cos, sin]: [&GpuTensor; 2],
    ids: &TensorView<i32>,
    encoder: &mut OpEncoder,
) -> Result<[GpuTensor; 2]> {
    if ids.ndim() != 2 {
        return unsupported("position IDs are not 2D");
    }
    let (ids, shape) = (ids.to_vec(), ids.shape());
    Ok([
        encoder.gather(cos, 0, &ids, shape)?,
        encoder.gather(sin, 0, &ids, shape)?,
    ])
}

/// Select the entries for `seq` positions starting at `start`, from the cosines and sines for all
/// positions.
#[cfg(feature = "contrib")]
fn slice_positions(
    [cos, sin]: [&GpuTensor; 2],
    start: usize,
    seq: usize,
) -> Result<[GpuTensor; 2]> {
    let slice = |x: &GpuTensor| x.slice(0, start, start + seq)?.unsqueeze(0);
    Ok([slice(cos)?, slice(sin)?])
}

/// Apply rotary embeddings to a tensor with shape `[batch, seq, heads * size]` or
/// `[batch, heads, seq, size]`.
///
/// `heads` is only used for the first of these. `dim` is the number of elements in each head to
/// rotate, or zero to rotate all of them.
fn encode_rotary_embedding(
    x: &GpuTensor,
    [cos, sin]: [&GpuTensor; 2],
    heads: usize,
    dim: usize,
    interleaved: bool,
    encoder: &mut OpEncoder,
) -> Result<GpuTensor> {
    let is_3d = x.ndim() == 3;
    let split = if is_3d {
        split_heads(x, heads)?
    } else {
        x.clone()
    };
    let &[_, _, _, size] = split.shape() else {
        return unsupported("input is not 3D or 4D");
    };
    let dim = if dim == 0 { size } else { dim };
    if [cos, sin]
        .iter()
        .any(|cache| cache.shape().last().is_none_or(|half| half * 2 != dim))
    {
        return unsupported("size of the cache doesn't match the input");
    }
    let result = encoder.rotary_embedding(&split.permute(&[0, 2, 1, 3])?, cos, sin, interleaved)?;
    if is_3d {
        Ok(encoder.reshape(&result, x.shape())?)
    } else {
        Ok(result.permute(&[0, 2, 1, 3])?)
    }
}

pub fn rotary_embedding(op: &ops::RotaryEmbedding, node: &mut OpBuilder) -> Result<EncodeFn> {
    let x = node.float(0)?;
    let caches: [TensorInput; 2] = [node.float(1)?, node.float(2)?];
    let position_ids = node.optional_int(3)?;
    let &ops::RotaryEmbedding {
        interleaved,
        num_heads,
        rotary_embedding_dim: dim,
    } = op;
    Ok(Box::new(move |inputs, encoder| {
        let mut caches = caches.map(|cache| inputs.tensor(cache).clone());
        if let Some(position_ids) = &position_ids {
            caches = gather_positions(caches.each_ref(), &inputs.int(position_ids)?, encoder)?;
        }
        let (x, caches) = (inputs.tensor(x), caches.each_ref());
        let result = encode_rotary_embedding(x, caches, num_heads, dim, interleaved, encoder)?;
        Ok(vec![result])
    }))
}

#[cfg(feature = "contrib")]
pub fn rotary_embedding_microsoft(
    op: &ops::RotaryEmbeddingMicrosoft,
    node: &mut OpBuilder,
) -> Result<EncodeFn> {
    let (x, position_ids) = (node.float(0)?, node.int(1)?);
    let caches: [TensorInput; 2] = [node.float(2)?, node.float(3)?];
    let &ops::RotaryEmbeddingMicrosoft {
        interleaved,
        num_heads,
        rotary_embedding_dim: dim,
    } = op;
    Ok(Box::new(move |inputs, encoder| {
        let x = inputs.tensor(x);
        let (seq, hidden_size) = match x.shape() {
            &[_, seq, hidden_size] | &[_, _, seq, hidden_size] => (seq, hidden_size),
            _ => return unsupported("input is not 3D or 4D"),
        };

        // The positions can be specified by the first one.
        let ids = inputs.int(&position_ids)?;
        let caches = caches.map(|cache| inputs.tensor(cache));
        let [cos, sin] = match ids.item() {
            Some(start) if ids.ndim() < 2 => {
                let start = usize::try_from(*start)
                    .map_err(|_| RunOpError::unsupported("position is negative"))?;
                slice_positions(caches, start, seq)?
            }
            _ => gather_positions(caches, &ids, encoder)?,
        };

        let heads = match num_heads.unwrap_or(0) {
            // Whole heads are rotated, so the size of the cache determines the size of a head.
            0 if dim == 0 => hidden_size / (cos.shape()[2] * 2).max(1),
            heads => heads,
        };
        let result = encode_rotary_embedding(x, [&cos, &sin], heads, dim, interleaved, encoder)?;
        Ok(vec![result])
    }))
}
