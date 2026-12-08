#!/usr/bin/env python
"""
Export Cohere Transcribe 2 (Nano) to ONNX.

Produces two models:

 - `encoder.onnx`: log-mel features -> per-decoder-layer cross-attention
   keys/values and the encoder frame mask.
 - `decoder.onnx`: token IDs + self-attention KV cache + cross-attention
   keys/values -> logits and the updated KV cache.

The word-timestamp alignment heads are not exported.

Requires a version of `transformers` with the `cohere_asr_v2` model:

    pip install "transformers[torch] @ git+https://github.com/huggingface/transformers" onnx onnxscript

Usage:

    python export-cohere-transcribe.py CohereLabs/cohere-transcribe-2.0-nano cohere-transcribe
"""

import argparse
from pathlib import Path
import shutil

import torch
from torch.utils import _pytree as pytree
from torch import nn
from transformers import AutoModelForSpeechSeq2Seq
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
    apply_rotary_pos_emb,
    repeat_kv,
)
from huggingface_hub import snapshot_download


def additive_mask(keep: torch.Tensor) -> torch.Tensor:
    """Convert a boolean "keep" mask into an additive attention mask."""
    return torch.where(keep, 0.0, torch.finfo(torch.float32).min)


def attention(q, k, v, mask, scale):
    scores = torch.matmul(q, k.transpose(2, 3)) * scale + mask
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v)


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.model.encoder
        self.projector = model.model.multi_modal_projector
        self.decoder_layers = model.model.decoder.layers
        self.n_heads = model.config.decoder_config.num_attention_heads
        self.head_dim = model.config.decoder_config.head_dim

    def forward(self, input_features: torch.Tensor, attention_mask: torch.Tensor):
        """
        :param input_features: Normalized log-mel features, shape [batch, frames, mels]
        :param attention_mask: Mask of valid feature frames, shape [batch, frames]
        """
        enc = self.encoder
        hidden = enc.subsampler(input_features, attention_mask)
        n_frames = hidden.shape[1]

        position_ids = torch.arange(n_frames)[None]
        position_embeddings = enc.rotary_emb(hidden, position_ids)

        # Mask of valid encoder frames, shape [batch, enc_frames].
        frame_mask = enc._get_output_attention_mask(
            attention_mask, target_length=n_frames
        )
        conv_mask = frame_mask[:, None, None, :]
        attn_mask = additive_mask(conv_mask)

        for layer in enc.layers:
            hidden = layer(
                hidden,
                attention_mask=attn_mask,
                conv_mask=conv_mask,
                position_embeddings=position_embeddings,
            )
        hidden = enc.out_norm(hidden)
        hidden = self.projector(hidden)

        batch = hidden.shape[0]
        kv_shape = (batch, n_frames, self.n_heads, self.head_dim)
        outputs = [frame_mask.to(torch.int64)]
        for layer in self.decoder_layers:
            attn = layer.encoder_attn
            key = attn.k_norm(attn.k_proj(hidden).view(kv_shape)).transpose(1, 2)
            value = attn.v_proj(hidden).view(kv_shape).transpose(1, 2)
            outputs += [key, value]
        return tuple(outputs)


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.model.decoder
        self.proj_out = model.proj_out
        cfg = model.config.decoder_config
        self.head_dim = cfg.head_dim
        self.n_kv_groups = cfg.num_attention_heads // cfg.num_key_value_heads
        self.scale = cfg.head_dim**-0.5

    def forward(self, input_ids, encoder_attention_mask, kv: list[torch.Tensor]):
        """
        :param input_ids: Token IDs, shape [batch, seq]
        :param encoder_attention_mask: Mask of valid encoder frames, shape [batch, enc_frames]
        :param kv: For each layer: past self-attention key, past self-attention value,
            cross-attention key, cross-attention value.
        """
        dec = self.decoder
        batch, seq_len = input_ids.shape
        past_len = kv[0].shape[2]

        hidden = dec.embed_tokens(input_ids)
        position_ids = (torch.arange(seq_len) + past_len)[None]
        cos, sin = dec.rotary_emb(hidden, position_ids)

        # Causal mask, shape [1, 1, seq, past + seq].
        key_pos = torch.arange(past_len + seq_len)
        causal_mask = additive_mask(key_pos[None, :] <= position_ids[0][:, None])[
            None, None
        ]
        cross_mask = additive_mask(encoder_attention_mask.bool()[:, None, None, :])

        q_shape = (batch, seq_len, -1, self.head_dim)
        present = []
        for i, layer in enumerate(dec.layers):
            past_key, past_value, cross_key, cross_value = kv[i * 4 : i * 4 + 4]

            # Self-attention
            sa = layer.self_attn
            residual = hidden
            h = layer.input_layernorm(hidden)
            q = sa.q_norm(sa.q_proj(h).view(q_shape)).transpose(1, 2)
            k = sa.k_norm(sa.k_proj(h).view(q_shape)).transpose(1, 2)
            v = sa.v_proj(h).view(q_shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = torch.cat([past_key, k], dim=2)
            v = torch.cat([past_value, v], dim=2)
            present += [k, v]
            out = attention(
                q,
                repeat_kv(k, self.n_kv_groups),
                repeat_kv(v, self.n_kv_groups),
                causal_mask,
                self.scale,
            )
            out = out.transpose(1, 2).reshape(batch, seq_len, -1)
            hidden = residual + sa.o_proj(out)

            # Cross-attention
            ca = layer.encoder_attn
            residual = hidden
            h = layer.post_attention_layernorm(hidden)
            q = ca.q_norm(ca.q_proj(h).view(q_shape)).transpose(1, 2)
            out = attention(q, cross_key, cross_value, cross_mask, self.scale)
            out = out.transpose(1, 2).reshape(batch, seq_len, -1)
            hidden = residual + ca.o_proj(out)

            # MLP
            hidden = hidden + layer.mlp(layer.final_layernorm(hidden))

        hidden = dec.norm(hidden)
        logits = self.proj_out(hidden)
        return (logits, *present)


def export(module, args, input_names, output_names, dynamic_axes, path):
    # Build `dynamic_shapes` with the same structure as `args`, sharing one
    # `Dim` per axis name. The exporter infers the output dims.
    dims = {}

    def dim(name):
        if name not in dims:
            dims[name] = torch.export.Dim(name)
        return dims[name]

    leaves, tree_spec = pytree.tree_flatten(args)
    assert len(leaves) == len(input_names)
    dynamic_shapes = pytree.tree_unflatten(
        [
            {axis: dim(name) for axis, name in dynamic_axes.get(input_name, {}).items()}
            for input_name in input_names
        ],
        tree_spec,
    )

    torch.onnx.export(
        module,
        args,
        str(path),
        input_names=input_names,
        output_names=output_names,
        dynamic_shapes=dynamic_shapes,
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    print(f"Exported {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Hugging Face model ID or local directory")
    parser.add_argument(
        "output_dir", help="Directory to write ONNX models and tokenizer to"
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dir = Path(args.model)
    if not model_dir.is_dir():
        model_dir = Path(
            snapshot_download(
                args.model, allow_patterns=["*.json", "*.safetensors", "*.jinja"]
            )
        )

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    cfg = model.config

    n_layers = cfg.decoder_config.num_hidden_layers
    n_kv_heads = cfg.decoder_config.num_key_value_heads
    head_dim = cfg.decoder_config.head_dim

    with torch.no_grad():
        # Encoder
        n_frames = 401
        features = torch.randn(1, n_frames, cfg.encoder_config.num_mel_bins)
        feature_mask = torch.ones(1, n_frames, dtype=torch.int64)
        feature_mask[:, -1] = 0
        cross_kv_names = []
        for i in range(n_layers):
            cross_kv_names += [f"cross_attn.{i}.key", f"cross_attn.{i}.value"]
        enc_dynamic = {
            "input_features": {0: "batch", 1: "frames"},
            "attention_mask": {0: "batch", 1: "frames"},
        }
        encoder = Encoder(model)
        enc_outputs = encoder(features, feature_mask)
        export(
            encoder,
            (features, feature_mask),
            ["input_features", "attention_mask"],
            ["encoder_attention_mask", *cross_kv_names],
            enc_dynamic,
            out_dir / "encoder.onnx",
        )

        # Decoder
        enc_mask = enc_outputs[0]
        cross_kv = enc_outputs[1:]
        input_ids = torch.tensor([[13764, 7, 4, 5, 221, 62]])
        past_len = 3
        kv_inputs = []
        input_names = ["input_ids", "encoder_attention_mask"]
        output_names = ["logits"]
        dec_dynamic = {
            "input_ids": {0: "batch", 1: "seq"},
            "encoder_attention_mask": {0: "batch", 1: "enc_frames"},
        }
        for i in range(n_layers):
            kv_inputs += [
                torch.randn(1, n_kv_heads, past_len, head_dim),
                torch.randn(1, n_kv_heads, past_len, head_dim),
                cross_kv[2 * i],
                cross_kv[2 * i + 1],
            ]
            names = [
                f"past_key_values.{i}.key",
                f"past_key_values.{i}.value",
                f"cross_attn.{i}.key",
                f"cross_attn.{i}.value",
            ]
            input_names += names
            for name, axis in zip(names, ["past_seq"] * 2 + ["enc_frames"] * 2):
                dec_dynamic[name] = {0: "batch", 2: axis}
            output_names += [f"present.{i}.key", f"present.{i}.value"]
        export(
            Decoder(model),
            (input_ids, enc_mask, kv_inputs),
            input_names,
            output_names,
            dec_dynamic,
            out_dir / "decoder.onnx",
        )

    for name in ["tokenizer.json", "config.json", "processor_config.json"]:
        shutil.copy(model_dir / name, out_dir / name)


if __name__ == "__main__":
    main()
