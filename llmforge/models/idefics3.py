"""Idefics3 vision-language model (SmolVLM family).

A SigLIP-style vision encoder, a pixel-shuffle connector and a
Llama-style text decoder, matching the checkpoint layout
(``model.vision_model.*``, ``model.connector.*``,
``model.text_model.*``, ``lm_head.weight``) so resident loading,
quantize-during-load and dense layer streaming all see the same
parameter names the checkpoint ships. The vision tower is part of
the model: it is never dropped to run text-only.

Config and processor shapes follow the published checkpoint
config; the implementation here is ours, reusing llmforge's Llama
blocks for the text side.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import llama
from .base import BaseModelArgs
from .cache import KVCache


@dataclass
class VisionArgs(BaseModelArgs):
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_channels: int = 3
    image_size: int = 512
    patch_size: int = 16
    layer_norm_eps: float = 1e-6
    hidden_act: str = "gelu_pytorch_tanh"


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "idefics3"
    text_config: Optional[dict] = None
    vision_config: Optional[dict] = None
    image_token_id: int = 49190
    scale_factor: int = 4
    tie_word_embeddings: bool = False


class VisionEmbeddings(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.patch_size = args.patch_size
        self.num_patches_per_side = args.image_size // args.patch_size
        self.patch_embedding = nn.Conv2d(
            args.num_channels, args.hidden_size,
            kernel_size=args.patch_size, stride=args.patch_size,
        )
        self.position_embedding = nn.Embedding(
            self.num_patches_per_side**2, args.hidden_size
        )

    def forward(self, pixel_values, patch_attention_mask):
        # pixel_values: [tiles, C, H, W]; mask: [tiles, patches_h, patches_w]
        embeds = self.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        batch, patches_h, patches_w = patch_attention_mask.shape
        side = self.num_patches_per_side
        # Valid (unpadded) patch counts per tile. Position ids map
        # each patch's fractional coordinate in the valid region
        # onto the square grid the position table was trained on,
        # so a 512x256 tile still lands on sensible positions.
        valid_h = patch_attention_mask[:, :, 0].sum(dim=1).clamp(min=1)
        valid_w = patch_attention_mask[:, 0, :].sum(dim=1).clamp(min=1)
        rows = (
            torch.arange(patches_h, device=pixel_values.device, dtype=torch.float32)
            [None, :] / valid_h[:, None].float()
        )
        cols = (
            torch.arange(patches_w, device=pixel_values.device, dtype=torch.float32)
            [None, :] / valid_w[:, None].float()
        )
        row_ids = (rows.clamp(max=1.0 - 1e-6) * side).long()
        col_ids = (cols.clamp(max=1.0 - 1e-6) * side).long()
        position_ids = (
            row_ids[:, :, None] * side + col_ids[:, None, :]
        ).reshape(batch, -1)
        position_ids = torch.where(
            patch_attention_mask.reshape(batch, -1),
            position_ids,
            torch.zeros_like(position_ids),
        )
        return embeds + self.position_embedding(position_ids)


class VisionAttention(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.num_heads = args.num_attention_heads
        self.head_dim = args.hidden_size // args.num_attention_heads
        self.scale = self.head_dim**-0.5
        self.k_proj = nn.Linear(args.hidden_size, args.hidden_size)
        self.v_proj = nn.Linear(args.hidden_size, args.hidden_size)
        self.q_proj = nn.Linear(args.hidden_size, args.hidden_size)
        self.out_proj = nn.Linear(args.hidden_size, args.hidden_size)

    def forward(self, x, patch_attention_mask):
        batch, seq, dim = x.shape
        shape = (batch, seq, self.num_heads, self.head_dim)
        q = self.q_proj(x).view(shape).transpose(1, 2)
        k = self.k_proj(x).view(shape).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        # Bidirectional attention; padded patches are masked as keys.
        attn_mask = None
        if patch_attention_mask is not None and not bool(
            patch_attention_mask.all()
        ):
            attn_mask = torch.zeros(
                batch, 1, 1, seq, dtype=x.dtype, device=x.device
            )
            attn_mask = attn_mask.masked_fill(
                ~patch_attention_mask.view(batch, 1, 1, seq),
                torch.finfo(x.dtype).min,
            )
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, scale=self.scale
        )
        return self.out_proj(out.transpose(1, 2).reshape(batch, seq, dim))


class VisionMLP(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.fc1 = nn.Linear(args.hidden_size, args.intermediate_size)
        self.fc2 = nn.Linear(args.intermediate_size, args.hidden_size)
        if args.hidden_act not in ("gelu_pytorch_tanh", "gelu"):
            raise ValueError(
                f"idefics3 vision hidden_act {args.hidden_act!r} is not "
                "supported; expected gelu_pytorch_tanh."
            )

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class VisionEncoderLayer(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.self_attn = VisionAttention(args)
        self.layer_norm1 = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.mlp = VisionMLP(args)
        self.layer_norm2 = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)

    def forward(self, x, patch_attention_mask):
        x = x + self.self_attn(self.layer_norm1(x), patch_attention_mask)
        x = x + self.mlp(self.layer_norm2(x))
        return x


class VisionEncoder(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.layers = nn.ModuleList(
            [VisionEncoderLayer(args) for _ in range(args.num_hidden_layers)]
        )

    def forward(self, x, patch_attention_mask):
        for layer in self.layers:
            x = layer(x, patch_attention_mask)
        return x


class VisionModel(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.args = args
        self.embeddings = VisionEmbeddings(args)
        self.encoder = VisionEncoder(args)
        self.post_layernorm = nn.LayerNorm(
            args.hidden_size, eps=args.layer_norm_eps
        )

    def forward(self, pixel_values, patch_attention_mask):
        hidden = self.embeddings(pixel_values, patch_attention_mask)
        flat_mask = patch_attention_mask.reshape(pixel_values.shape[0], -1)
        hidden = self.encoder(hidden, flat_mask)
        return self.post_layernorm(hidden)


class _Projection(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.proj = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x):
        return self.proj(x)


class Connector(nn.Module):
    """Pixel-shuffle the patch grid, then project to text hidden size.

    A 32x32 grid of 768-wide patches with scale factor 4 becomes an
    8x8 grid of 12288-wide vectors, projected to the text width:
    64 image tokens per tile.
    """

    def __init__(self, vision_hidden, text_hidden, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor
        self.modality_projection = _Projection(
            vision_hidden * scale_factor**2, text_hidden
        )

    def forward(self, hidden):
        batch, seq, dim = hidden.shape
        side = int(seq**0.5)
        if side * side != seq or side % self.scale_factor:
            raise ValueError(
                f"idefics3 connector needs a square patch grid divisible "
                f"by scale_factor={self.scale_factor}; got {seq} patches."
            )
        s = self.scale_factor
        x = hidden.view(batch, side // s, s, side // s, s, dim)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(
            batch, (side // s) ** 2, dim * s * s
        )
        return self.modality_projection(x)


class _Inner(nn.Module):
    """Mirrors the checkpoint's ``model.`` prefix."""

    def __init__(self, args: ModelArgs, text_args, vision_args):
        super().__init__()
        self.vision_model = VisionModel(vision_args)
        self.connector = Connector(
            vision_args.hidden_size, text_args.hidden_size, args.scale_factor
        )
        self.text_model = llama.LlamaModel(text_args)


class Model(nn.Module):
    supports_vision = True
    supports_input_embeddings = True

    def __init__(self, args: ModelArgs):
        super().__init__()
        if not args.text_config or not args.vision_config:
            raise ValueError(
                "idefics3 config needs text_config and vision_config; "
                "a text-only idefics3 checkpoint is not a thing we "
                "half-load."
            )
        self.args = args
        self.model_type = args.model_type
        self.image_token_id = args.image_token_id
        text_config = dict(args.text_config)
        text_config.setdefault("model_type", "llama")
        self.text_args = llama.ModelArgs.from_dict(text_config)
        self.vision_args = VisionArgs.from_dict(dict(args.vision_config))
        self.model = _Inner(args, self.text_args, self.vision_args)
        self.tie_word_embeddings = bool(
            args.tie_word_embeddings
            or text_config.get("tie_word_embeddings", False)
        )
        if not self.tie_word_embeddings:
            self.lm_head = nn.Linear(
                self.text_args.hidden_size, self.text_args.vocab_size,
                bias=False,
            )
        patches_per_side = (
            self.vision_args.image_size // self.vision_args.patch_size
        )
        self.image_seq_len = (patches_per_side // args.scale_factor) ** 2

    @property
    def layers(self):
        return self.model.text_model.layers

    def make_cache(self):
        return [KVCache() for _ in self.layers]

    def token_embeddings(self, input_ids):
        return self.model.text_model.embed_tokens(input_ids)

    def encode_images(self, pixel_values, pixel_attention_mask):
        """Tiles -> image token embeddings.

        pixel_values: [tiles, C, H, W] float; pixel_attention_mask:
        [tiles, H, W] with 1 for real pixels, 0 for padding.
        Returns [tiles, image_seq_len, text_hidden].
        """
        dtype = self.model.vision_model.embeddings.patch_embedding.weight.dtype
        device = self.model.vision_model.embeddings.patch_embedding.weight.device
        pixel_values = pixel_values.to(device=device, dtype=dtype)
        patch = self.vision_args.patch_size
        tiles, _, height, width = pixel_values.shape
        if height % patch or width % patch:
            raise ValueError(
                f"idefics3 tiles must be multiples of patch_size={patch}; "
                f"got {height}x{width}."
            )
        mask = pixel_attention_mask.to(device)
        patch_mask = (
            mask.reshape(tiles, height // patch, patch, width // patch, patch)
            .amax(dim=(2, 4))
            .bool()
        )
        hidden = self.model.vision_model(pixel_values, patch_mask)
        return self.model.connector(hidden)

    def forward(self, inputs, cache=None, input_embeddings=None):
        out = self.model.text_model(inputs, cache, input_embeddings)
        if self.tie_word_embeddings:
            return F.linear(
                out, self.model.text_model.embed_tokens.weight
            )
        return self.lm_head(out)

    def sanitize(self, weights):
        weights = {
            k: v
            for k, v in weights.items()
            if "self_attn.rotary_emb.inv_freq" not in k
        }
        if self.tie_word_embeddings:
            weights.pop("lm_head.weight", None)
        return weights
