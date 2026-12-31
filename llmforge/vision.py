"""Image input for vision-language models (image-text-to-text).

One family works today: ``idefics3`` (SmolVLM). Messages carry
OpenAI-style content parts; both connection methods (code
``InferenceEngine.chat`` and the API server's chat completions)
funnel through here so they behave the same:

    {"role": "user", "content": [
        {"type": "image", "image": "cat.jpg"},          # code API:
        {"type": "text", "text": "What is in this image?"},
    ]}
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}

``image`` accepts a PIL image, a local path, raw bytes or a data
URI. Remote http(s) image URLs are refused: fetching arbitrary
URLs from a server request is an SSRF hole, and silently ignoring
the image would be worse. Passing an image to a text-only model
(including VLM families whose vision tower llmforge does not run
yet, like qwen2_vl) is a clear error, never a dropped image.

Preprocessing follows the checkpoint's preprocessor_config.json:
resize so the longest edge matches ``size.longest_edge``, split
into ``max_image_size`` tiles plus one squashed global tile,
rescale and normalize with the config's mean/std, zero-pad tiles
to a common size. Pillow does the resizing; it is imported lazily
so text-only installs without it still import llmforge.
"""

import base64
import binascii
import copy
import io
import json
import math
from pathlib import Path

import torch

# Tokens the idefics3 processor layout uses around image tiles.
_FAKE_TOKEN = "<fake_token_around_image>"
_GLOBAL_TOKEN = "<global-img>"


def _pil():
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "image input needs Pillow; install it with "
            "`pip install Pillow` (it is a declared llmforge "
            "dependency, so a reinstall also fixes this)."
        ) from exc
    return Image


def load_image(value):
    """PIL image / path / bytes / data URI -> RGB PIL image."""
    Image = _pil()
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(value))).convert("RGB")
    if isinstance(value, (str, Path)):
        text = str(value)
        if text.startswith("data:"):
            header, _, payload = text.partition(",")
            if ";base64" not in header:
                raise ValueError(
                    "image data URI must be base64-encoded "
                    "(data:image/png;base64,...)."
                )
            try:
                raw = base64.b64decode(payload, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(f"invalid base64 in image data URI: {exc}") from exc
            return Image.open(io.BytesIO(raw)).convert("RGB")
        if text.startswith(("http://", "https://")):
            raise ValueError(
                "remote image URLs are not fetched; pass a data URI "
                "(data:image/png;base64,...), a local path, bytes or "
                "a PIL image instead."
            )
        return Image.open(text).convert("RGB")
    raise ValueError(
        f"unsupported image value of type {type(value).__name__}; "
        "pass a PIL image, local path, bytes or data URI."
    )


def extract_images(messages):
    """Split content parts into template messages + PIL images.

    Returns (messages, images): messages is a deep copy with image
    parts reduced to {"type": "image"} for the chat template, in
    the original order; images are the decoded PIL images in the
    order their parts appeared.
    """
    messages = copy.deepcopy(messages)
    images = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        parts = []
        for part in content:
            if not isinstance(part, dict) or "type" not in part:
                raise ValueError(
                    f"content parts must be dicts with a 'type'; got {part!r}."
                )
            kind = part["type"]
            if kind == "text":
                if "text" not in part:
                    raise ValueError("text content part is missing 'text'.")
                parts.append({"type": "text", "text": part["text"]})
            elif kind == "image":
                if "image" not in part:
                    raise ValueError(
                        "image content part is missing 'image' (PIL "
                        "image, path, bytes or data URI)."
                    )
                images.append(load_image(part["image"]))
                parts.append({"type": "image"})
            elif kind == "image_url":
                url = part.get("image_url")
                if isinstance(url, dict):
                    url = url.get("url")
                if not url:
                    raise ValueError(
                        "image_url content part needs "
                        "{'image_url': {'url': 'data:image/...;base64,...'}}."
                    )
                images.append(load_image(url))
                parts.append({"type": "image"})
            else:
                raise ValueError(
                    f"unsupported content part type {kind!r}; "
                    "supported: 'text', 'image', 'image_url'."
                )
        message["content"] = parts
    return messages, images


def messages_have_images(messages) -> bool:
    for message in messages or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            if any(
                isinstance(p, dict) and p.get("type") in ("image", "image_url")
                for p in content
            ):
                return True
    return False


def attach_vision_config(model, model_path):
    """Read preprocessor_config.json next to the checkpoint, if any."""
    if not getattr(model, "supports_vision", False):
        return model
    path = Path(model_path) / "preprocessor_config.json"
    if path.exists():
        with open(path) as f:
            model.vision_preprocess = json.load(f)
    return model


def _preprocess_config(model):
    config = dict(getattr(model, "vision_preprocess", None) or {})
    image_size = model.vision_args.image_size
    size = config.get("size") or {}
    max_image_size = config.get("max_image_size") or {}
    return {
        "longest_edge": int(size.get("longest_edge", 4 * image_size)),
        "tile_size": int(max_image_size.get("longest_edge", image_size)),
        "do_image_splitting": bool(config.get("do_image_splitting", True)),
        "image_mean": config.get("image_mean", [0.5, 0.5, 0.5]),
        "image_std": config.get("image_std", [0.5, 0.5, 0.5]),
        "rescale_factor": float(config.get("rescale_factor", 1.0 / 255.0)),
        "resample": config.get("resample", 1),
    }


def _resample_filter(value):
    Image = _pil()
    if isinstance(value, int):
        return Image.Resampling(value)
    return getattr(Image.Resampling, str(value).upper())


def _resize_longest(image, longest_edge, resample):
    width, height = image.size
    aspect = width / height
    if width >= height:
        new_width = longest_edge
        new_height = int(new_width / aspect)
        if new_height % 2:
            new_height += 1
    else:
        new_height = longest_edge
        new_width = int(new_height * aspect)
        if new_width % 2:
            new_width += 1
    new_height = max(new_height, 1)
    new_width = max(new_width, 1)
    # Absolute cap, matching the processor shape this follows.
    if max(new_height, new_width) > 4096:
        scale = 4096 / max(new_height, new_width)
        new_height = max(int(new_height * scale), 1)
        new_width = max(int(new_width * scale), 1)
    return image.resize((new_width, new_height), resample)


def _resize_to_tile_multiple(image, tile_size, resample):
    width, height = image.size
    aspect = width / height
    if width >= height:
        new_width = math.ceil(width / tile_size) * tile_size
        new_height = int(new_width / aspect)
        new_height = math.ceil(new_height / tile_size) * tile_size
    else:
        new_height = math.ceil(height / tile_size) * tile_size
        new_width = int(new_height * aspect)
        new_width = math.ceil(new_width / tile_size) * tile_size
    return image.resize((new_width, new_height), resample)


def preprocess_image(image, config):
    """One PIL image -> (tiles, rows, cols) of normalized float tensors.

    Tiles are [C, H, W] float32, already rescaled/normalized, not
    yet padded to a common size. rows/cols are 0 when the image
    was not split (single global tile only).
    """
    resample = _resample_filter(config["resample"])
    tile_size = config["tile_size"]
    image = _resize_longest(image, config["longest_edge"], resample)
    if config["do_image_splitting"]:
        image = _resize_to_tile_multiple(image, tile_size, resample)
        width, height = image.size
        if height > tile_size or width > tile_size:
            rows = (height - tile_size) // tile_size + 1
            cols = (width - tile_size) // tile_size + 1
            tiles = []
            for r in range(rows):
                for c in range(cols):
                    tiles.append(
                        image.crop((
                            c * tile_size, r * tile_size,
                            (c + 1) * tile_size, (r + 1) * tile_size,
                        ))
                    )
            tiles.append(image.resize((tile_size, tile_size), resample))
        else:
            rows, cols, tiles = 0, 0, [image]
    else:
        rows, cols = 0, 0
        tiles = [image.resize((tile_size, tile_size), resample)]

    mean = torch.tensor(config["image_mean"], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(config["image_std"], dtype=torch.float32).view(3, 1, 1)
    tensors = []
    for tile in tiles:
        raw = torch.frombuffer(
            bytearray(tile.tobytes()), dtype=torch.uint8
        ).view(tile.size[1], tile.size[0], 3)
        tensor = raw.permute(2, 0, 1).float() * config["rescale_factor"]
        tensors.append((tensor - mean) / std)
    return tensors, rows, cols


def _pad_tiles(tiles):
    """Pad tiles to a common HxW with zeros; return values + pixel mask."""
    max_h = max(t.shape[1] for t in tiles)
    max_w = max(t.shape[2] for t in tiles)
    values = torch.zeros(len(tiles), 3, max_h, max_w, dtype=torch.float32)
    mask = torch.zeros(len(tiles), max_h, max_w, dtype=torch.long)
    for i, tile in enumerate(tiles):
        _, h, w = tile.shape
        values[i, :, :h, :w] = tile
        mask[i, :h, :w] = 1
    return values, mask


def _special_id(tokenizer, token):
    token_id = tokenizer.convert_tokens_to_ids(token)
    unk = getattr(tokenizer, "unk_token_id", None)
    if token_id is None or (unk is not None and token_id == unk):
        raise ValueError(
            f"tokenizer has no {token!r} token; this checkpoint's "
            "tokenizer does not match its vision config."
        )
    return token_id


def expand_image_tokens(input_ids, image_layouts, tokenizer, model):
    """Replace each <image> placeholder with its tile token layout.

    image_layouts is [(rows, cols), ...] per image, in order. The
    layout matches what the checkpoint was trained with: a fake
    token, a row/col (or global) marker, image_seq_len image
    tokens per tile, rows separated by newlines.
    """
    image_token_id = model.image_token_id
    fake_id = _special_id(tokenizer, _FAKE_TOKEN)
    global_id = _special_id(tokenizer, _GLOBAL_TOKEN)
    newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    seq_len = model.image_seq_len

    layouts = iter(image_layouts)
    expanded = []
    for token_id in input_ids:
        if token_id != image_token_id:
            expanded.append(token_id)
            continue
        try:
            rows, cols = next(layouts)
        except StopIteration:
            raise ValueError(
                "prompt has more <image> placeholders than images given."
            ) from None
        if rows == 0 and cols == 0:
            expanded += [fake_id, global_id]
            expanded += [image_token_id] * seq_len
            expanded += [fake_id]
        else:
            for r in range(rows):
                for c in range(cols):
                    expanded += [
                        fake_id,
                        _special_id(tokenizer, f"<row_{r + 1}_col_{c + 1}>"),
                    ]
                    expanded += [image_token_id] * seq_len
                expanded += newline_ids
            # The processor layout puts a blank line before the
            # global tile; tokenizers merge "\n\n" into one token,
            # so replace the last row's newline with that token
            # instead of appending a second newline token.
            if newline_ids and expanded[-len(newline_ids):] == newline_ids:
                expanded = expanded[:-len(newline_ids)]
            expanded += tokenizer.encode("\n\n", add_special_tokens=False)
            expanded += [fake_id, global_id]
            expanded += [image_token_id] * seq_len
            expanded += [fake_id]
    if next(layouts, None) is not None:
        raise ValueError(
            "more images given than <image> placeholders in the prompt; "
            "the chat template must render one placeholder per image."
        )
    return expanded


def prepare_vision_prompt(model, tokenizer, messages, template_kwargs=None):
    """Chat messages with images -> (input_ids, input_embeddings).

    input_embeddings is [seq, hidden] on the model's device, with
    image features scattered into the <image> positions, ready for
    generate_step. Raises a clear error for text-only models.
    """
    if not getattr(model, "supports_vision", False):
        raise ValueError(
            f"model_type {getattr(model, 'model_type', 'unknown')!r} does "
            "not accept image input in llmforge yet (image-text-to-text "
            "currently works for idefics3/SmolVLM). The image was not "
            "dropped or ignored; load a vision model or remove it."
        )
    template_messages, images = extract_images(messages)
    if not images:
        raise ValueError("prepare_vision_prompt called with no images.")
    kwargs = dict(template_kwargs or {})
    prompt = tokenizer.apply_chat_template(
        template_messages, add_generation_prompt=True, tokenize=False, **kwargs
    )
    input_ids = tokenizer.encode(prompt, add_special_tokens=True)

    config = _preprocess_config(model)
    all_tiles, layouts = [], []
    for image in images:
        tiles, rows, cols = preprocess_image(image, config)
        all_tiles.extend(tiles)
        layouts.append((rows, cols))
    input_ids = expand_image_tokens(input_ids, layouts, tokenizer, model)

    pixel_values, pixel_mask = _pad_tiles(all_tiles)
    with torch.no_grad():
        features = model.encode_images(pixel_values, pixel_mask)
    features = features.reshape(-1, features.shape[-1])

    device = features.device
    ids_tensor = torch.tensor(input_ids, device=device)
    with torch.no_grad():
        embeddings = model.token_embeddings(ids_tensor)
    positions = ids_tensor == model.image_token_id
    if int(positions.sum()) != features.shape[0]:
        raise ValueError(
            f"image features ({features.shape[0]} tokens) do not match "
            f"<image> placeholders ({int(positions.sum())}) in the prompt."
        )
    embeddings = embeddings.masked_scatter(
        positions.unsqueeze(-1), features.to(embeddings.dtype)
    )
    return input_ids, embeddings
