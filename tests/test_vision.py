"""Vision MVP: idefics3 model, preprocessing, message parts, streaming.

Synthetic tiny checkpoint only; the real SmolVLM-256M run is a
manual verification recorded in the PR, not a unit test (it
downloads ~500 MB and takes ~25 s a question on CPU).
"""
import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from PIL import Image
except ImportError:
    raise unittest.SkipTest("requires torch and Pillow")

from llmforge.models.idefics3 import Model, ModelArgs
from llmforge.vision import (
    expand_image_tokens,
    extract_images,
    load_image,
    messages_have_images,
    prepare_vision_prompt,
    preprocess_image,
)

TINY_CONFIG = {
    "model_type": "idefics3",
    "image_token_id": 99,
    "scale_factor": 2,
    "tie_word_embeddings": False,
    "text_config": {
        "model_type": "llama",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-5,
        "vocab_size": 128,
        "max_position_embeddings": 512,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
    },
    "vision_config": {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_channels": 3,
        "image_size": 32,
        "patch_size": 8,
        "layer_norm_eps": 1e-6,
        "hidden_act": "gelu_pytorch_tanh",
    },
}

PREPROCESS = {
    "longest_edge": 128,
    "tile_size": 32,
    "do_image_splitting": True,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "rescale_factor": 1.0 / 255.0,
    "resample": 1,
}


def tiny_model():
    torch.manual_seed(0)
    model = Model(ModelArgs.from_dict(json.loads(json.dumps(TINY_CONFIG))))
    model.eval()
    return model


class FakeTokenizer:
    unk_token_id = 0
    _ids = {
        "<fake_token_around_image>": 90,
        "<global-img>": 91,
        "<image>": 99,
        "<row_1_col_1>": 92,
        "<row_1_col_2>": 93,
        "<row_2_col_1>": 94,
        "<row_2_col_2>": 95,
    }

    def convert_tokens_to_ids(self, token):
        return self._ids.get(token, 0)

    def encode(self, text, add_special_tokens=True):
        if text == "\n":
            return [10]
        if text == "\n\n":
            return [11]
        return [99 if tok == "<image>" else 20 for tok in text.split()]

    def apply_chat_template(self, messages, add_generation_prompt=True,
                            tokenize=False, **kwargs):
        return "<image> describe"


class TestIdefics3Model(unittest.TestCase):
    def test_vision_tower_is_part_of_the_model(self):
        model = tiny_model()
        names = {name for name, _ in model.named_parameters()}
        self.assertTrue(any(n.startswith("model.vision_model.") for n in names))
        self.assertTrue(any(n.startswith("model.connector.") for n in names))
        self.assertTrue(any(n.startswith("model.text_model.") for n in names))
        self.assertIn("lm_head.weight", names)
        # sanitize must not drop the vision tower.
        weights = {name: torch.zeros(1) for name in names}
        self.assertEqual(set(model.sanitize(weights)), names)

    def test_encode_images_shape(self):
        model = tiny_model()
        pixel_values = torch.randn(3, 3, 32, 32)
        mask = torch.ones(3, 32, 32, dtype=torch.long)
        mask[2, :, 16:] = 0  # padded tile
        with torch.no_grad():
            features = model.encode_images(pixel_values, mask)
        self.assertEqual(tuple(features.shape), (3, 4, 64))
        self.assertEqual(model.image_seq_len, 4)

    def test_text_forward_still_works(self):
        model = tiny_model()
        with torch.no_grad():
            logits = model(torch.tensor([[1, 2, 3]]))
        self.assertEqual(tuple(logits.shape), (1, 3, 128))


class TestPreprocess(unittest.TestCase):
    def test_splitting_layout(self):
        image = Image.new("RGB", (64, 32), (255, 0, 0))
        tiles, rows, cols = preprocess_image(image, PREPROCESS)
        # Resized to 128x64, split into 2x4 tiles of 32, plus global.
        self.assertEqual((rows, cols), (2, 4))
        self.assertEqual(len(tiles), 9)
        self.assertTrue(all(tuple(t.shape) == (3, 32, 32) for t in tiles))
        # Red normalized: (1 - 0.5) / 0.5 = 1, green/blue = -1.
        self.assertAlmostEqual(tiles[0][0, 0, 0].item(), 1.0, places=5)
        self.assertAlmostEqual(tiles[0][1, 0, 0].item(), -1.0, places=5)

    def test_no_splitting_single_tile(self):
        config = dict(PREPROCESS, do_image_splitting=False)
        tiles, rows, cols = preprocess_image(
            Image.new("RGB", (10, 10)), config
        )
        self.assertEqual((rows, cols, len(tiles)), (0, 0, 1))


class TestMessageParts(unittest.TestCase):
    def _data_uri(self):
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (0, 255, 0)).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(
            buf.getvalue()
        ).decode()

    def test_extract_image_url_data_uri(self):
        messages = [{"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": self._data_uri()}},
            {"type": "text", "text": "what?"},
        ]}]
        self.assertTrue(messages_have_images(messages))
        template_messages, images = extract_images(messages)
        self.assertEqual(len(images), 1)
        self.assertEqual(
            template_messages[0]["content"],
            [{"type": "image"}, {"type": "text", "text": "what?"}],
        )

    def test_remote_url_refused(self):
        with self.assertRaisesRegex(ValueError, "remote image URLs"):
            load_image("https://example.com/cat.jpg")

    def test_unknown_part_refused(self):
        with self.assertRaisesRegex(ValueError, "unsupported content part"):
            extract_images([{"role": "user", "content": [
                {"type": "audio", "audio": "x"},
            ]}])

    def test_text_only_model_refuses_image(self):
        class TextOnly:
            model_type = "qwen2_vl"
            supports_vision = False

        with self.assertRaisesRegex(ValueError, "does not accept image"):
            prepare_vision_prompt(
                TextOnly(), FakeTokenizer(),
                [{"role": "user", "content": [
                    {"type": "image", "image": Image.new("RGB", (8, 8))},
                    {"type": "text", "text": "what?"},
                ]}],
            )


class TestExpandTokens(unittest.TestCase):
    def test_split_layout(self):
        model = tiny_model()
        ids = expand_image_tokens(
            [1, 99, 2], [(1, 2)], FakeTokenizer(), model
        )
        self.assertEqual(
            ids,
            [1, 90, 92, 99, 99, 99, 99, 90, 93, 99, 99, 99, 99,
             11, 90, 91, 99, 99, 99, 99, 90, 2],
        )

    def test_prepare_vision_prompt_merges_features(self):
        model = tiny_model()
        model.vision_preprocess = {
            "size": {"longest_edge": 64},
            "max_image_size": {"longest_edge": 32},
            "do_image_splitting": True,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "rescale_factor": 1.0 / 255.0,
            "resample": 1,
        }
        ids, embeddings = prepare_vision_prompt(
            model, FakeTokenizer(),
            [{"role": "user", "content": [
                {"type": "image", "image": Image.new("RGB", (32, 32))},
                {"type": "text", "text": "describe"},
            ]}],
        )
        self.assertEqual(embeddings.shape[0], len(ids))
        self.assertEqual(embeddings.shape[1], 64)
        self.assertEqual(ids.count(99), 4 * 5)  # 2x2 tiles + global, 4 each


class TestStreamingIdefics3(unittest.TestCase):
    def test_streamed_logits_match_resident(self):
        from safetensors.torch import save_file

        from llmforge.streaming_loader import load_streaming_model

        model = tiny_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text(json.dumps(TINY_CONFIG))
            save_file(
                {k: v.contiguous() for k, v in model.state_dict().items()},
                str(path / "model.safetensors"),
            )
            streamed, _ = load_streaming_model(
                path, memory_budget=0.3, device="cpu"
            )
        self.assertEqual(streamed.streaming_info["model_type"], "idefics3")
        # Vision tower stays resident trunk.
        names = {name for name, _ in streamed.named_parameters()}
        self.assertTrue(any(n.startswith("model.vision_model.") for n in names))
        ids = torch.tensor([[1, 2, 3, 4]])
        with torch.no_grad():
            expected = model(ids)
            got = streamed(ids)
        self.assertTrue(torch.allclose(expected, got, atol=1e-6))


class TestServerContent(unittest.TestCase):
    def test_process_message_content_keeps_image_parts(self):
        from llmforge.server import process_message_content

        messages = [{"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": "what?"},
        ]}]
        process_message_content(messages)
        self.assertEqual(
            messages[0]["content"],
            [{"type": "image"}, {"type": "text", "text": "what?"}],
        )


if __name__ == "__main__":
    unittest.main()
