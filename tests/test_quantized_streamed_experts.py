"""Quantized streamed experts: bits=4/8 with memory_budget (MoE)."""
import tempfile
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("requires torch")

from llmforge.streaming_loader import load_streaming_model
from tests.test_streaming import (
    _tiny_granite_checkpoint,
    _tiny_olmoe_checkpoint,
    _tiny_qwen_checkpoint,
)


class TestQuantizedStreamedExperts(unittest.TestCase):
    def _check(self, make_checkpoint):
        with tempfile.TemporaryDirectory() as tmp:
            make_checkpoint(tmp)
            inputs = torch.randint(0, 97, (1, 7))
            plain, _ = load_streaming_model(tmp, memory_budget=8.0)
            with torch.no_grad():
                expected = plain(inputs)
            plain_bytes = plain.streaming_stats()["per_expert_bytes"]
            for bits in (8, 4):
                model, _ = load_streaming_model(
                    tmp, memory_budget=8.0, bits=bits
                )
                with torch.no_grad():
                    y = model(inputs)
                    # second forward: cache hits, still quantized storage
                    y2 = model(inputs)
                self.assertTrue(torch.equal(y, y2))
                # Close to unquantized, not identical: quantization is
                # lossy and the test must not pretend otherwise.
                self.assertFalse(torch.equal(y, expected))
                self.assertLess((y - expected).abs().max().item(), 1.0)
                stats = model.streaming_stats()
                self.assertEqual(stats["bits"], bits)
                self.assertLess(stats["per_expert_bytes"], plain_bytes)
                self.assertLessEqual(
                    stats["current_bytes"], stats["total_expert_bytes"]
                )

    def test_granite_quantized_experts(self):
        self._check(_tiny_granite_checkpoint)

    def test_olmoe_quantized_experts(self):
        self._check(_tiny_olmoe_checkpoint)

    def test_dense_streaming_quantized_parts(self):
        # Part-by-part: dense layers quantize on fetch and cache
        # packed, so per-layer resident bytes shrink with bits.
        with tempfile.TemporaryDirectory() as tmp:
            _tiny_qwen_checkpoint(tmp, "qwen3")
            inputs = torch.randint(0, 97, (1, 7))
            plain, _ = load_streaming_model(tmp, memory_budget=8.0)
            with torch.no_grad():
                expected = plain(inputs)
            plain_bytes = plain.streaming_stats()["per_layer_bytes"]
            for bits in (8, 4):
                model, _ = load_streaming_model(
                    tmp, memory_budget=8.0, bits=bits
                )
                with torch.no_grad():
                    y = model(inputs)
                    y2 = model(inputs)
                self.assertTrue(torch.equal(y, y2))
                # Lossy, not identical; tiny random weights quantize
                # coarsely, so check direction, not a tight bound.
                self.assertGreater(
                    torch.nn.functional.cosine_similarity(
                        y.flatten().float(),
                        expected.flatten().float(), dim=0).item(),
                    0.9,
                )
                stats = model.streaming_stats()
                self.assertEqual(stats["bits"], bits)
                self.assertLess(stats["per_layer_bytes"], plain_bytes)

    def test_invalid_bits_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _tiny_granite_checkpoint(tmp)
            with self.assertRaises(ValueError):
                load_streaming_model(tmp, memory_budget=8.0, bits=3)


if __name__ == "__main__":
    unittest.main()
