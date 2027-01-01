"""Fused 4-bit kernel: correctness vs eager dequantize, when built."""
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("requires torch")

from llmforge.quant_kernel import fast_kernel, kernel_status
from llmforge.quant_module import QuantizedLinear


class TestQuantKernel(unittest.TestCase):
    def test_status_is_reported(self):
        self.assertIsInstance(kernel_status(), str)
        self.assertTrue(kernel_status())

    def test_kernel_matches_eager_when_available(self):
        if fast_kernel() is None:
            self.skipTest(f"fast kernel unavailable: {kernel_status()}")
        torch.manual_seed(0)
        layer = QuantizedLinear(256, 128, bias=True, bits=4, group_size=64)
        weight = torch.randn(128, 256) * 0.02
        layer.load_quantized_weight(weight)
        x = torch.randn(1, 256, dtype=torch.bfloat16)
        y = layer(x)
        # Eager reference from the same packed buffers.
        ref = torch.nn.functional.linear(
            x.float(), layer.dequantize(torch.float32), layer.bias)
        # W4A8 activation quantization: close, not identical.
        self.assertLess((y.float() - ref).abs().max().item(), 0.05)
        self.assertGreater(
            torch.nn.functional.cosine_similarity(
                y.float().flatten(), ref.flatten(), dim=0).item(), 0.999)


if __name__ == "__main__":
    unittest.main()
