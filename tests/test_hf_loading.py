"""Hugging Face model ids: revision plumbing and server streaming.

The load itself is mocked here; real checkpoints are covered by the
streaming tests. What these pin down is that a HF id plus revision /
memory_budget reaches utils.load unchanged from both connection
methods (code InferenceEngine and the API server), and that bad
budgets fail before any download.
"""
import argparse
import unittest
from unittest import mock

try:
    import torch  # noqa: F401
except ImportError:
    raise unittest.SkipTest("requires torch")

from llmforge import server
from llmforge.server import ModelProvider


def _args(**over):
    base = dict(
        model=None, pipeline=False, prompt_cache_size=10,
        trust_remote_code=False, chat_template="",
        use_default_chat_template=False, adapter_path=None,
        allow_model=['Qwen/Qwen3-0.6B'],
    )
    base.update(over)
    return argparse.Namespace(**base)


class TestServerStreamingArgs(unittest.TestCase):
    def test_budget_and_revision_reach_load(self):
        provider = ModelProvider(_args(
            memory_budget=0.65, expert_cache=None, device="cpu",
            revision="abc123",
        ))
        model = mock.Mock(); model.layers = []
        fake = (model, mock.Mock(chat_template="x"))
        with mock.patch.object(server, "load", return_value=fake) as load, mock.patch.object(server, "make_prompt_cache", return_value=[]):
            provider.load("Qwen/Qwen3-0.6B")
        kwargs = load.call_args.kwargs
        self.assertEqual(kwargs["memory_budget"], 0.65)
        self.assertEqual(kwargs["device"], "cpu")
        self.assertEqual(kwargs["revision"], "abc123")

    def test_resident_default_unchanged(self):
        provider = ModelProvider(_args())
        model = mock.Mock(); model.layers = []
        fake = (model, mock.Mock(chat_template="x"))
        with mock.patch.object(server, "load", return_value=fake) as load, mock.patch.object(server, "make_prompt_cache", return_value=[]):
            provider.load("Qwen/Qwen3-0.6B")
        self.assertIsNone(load.call_args.kwargs["memory_budget"])
        self.assertIsNone(load.call_args.kwargs["revision"])

    def test_bad_budget_fails_at_startup(self):
        with self.assertRaises((TypeError, ValueError)):
            ModelProvider(_args(memory_budget="2GB"))
        with self.assertRaisesRegex(ValueError, "expert_cache"):
            ModelProvider(_args(expert_cache=1.0))

    def test_bad_device_fails_at_startup(self):
        with self.assertRaisesRegex(ValueError, "--device"):
            ModelProvider(_args(device="gpu"))


class TestEngineRevision(unittest.TestCase):
    def test_revision_reaches_load(self):
        from llmforge.base_engine import BaseEngine

        model = torch.nn.Linear(2, 2)
        with mock.patch(
            "llmforge.utils.load", return_value=(model, mock.Mock())
        ) as load:
            BaseEngine(
                "Qwen/Qwen3-0.6B", device="cpu", revision="abc123",
                tensor_parallel=False,
            )
        self.assertEqual(load.call_args.kwargs["revision"], "abc123")


if __name__ == "__main__":
    unittest.main()
