"""Issue #49 item 3: broad catches must label their fallback.

A metadata read failure in load_prompt_cache, a failed version or
device probe in doctor, and a failed CUDA memory probe in
wired_limit used to be swallowed silently. Each now names the
failure (log line or report field) while keeping the old fallback
behaviour.
"""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from llmforge import doctor


class TestDoctorLabelledFailures(unittest.TestCase):
    def test_version_lookup_failure_is_named(self):
        with mock.patch.object(
            doctor.importlib.util, "find_spec", return_value=object()
        ), mock.patch(
            "importlib.metadata.version",
            side_effect=RuntimeError("broken dist-info"),
        ):
            result = doctor._dep_version("transformers")
        self.assertTrue(result.startswith("installed (version lookup failed:"))
        self.assertIn("RuntimeError: broken dist-info", result)

    def test_unknown_version_does_not_warn_as_too_old(self):
        deps = {
            "transformers": "installed (version lookup failed: "
            "RuntimeError: broken dist-info)"
        }
        self.assertEqual(doctor._warnings(deps), [])

    def test_torch_import_failure_is_reported(self):
        with mock.patch.dict(sys.modules, {"torch": None}):
            devices = doctor._torch_devices()
        self.assertIn("torch import failed", devices["error"])

    def test_device_probe_failures_are_reported(self):
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=mock.Mock(side_effect=RuntimeError("no driver"))
            ),
            backends=types.SimpleNamespace(
                mps=types.SimpleNamespace(
                    is_available=mock.Mock(side_effect=RuntimeError("no mps"))
                )
            ),
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            devices = doctor._torch_devices()
        self.assertTrue(devices["cpu"])
        self.assertFalse(devices["cuda"])
        self.assertIn("RuntimeError: no driver", devices["cuda_error"])
        self.assertFalse(devices["mps"])
        self.assertIn("RuntimeError: no mps", devices["mps_error"])


try:
    import torch  # noqa: F401
    import safetensors  # noqa: F401

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch/safetensors not installed")
class TestPromptCacheMetadataFailure(unittest.TestCase):
    def test_metadata_failure_logs_and_returns_raw_tensors(self):
        from llmforge.models.cache import (
            KVCache,
            load_prompt_cache,
            save_prompt_cache,
        )

        cache = [KVCache()]
        cache[0].update_and_fetch(
            torch.zeros(1, 1, 2, 4), torch.zeros(1, 1, 2, 4)
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "cache.safetensors")
            save_prompt_cache(path, cache)

            # Normal path: cache objects come back, nothing logged.
            with self.assertNoLogs("llmforge.models.cache", level="WARNING"):
                loaded = load_prompt_cache(path)
            self.assertIsInstance(loaded[0], KVCache)

            with mock.patch(
                "safetensors.safe_open",
                side_effect=RuntimeError("corrupt header"),
            ):
                with self.assertLogs(
                    "llmforge.models.cache", level="WARNING"
                ) as logs:
                    raw = load_prompt_cache(path)
            self.assertIn("corrupt header", logs.output[0])
            self.assertIn("raw tensors", logs.output[0])
            self.assertNotIsInstance(raw[0], KVCache)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestWiredLimitProbeFailure(unittest.TestCase):
    def test_cuda_probe_failure_is_logged(self):
        try:
            import importlib

            # llmforge.generate the function shadows the submodule.
            generate = importlib.import_module("llmforge.generate")
        except ImportError:
            self.skipTest("generate imports unavailable in this env")

        with mock.patch.object(
            generate, "_gpu_available", return_value=True
        ), mock.patch.object(
            generate, "_clear_cache"
        ), mock.patch.object(
            generate, "model_memory_bytes", return_value=1
        ), mock.patch.object(
            generate.torch.cuda, "is_available", return_value=True
        ), mock.patch.object(
            generate.torch.cuda,
            "get_device_properties",
            side_effect=RuntimeError("device lost"),
        ):
            with self.assertLogs("llmforge.generate", level="WARNING") as logs:
                with generate.wired_limit(object()):
                    pass
        self.assertIn("device lost", logs.output[0])


if __name__ == "__main__":
    unittest.main()
