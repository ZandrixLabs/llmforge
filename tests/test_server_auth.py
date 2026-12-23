"""Server auth C+D: token required beyond loopback, model allowlist.

The rule tests are stdlib-only (llmforge.server_auth has no torch
dependency) so they run in the torch-free suite too. The HTTP tests
need the real handler, so they skip without torch like the other
server tests.
"""

import argparse
import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer

from llmforge.server_auth import (
    check_bearer,
    check_request_models,
    is_loopback_host,
    resolve_api_key,
    validate_bind,
)


def _args(**over):
    base = dict(
        model="owner/model",
        allow_model=[],
        draft_model=None,
        adapter_path=None,
        api_key=None,
        allowed_origins="*",
        num_draft_tokens=0,
        max_tokens=16,
        temp=0.7,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
    )
    base.update(over)
    return argparse.Namespace(**base)


class TestLoopback(unittest.TestCase):
    def test_loopback_hosts(self):
        for host in ("127.0.0.1", "127.0.0.2", "::1", "[::1]", "localhost"):
            self.assertTrue(is_loopback_host(host), host)

    def test_non_loopback_hosts_fail_closed(self):
        for host in ("0.0.0.0", "::", "192.168.1.10", "example.com", "", None):
            self.assertFalse(is_loopback_host(host), host)


class TestBindRule(unittest.TestCase):
    def test_non_loopback_without_key_refuses_with_fix(self):
        with self.assertRaisesRegex(ValueError, "--api-key"):
            validate_bind("0.0.0.0", None)

    def test_non_loopback_with_key_starts(self):
        validate_bind("0.0.0.0", "secret")

    def test_loopback_without_key_starts(self):
        validate_bind("127.0.0.1", None)


class TestBearer(unittest.TestCase):
    def test_no_key_configured_allows(self):
        self.assertTrue(check_bearer(None, None))

    def test_right_key_allows(self):
        self.assertTrue(check_bearer("Bearer secret", "secret"))
        self.assertTrue(check_bearer("bearer secret", "secret"))

    def test_missing_wrong_and_malformed_reject(self):
        for header in (None, "", "Bearer wrong", "secret", "Bearer"):
            self.assertFalse(check_bearer(header, "secret"), header)


class TestResolveKey(unittest.TestCase):
    def test_cli_wins_over_env(self):
        self.assertEqual(
            resolve_api_key("cli", {"LLMFORGE_API_KEY": "env"}), "cli"
        )

    def test_env_fallback_and_empty_is_none(self):
        self.assertEqual(resolve_api_key(None, {"LLMFORGE_API_KEY": "env"}), "env")
        self.assertIsNone(resolve_api_key("", {"LLMFORGE_API_KEY": "  "}))
        self.assertIsNone(resolve_api_key(None, {}))


class TestAllowlist(unittest.TestCase):
    def test_startup_and_default_model_allowed(self):
        self.assertIsNone(
            check_request_models(_args(), "owner/model", "default_model", None)
        )
        self.assertIsNone(
            check_request_models(_args(), "default_model", "default_model", None)
        )

    def test_unlisted_model_rejected(self):
        error = check_request_models(
            _args(), "stranger/model", "default_model", None
        )
        self.assertIn("--allow-model", error)

    def test_allow_model_entries_allowed(self):
        args = _args(allow_model=["other/model"])
        self.assertIsNone(
            check_request_models(args, "other/model", "default_model", None)
        )

    def test_no_startup_model_means_no_default(self):
        error = check_request_models(
            _args(model=None), "default_model", "default_model", None
        )
        self.assertIsNotNone(error)

    def test_draft_and_adapter_are_owner_decided_too(self):
        self.assertIsNotNone(
            check_request_models(_args(), "owner/model", "stranger/draft", None)
        )
        self.assertIsNotNone(
            check_request_models(_args(), "owner/model", "default_model", "/tmp/x")
        )
        args = _args(draft_model="owner/draft", adapter_path="/owner/adapter")
        self.assertIsNone(
            check_request_models(args, "owner/model", "owner/draft", "/owner/adapter")
        )


try:
    import torch  # noqa: F401

    from llmforge.server import APIHandler
except ImportError:
    APIHandler = None


@unittest.skipUnless(APIHandler is not None, "requires torch")
class TestHttpAuthAndAllowlist(unittest.TestCase):
    def _request(self, method, path, body=None, headers=None, **arg_over):
        class FakeGenerator:
            cli_args = _args(**arg_over)

        httpd = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            lambda *a, **k: APIHandler(FakeGenerator(), *a, **k),
        )
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            conn = http.client.HTTPConnection(
                "127.0.0.1", httpd.server_address[1], timeout=5
            )
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            conn.close()
            return resp.status, data
        finally:
            httpd.shutdown()

    def _post(self, payload, headers=None, **arg_over):
        return self._request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(payload).encode(),
            headers=headers or {"Content-Type": "application/json"},
            **arg_over,
        )

    def test_health_open_even_with_key(self):
        status, _ = self._request("GET", "/health", api_key="secret")
        self.assertEqual(status, 200)

    def test_missing_and_wrong_key_401(self):
        payload = {"messages": [], "temperature": -1}
        status, _ = self._post(payload, api_key="secret")
        self.assertEqual(status, 401)
        status, _ = self._post(
            payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer wrong",
            },
            api_key="secret",
        )
        self.assertEqual(status, 401)

    def test_right_key_reaches_validation(self):
        # temperature -1 fails validation with 400, which proves the
        # request got past auth without needing a real model.
        status, data = self._post(
            {"messages": [], "temperature": -1},
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer secret",
            },
            api_key="secret",
        )
        self.assertEqual(status, 400)
        self.assertIn(b"temperature", data)

    def test_no_key_localhost_unchanged(self):
        status, data = self._post({"messages": [], "temperature": -1})
        self.assertEqual(status, 400)
        self.assertIn(b"temperature", data)

    def test_unlisted_model_400_not_download(self):
        status, data = self._post(
            {"messages": [], "model": "stranger/model"}
        )
        self.assertEqual(status, 400)
        self.assertIn(b"--allow-model", data)


if __name__ == "__main__":
    unittest.main()
