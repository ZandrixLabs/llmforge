"""Authentication and model-allowlist rules for the HTTP server.

Kept separate from ``server.py`` and stdlib-only so the rules can be
unit-tested without torch, and so the handler stays a thin shell over
them. The rules (King's C+D decision, 2026-12-22):

- C: a token is required to bind beyond loopback. When a key is set
  (``--api-key`` or ``LLMFORGE_API_KEY``), every endpoint except
  ``/health`` requires ``Authorization: Bearer <key>``.
- D: requests may only name the startup model (``--model``) or models
  the owner listed with ``--allow-model``. Naming anything else is a
  400, never a download. The same owner-decides rule covers
  ``draft_model`` and ``adapters``, which were the same arbitrary-load
  path through a different field.

The code connection method (``InferenceEngine``) and the existing
resident/streamed load paths are not touched by any of this.
"""

import hmac
import ipaddress
import os

ENV_API_KEY = "LLMFORGE_API_KEY"


def is_loopback_host(host):
    """True only for hosts that cannot be reached from another machine.

    Anything unrecognised is treated as non-loopback (fail closed):
    a hostname we cannot classify must not silently count as local.
    """
    if not host or not isinstance(host, str):
        return False
    host = host.strip().strip("[]").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def resolve_api_key(cli_key, environ=None):
    """CLI flag wins over the environment; empty means no key."""
    environ = os.environ if environ is None else environ
    key = cli_key if cli_key else environ.get(ENV_API_KEY)
    if key is None:
        return None
    key = key.strip()
    return key or None


def validate_bind(host, api_key):
    """Refuse a non-loopback bind without a key, with the fix named."""
    if not is_loopback_host(host) and not api_key:
        raise ValueError(
            f"Refusing to bind the server to {host!r} without an API key: "
            "anyone who can reach that port could use the API. Set a key "
            "with --api-key <key> or the LLMFORGE_API_KEY environment "
            "variable (clients send it as 'Authorization: Bearer <key>'), "
            "or bind to 127.0.0.1 for local-only use."
        )


def check_bearer(authorization_header, api_key):
    """True when no key is configured or the header carries it."""
    if not api_key:
        return True
    if not authorization_header:
        return False
    scheme, _, token = authorization_header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return False
    return hmac.compare_digest(token.strip(), api_key)


def allowed_models(startup_model, allow_model):
    """The set of model names a request may use, owner-decided."""
    allowed = set(allow_model or [])
    if startup_model:
        allowed.add(startup_model)
        allowed.add("default_model")
    return allowed


def check_request_models(cli_args, model, draft_model, adapter):
    """Return an error string if the request names an unlisted load
    target, else None. ``default_model`` means "the startup model /
    draft", so it is allowed exactly when the owner configured one.
    """
    allowed = allowed_models(
        getattr(cli_args, "model", None), getattr(cli_args, "allow_model", None)
    )
    if model not in allowed:
        return (
            f"Model {model!r} is not served by this server. Requests may "
            "only use the model the server was started with, plus any "
            "named with --allow-model."
        )
    startup_draft = getattr(cli_args, "draft_model", None)
    if draft_model not in (None, "default_model") and draft_model != startup_draft:
        return (
            f"Draft model {draft_model!r} is not served by this server. "
            "Set it at startup with --draft-model."
        )
    if draft_model == "default_model" and not startup_draft:
        # No draft configured: the handler treats this as no draft,
        # which is the pre-existing behaviour. Not an error.
        pass
    startup_adapter = getattr(cli_args, "adapter_path", None)
    if adapter is not None and adapter != startup_adapter:
        return (
            "Adapters may only be set at startup with --adapter-path; "
            "requests cannot name an adapter path."
        )
    return None
