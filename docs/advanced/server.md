# Server Guide

> Version note: `--api-key` / `--allow-model` below are part of
> 0.3.0, frozen for release on 2026-12-24 and not on PyPI yet.
> The latest PyPI release, 0.2.1, does not have them.

If you want other applications to talk to a model over HTTP, this
is the way in: an HTTP server with OpenAI-style endpoints. There's
no Python `serve()` helper today, so you start it from the CLI:

```bash
llmforge server --model Qwen/Qwen3-0.6B
# same thing: llmforge.server --model Qwen/Qwen3-0.6B
```

It listens on `127.0.0.1:8080` by default. `--host` / `--port`
change that, and `llmforge server --help` has the full option list —
sampling defaults like `--temp`, `--top-p`, `--max-tokens`, prompt
cache size, `--adapter-path`, `--allowed-origins`, and so on.

> Binding beyond localhost requires an API key (`--api-key` or
> `LLMFORGE_API_KEY`; clients send `Authorization: Bearer <key>`),
> and requests can only use the startup model plus any named with
> `--allow-model` — naming a new model no longer downloads it.
> Localhost needs no key. This is a basic check, not a production
> security boundary; put a reverse proxy with TLS in front of it
> if it leaves a network you trust.

We verified this 2026-12-16 on CPU with Qwen2.5-0.5B-Instruct:
`/health`, `/version`, `/v1/models`, `/v1/chat/completions` and
`/v1/completions` all respond. The server is single-process, so
don't expect it to soak up parallel load like a production serving
stack. `--pipeline` (distributed sharding from the mlx original)
isn't supported and errors clearly instead of being ignored.

## Endpoints

| Method | Path | What it does |
|--------|------|--------------|
| POST | `/v1/chat/completions` | Chat completion (OpenAI-style request/response) |
| POST | `/v1/completions` | Text completion |
| GET | `/v1/models` | List models found in the local Hugging Face cache |
| GET | `/health` | Returns `{"status": "ok"}` |
| GET | `/version` | Returns `{"version": "<llmforge version>"}` |

## Examples

```bash
curl http://localhost:8080/health
curl http://localhost:8080/version

curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ],
    "max_tokens": 128
  }'
```

The OpenAI Python SDK works too — just point `base_url` at the
server. On localhost with no key set, the SDK still insists on a
non-empty `api_key`, so pass any placeholder. If you set
`--api-key` / `LLMFORGE_API_KEY` (required beyond loopback), pass
that real key instead — the server checks it on every endpoint
except `/health` and returns 401 without it:

```python
from openai import OpenAI

client = OpenAI(api_key="not-checked", base_url="http://localhost:8080/v1")

response = client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "Hi"}],
    max_tokens=128,
)
print(response.choices[0].message.content)
```

## Server options

The ones most people actually touch, with defaults from
`llmforge/server.py`. The rest are in `--help`:

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | none | Model path or Hugging Face repo |
| `--host` | `127.0.0.1` | Host to bind |
| `--port` | `8080` | Port to listen on |
| `--api-key` | none (or `LLMFORGE_API_KEY`) | Require `Authorization: Bearer <key>` on every endpoint except `/health`; required when `--host` is not loopback, and the server refuses to start without one there |
| `--allow-model` | none, repeatable | Also serve this model; requests naming a model that is neither `--model` nor listed here are rejected (400) instead of downloading it |
| `--adapter-path` | none | LoRA adapter weights/config |
| `--allowed-origins` | `*` | CORS origins, comma-separated |
| `--temp` | `0.0` | Default sampling temperature |
| `--top-p` | `1.0` | Default nucleus sampling top-p |
| `--top-k` | `0` | Default top-k (0 disables) |
| `--max-tokens` | `512` | Default max tokens per response |
| `--prompt-cache-size` | `10` | Distinct KV caches kept in memory |
| `--log-level` | `INFO` | Logging level |
