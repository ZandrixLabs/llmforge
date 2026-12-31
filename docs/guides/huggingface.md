# Hugging Face models

Pass a Hugging Face model id anywhere a local path works. The
checkpoint downloads through `huggingface_hub` (safetensors weights,
config, tokenizer files) and is cached by the hub, so the second
load is offline. `HF_TOKEN` in the environment is honoured by the
hub for gated or private repos; without access a gated repo fails
with the hub's `GatedRepoError`, and an unknown id with
`RepositoryNotFoundError`. Nothing falls back silently.

```python
from llmforge import InferenceEngine

# Resident: the whole model in memory.
engine = InferenceEngine("Qwen/Qwen3-0.6B", device="cpu")

# Streamed: weights page in from disk under a float-GB budget.
engine = InferenceEngine(
    "Qwen/Qwen3-0.6B", device="cpu", memory_budget=0.65
)

# Pin a branch, tag or commit, as in transformers.
engine = InferenceEngine("Qwen/Qwen3-0.6B", revision="main")
```

The API server takes the same knobs:

```bash
llmforge server --model Qwen/Qwen3-0.6B --memory-budget 0.65 --device cpu
llmforge server --model ibm-granite/granite-3.1-1b-a400m-instruct \
    --memory-budget 2.0 --revision main
```

Tokenizer, chat template and EOS ids come from the checkpoint
itself: the tokenizer loads through transformers'
`AutoTokenizer`, and `generation_config.json` EOS ids are merged
into the config, so a model stops where its publisher intended.
Checkpoint Python code never runs unless you pass
`trust_remote_code=True` (code API) or `--trust-remote-code`
(server); `.py` files are not even downloaded without it.

Streaming today covers MoE experts for `granitemoe` and `olmoe`
and dense layers for `qwen2`, `qwen3` and `idefics3` (the
SmolVLM text decoder; its vision tower and connector stay
resident). Other families load resident and reject
`memory_budget` with a clear error naming the model type.
Verified on CPU with real checkpoints: Qwen3-0.6B and
Qwen2.5-0.5B-Instruct streamed answers match resident token for
token, and Granite MoE streams under `memory_budget=2.0`.
CUDA/MPS/TPU streaming is implemented but not yet verified on
real hardware.

## Images (image-text-to-text)

`idefics3` checkpoints — SmolVLM — accept images. Both
connection methods take OpenAI-style content parts:

```python
from llmforge import InferenceEngine

engine = InferenceEngine(
    "HuggingFaceTB/SmolVLM-256M-Instruct", device="cpu"
)
answer = engine.chat(
    [{"role": "user", "content": [
        {"type": "image", "image": "cat.jpg"},
        {"type": "text", "text": "What is in this image?"},
    ]}],
    max_tokens=64, temperature=0,
)
```

`image` can be a local path, a PIL image, raw bytes or a data
URI. The API server takes the same parts in chat completions,
with `image_url` holding a data URI
(`data:image/png;base64,...`). Remote http(s) image URLs are
refused rather than fetched — that is a deliberate SSRF guard,
not a missing feature we forgot to mention. Image requests skip
the server's prompt cache and batching, because two different
pictures produce identical prompt token ids.

Preprocessing follows the checkpoint's
`preprocessor_config.json`: the image is resized, split into
tiles plus one global tile, and normalized the way the model was
trained. On CPU that is the slow part — SmolVLM-256M took about
25 seconds for a 1024x512 image (9 tiles) on our test machine,
most of it in the vision encoder. Text-only chat on the same
model is unchanged.

Verified on CPU with `HuggingFaceTB/SmolVLM-256M-Instruct`: a
red circle on white, "Describe this image in one short
sentence.", greedy — llmforge and transformers both answer
"In this image there is a red circle.", resident and streamed
(`memory_budget=0.6`) alike, through the code API and the HTTP
server. Other VLM families (`qwen2_vl`, `gemma3`, `pixtral`,
...) still run text-only, and sending them an image is a clear
error naming the model type; the image is never silently
dropped. CUDA/MPS/TPU vision is implemented through the same
device placement as text but not yet verified on real hardware.

## Which model types work

llmforge is a text-generation engine. Against the transformers
pipeline taxonomy, honestly:

| Task | Today |
|---|---|
| text-generation / chat | Yes, resident and (for the families above) streamed |
| image-text-to-text (VLM) | Yes for `idefics3` (SmolVLM, verified above), resident and streamed. Other families (`qwen2_vl`, `gemma3`, `pixtral`, ...) run text-only and refuse images with a clear error |
| image-to-text (captioning) | No (`blip` and similar are unsupported) |
| automatic-speech-recognition | No (`whisper`, `wav2vec2` unsupported) |
| text-to-speech / text-to-audio | No (`vits`, `speecht5` unsupported) |
| speech-to-speech / audio-text-to-text | No |
| embeddings / feature-extraction | No dedicated API yet |

Unsupported model types fail at load with
`ValueError: Model type <type> not supported.` rather than
half-loading. Multimodal support is landing in stages — vision
first (this page), then speech-to-text — and this page will say
so when each stage actually works, with the checkpoint it was
verified on.
