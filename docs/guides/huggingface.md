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
and dense layers for `qwen2` and `qwen3`. Other families load
resident and reject `memory_budget` with a clear error naming the
model type. Verified on CPU with real checkpoints: Qwen3-0.6B and
Qwen2.5-0.5B-Instruct streamed answers match resident token for
token, and Granite MoE streams under `memory_budget=2.0`.
CUDA/MPS/TPU streaming is implemented but not yet verified on
real hardware.

## Which model types work

llmforge is a text-generation engine. Against the transformers
pipeline taxonomy, honestly:

| Task | Today |
|---|---|
| text-generation / chat | Yes, resident and (for the families above) streamed |
| image-text-to-text (VLM) | Text side only: `qwen2_vl`, `gemma3`, `pixtral` and similar modules drop the vision tower and run the language model. Images are not accepted yet |
| image-to-text (captioning) | No (`blip` and similar are unsupported) |
| automatic-speech-recognition | No (`whisper`, `wav2vec2` unsupported) |
| text-to-speech / text-to-audio | No (`vits`, `speecht5` unsupported) |
| speech-to-speech / audio-text-to-text | No |
| embeddings / feature-extraction | No dedicated API yet |

Unsupported model types fail at load with
`ValueError: Model type <type> not supported.` rather than
half-loading. Multimodal support is planned in stages — vision
input for the VLM language models first, then speech-to-text —
and this page will say so when each stage actually works, with
the checkpoint it was verified on.
