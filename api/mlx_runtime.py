"""In-process MLX serving for the category classifier.

Loads an MLX model directory once and keeps it resident in memory for the
life of the API process, instead of either (a) shelling out to
`mlx_lm.generate` per call -- which `fine-tuning/benchmark_mlx_vs_ollama.py`
showed costs a fixed ~2.4s of process-startup/model-load overhead on every
single request -- or (b) proxying to Ollama over HTTP.

Important, and easy to get wrong: this calls `mlx_lm`'s `stream_generate`
with the RAW prompt string, with no chat template applied. That matches
exactly how `fine-tuning/train_categories_mlx.py` trains and evaluates this
model: plain concatenated text ("...Question: ...\\nCode:" + label + eos),
no `<|im_start|>`/`<|im_end|>` role wrapping anywhere. The `mlx_lm.generate`
CLI and Ollama's `/api/generate` (when not given `"raw": true`) both apply
the tokenizer's/model's chat template by default, which feeds the model a
differently-shaped prompt than anything it was ever trained on. Do not
"fix" this by adding `tokenizer.apply_chat_template(...)` here -- that
would make it diverge from training, not match it.
"""

import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
FINE_TUNING_OUTPUTS_DIR = REPO_ROOT / "fine-tuning" / "outputs"

# Checked in order; the pipeline produces merged_mlx_q4 only if you've run
# `mlx_lm.convert -q` yourself (see MLX_ENABLEMENT.md), otherwise it falls
# back to the fp16 merged_mlx the pipeline always writes.
_MODEL_DIR_CANDIDATES = ("merged_mlx_q4", "merged_mlx")


class MlxGenerationResult(BaseModel):
    text: str
    prompt_tokens: int
    prompt_tok_per_s: float
    generation_tokens: int
    generation_tok_per_s: float
    peak_memory_gb: float
    load_ms: Optional[float] = None


class _LoadedMlxModel:
    __slots__ = ("model", "tokenizer", "lock", "trie_cache")

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        # Serializes generate calls into this model. There's one GPU, so
        # there's no throughput to gain from concurrent calls, and mlx's
        # Metal command-queue/KV-cache state isn't documented as safe for
        # concurrent stream_generate() calls against the same model object.
        self.lock = threading.Lock()
        self.trie_cache = {}


_model_cache: dict[str, _LoadedMlxModel] = {}
_cache_lock = threading.Lock()


def resolve_mlx_model_dir(model_name: str) -> Path:
    model_root = FINE_TUNING_OUTPUTS_DIR / model_name
    for candidate in _MODEL_DIR_CANDIDATES:
        candidate_dir = model_root / candidate
        if candidate_dir.exists():
            return candidate_dir
    raise HTTPException(
        status_code=404,
        detail=(
            f"No MLX model directory found for '{model_name}'. Looked for: "
            + ", ".join(str(model_root / c) for c in _MODEL_DIR_CANDIDATES)
        ),
    )


def _load_model(model_name: str) -> _LoadedMlxModel:
    try:
        from mlx_lm import load as mlx_load
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "mlx-lm is not installed in this environment. Install it with "
                "`pip install -r api/requirements-mlx.txt` (Apple Silicon only) "
                "to use backend='mlx'."
            ),
        ) from exc

    model_dir = resolve_mlx_model_dir(model_name)
    load_start = time.perf_counter()
    model, tokenizer = mlx_load(str(model_dir))
    load_ms = (time.perf_counter() - load_start) * 1000
    print(f"[mlx_runtime] Loaded '{model_name}' from {model_dir} in {load_ms:.0f}ms")
    return _LoadedMlxModel(model, tokenizer)


def get_or_load_model(model_name: str) -> _LoadedMlxModel:
    """Returns the cached resident model, loading it on first use.

    Loading happens at most once per model_name per process: the first
    request for a given model pays the load cost, every request after that
    (here or in any other request) reuses the already-resident model.
    """
    cached = _model_cache.get(model_name)
    if cached is not None:
        return cached

    with _cache_lock:
        cached = _model_cache.get(model_name)
        if cached is not None:
            return cached
        loaded = _load_model(model_name)
        _model_cache[model_name] = loaded
        return loaded


class EnumConstrainedLogitsProcessor:
    """Logits processor that restricts the generated tokens to only valid paths in a token trie.

    Forces the next token to be the EOS token once a complete valid value is reached.
    """
    def __init__(self, trie: dict, eos_token_id: int):
        self.trie = trie
        self.eos_token_id = eos_token_id

    def __call__(self, tokens: "mlx.core.array", logits: "mlx.core.array") -> "mlx.core.array":
        import mlx.core as mx
        # tokens contains [last_prompt_token, gen_token_1, gen_token_2, ...]
        # The generated tokens so far are tokens[1:]
        gen_tokens = tokens.tolist()[1:]

        curr = self.trie
        for tok in gen_tokens:
            if tok in curr:
                curr = curr[tok]
            else:
                # Diverged: force EOS
                vocab_size = logits.shape[-1]
                mask = mx.zeros((vocab_size,), dtype=mx.bool_)
                mask[self.eos_token_id] = True
                return mx.where(mask, logits, -float("inf"))

        if None in curr:
            allowed = [self.eos_token_id]
        else:
            allowed = [tok for tok in curr.keys() if tok is not None]
            if not allowed:
                allowed = [self.eos_token_id]

        vocab_size = logits.shape[-1]
        mask = mx.zeros((vocab_size,), dtype=mx.bool_)
        mask[mx.array(allowed)] = True
        return mx.where(mask, logits, -float("inf"))


def build_trie(tokenizer, label_mode: str) -> dict:
    from domain.categories import CATEGORY_OUTPUT_CODES
    from handlers.prompt_handler import PromptHandler

    # We construct a mock real prompt so that the tokenizer tokenizes the
    # target suffix under the exact same boundary context (preceding text/newlines).
    real_prompt = PromptHandler.create_categorize_query_prompt(
        "x", CATEGORY_OUTPUT_CODES, label_mode=label_mode
    )

    # Use the same add_special_tokens logic as mlx_lm does in stream_generate
    add_special_tokens = tokenizer.bos_token is None or not real_prompt.startswith(
        tokenizer.bos_token
    )
    prefix_tokens = tokenizer.encode(real_prompt, add_special_tokens=add_special_tokens)
    prefix_len = len(prefix_tokens)

    if label_mode == "category":
        candidates = list(CATEGORY_OUTPUT_CODES.keys())
    else:
        candidates = list(CATEGORY_OUTPUT_CODES.values())

    trie = {}
    for item in candidates:
        full_tokens = tokenizer.encode(real_prompt + item, add_special_tokens=add_special_tokens)
        suffix_tokens = full_tokens[prefix_len:]

        curr = trie
        for tok in suffix_tokens:
            if tok not in curr:
                curr[tok] = {}
            curr = curr[tok]
        curr[None] = item
    return trie


def generate_sync(
    model_name: str,
    prompt: str,
    max_tokens: int,
    constrain_output: bool = False,
    label_mode: str = "code",
) -> MlxGenerationResult:
    """Blocking generation call.

    This does real CPU/Metal work and should be called from async code via
    `starlette.concurrency.run_in_threadpool`, not awaited directly.
    """
    from mlx_lm.generate import stream_generate

    loaded = get_or_load_model(model_name)
    with loaded.lock:
        logits_processors = None
        if constrain_output:
            trie = loaded.trie_cache.get(label_mode)
            if trie is None:
                trie = build_trie(loaded.tokenizer, label_mode)
                loaded.trie_cache[label_mode] = trie
            logits_processors = [
                EnumConstrainedLogitsProcessor(trie, loaded.tokenizer.eos_token_id)
            ]

        text = ""
        response = None
        for response in stream_generate(
            loaded.model,
            loaded.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            logits_processors=logits_processors,
        ):
            text += response.text

        if response is None:
            raise HTTPException(status_code=500, detail="mlx_lm produced no output for this prompt.")

        return MlxGenerationResult(
            text=text,
            prompt_tokens=response.prompt_tokens,
            prompt_tok_per_s=response.prompt_tps,
            generation_tokens=response.generation_tokens,
            generation_tok_per_s=response.generation_tps,
            peak_memory_gb=response.peak_memory,
        )


def preload(model_name: str) -> None:
    """Eagerly load a model so the first real request doesn't pay the load
    cost. Call from a FastAPI startup hook if MLX_PRELOAD_MODEL is set."""
    get_or_load_model(model_name)
