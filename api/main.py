import json
import os
import sys
from pathlib import Path
from time import perf_counter

import httpx
import joblib
from fastapi import FastAPI, HTTPException
from sentence_transformers import SentenceTransformer
from starlette.concurrency import run_in_threadpool


REPO_ROOT = Path(__file__).resolve().parent.parent
FINE_TUNING_ROOT = REPO_ROOT / "fine-tuning"
if str(FINE_TUNING_ROOT) not in sys.path:
    sys.path.insert(0, str(FINE_TUNING_ROOT))

from domain.categories import CATEGORY_OUTPUT_CODES
from handlers.prompt_handler import PromptHandler
from api.models import (
    AvailableModel,
    AvailableModelsResponse,
    ClassifyQuestionRequest,
    ClassifyQuestionResponse,
    CategorizeQuestionRequest,
    CategorizeQuestionResponse,
)
from api import mlx_runtime


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# Optional: name of a model to eagerly load into the MLX runtime at startup,
# so the first backend='mlx' request doesn't pay the (multi-second) model
# load cost. Leave unset to load lazily on first use instead.
MLX_PRELOAD_MODEL = os.getenv("MLX_PRELOAD_MODEL")
LOGISTIC_REGRESSION_OUTPUT_DIR = Path(
    os.getenv("LOGISTIC_REGRESSION_OUTPUT_DIR", str(REPO_ROOT / "logistic_regression" / "outputs"))
)
LOGISTIC_REGRESSION_MODEL_PATH = LOGISTIC_REGRESSION_OUTPUT_DIR / "classifier.joblib"
LOGISTIC_REGRESSION_METADATA_PATH = LOGISTIC_REGRESSION_OUTPUT_DIR / "classifier_metadata.json"
OUTPUT_CODE_TO_CATEGORY = {
    code: category for category, code in CATEGORY_OUTPUT_CODES.items()
}
VALID_CATEGORIES = set(CATEGORY_OUTPUT_CODES)

app = FastAPI(title="Question Categorization API", version="1.0.0")
_classifier_cache: dict[str, object] | None = None
_embedder_cache: dict[str, SentenceTransformer] = {}


def nanos_to_ms(value: object) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    return round(float(value) / 1_000_000, 2)


def load_classifier_artifacts() -> dict[str, object]:
    global _classifier_cache
    if _classifier_cache is not None:
        return _classifier_cache

    if not LOGISTIC_REGRESSION_MODEL_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"Logistic regression classifier artifact was not found at "
                f"{LOGISTIC_REGRESSION_MODEL_PATH}."
            ),
        )
    if not LOGISTIC_REGRESSION_METADATA_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"Logistic regression classifier metadata was not found at "
                f"{LOGISTIC_REGRESSION_METADATA_PATH}."
            ),
        )

    stored_payload = joblib.load(LOGISTIC_REGRESSION_MODEL_PATH)
    classifier = stored_payload.get("classifier") if isinstance(stored_payload, dict) else None
    if classifier is None:
        raise HTTPException(
            status_code=500,
            detail="Saved logistic regression classifier artifact is missing the classifier object.",
        )

    metadata_payload = json.loads(LOGISTIC_REGRESSION_METADATA_PATH.read_text(encoding="utf-8"))
    _classifier_cache = {
        "classifier": classifier,
        "metadata": metadata_payload,
    }
    return _classifier_cache


def load_sentence_embedder(model_name: str) -> SentenceTransformer:
    cached = _embedder_cache.get(model_name)
    if cached is not None:
        return cached

    embedder = SentenceTransformer(model_name)
    _embedder_cache[model_name] = embedder
    return embedder


def warm_logistic_regression_runtime() -> None:
    if not LOGISTIC_REGRESSION_MODEL_PATH.exists() or not LOGISTIC_REGRESSION_METADATA_PATH.exists():
        return

    artifacts = load_classifier_artifacts()
    metadata = artifacts["metadata"]
    embedding_model = str(metadata.get("embedding_model", ""))
    if not embedding_model:
        return

    # Force the sentence-transformer model to load and run one encode pass up front.
    encode_questions_with_embedder(["startup warmup"], embedding_model)


def encode_questions_with_embedder(
    questions: list[str],
    embedding_model: str,
) -> list[list[float]]:
    if not questions:
        return []

    embedder = load_sentence_embedder(embedding_model)
    embeddings = embedder.encode(
        questions,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=False,
        normalize_embeddings=True,
    )
    return [list(vector) for vector in embeddings]


def normalize_code_prediction(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return cleaned

    first_token = cleaned.split()[0].rstrip(":").strip().upper()
    return first_token


def normalize_category_prediction(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return cleaned

    return cleaned.splitlines()[0].strip().rstrip(":").lower()


def build_category_enum_schema(label_mode: str) -> dict:
    """JSON schema constraining the model's output to exactly one valid
    category code/name. Passed as Ollama's `format` field, which compiles
    it into a grammar internally (GBNF-equivalent constrained decoding)
    so the model literally cannot emit a category outside this list --
    eliminates the "invents a new category" failure mode at the decoding
    level rather than relying on training alone to prevent it."""
    if label_mode == "category":
        values = sorted(VALID_CATEGORIES)
    else:
        values = sorted(set(CATEGORY_OUTPUT_CODES.values()))
    return {"type": "string", "enum": values}


def extract_constrained_prediction(raw_response: str, label_mode: str) -> tuple[str | None, str | None]:
    """Parse a grammar-constrained Ollama response.

    When `format` is set to an enum schema, Ollama's `response` field is a
    JSON-encoded string (e.g. '"AC"'), not free text with a trailing
    'Code:'/'Category:' marker. Returns (None, None) on any parse issue so
    the caller can fall back to extract_prediction().
    """
    try:
        value = json.loads(raw_response.strip())
    except (ValueError, AttributeError):
        return None, None
    if not isinstance(value, str):
        return None, None

    if label_mode == "category":
        if value not in VALID_CATEGORIES:
            return None, None
        return value, CATEGORY_OUTPUT_CODES[value]

    category = OUTPUT_CODE_TO_CATEGORY.get(value)
    if category is None:
        return None, value
    return category, value


def extract_prediction(raw_response: str, label_mode: str) -> tuple[str | None, str | None]:
    marker = "Category:" if label_mode == "category" else "Code:"
    response_suffix = raw_response.split(marker)[-1].strip()

    if label_mode == "category":
        category = normalize_category_prediction(response_suffix)
        if category not in VALID_CATEGORIES:
            return None, None
        return category, CATEGORY_OUTPUT_CODES[category]

    code = normalize_code_prediction(response_suffix)
    category = OUTPUT_CODE_TO_CATEGORY.get(code)
    if category is None:
        return None, code
    return category, code


@app.on_event("startup")
async def startup_event() -> None:
    warm_logistic_regression_runtime()
    if MLX_PRELOAD_MODEL:
        await run_in_threadpool(mlx_runtime.preload, MLX_PRELOAD_MODEL)


@app.get("/models", response_model=AvailableModelsResponse)
async def list_models() -> AvailableModelsResponse:
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        raise HTTPException(status_code=502, detail=f"Ollama request failed: {detail}") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Unable to reach Ollama: {exc}") from exc

    models = response.json().get("models", [])
    return AvailableModelsResponse(
        models=[
            AvailableModel(
                name=model.get("name", ""),
                size=model.get("size"),
                modified_at=model.get("modified_at"),
            )
            for model in models
        ]
    )


@app.post("/categorize", response_model=CategorizeQuestionResponse)
async def categorize_question(
    request: CategorizeQuestionRequest,
) -> CategorizeQuestionResponse:
    prompt = PromptHandler.create_categorize_query_prompt(
        request.question,
        CATEGORY_OUTPUT_CODES,
        label_mode=request.label_mode,
    )

    if request.backend == "mlx":
        return await categorize_with_mlx(request, prompt)

    effective_num_predict = request.num_predict
    payload = {
        "model": request.model_name,
        "prompt": prompt,
        "stream": False,
        "think": request.think,
        "options": {
            "temperature": 0,
            "num_predict": effective_num_predict,
        },
    }

    if request.constrain_output:
        payload["format"] = build_category_enum_schema(request.label_mode)
        # The constrained output is JSON-quoted (e.g. '"AC"'), so it needs a
        # couple more tokens of headroom than the bare label would. The
        # grammar itself still forces an early stop once a valid value is
        # complete -- this only raises the ceiling, it doesn't pad the output.
        effective_num_predict = max(request.num_predict, 16)
        payload["options"]["num_predict"] = effective_num_predict

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload)
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        if exc.response is not None:
            try:
                error_message = exc.response.json().get("error", detail)
            except ValueError:
                error_message = detail

            if exc.response.status_code == 404 and "not found" in error_message.lower():
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"Ollama model '{request.model_name}' was not found in the configured "
                        f"Ollama instance at {OLLAMA_BASE_URL}."
                    ),
                ) from exc

        raise HTTPException(status_code=502, detail=f"Ollama request failed: {detail}") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Unable to reach Ollama: {exc}") from exc

    ollama_response = response.json()
    raw_response = ollama_response.get("response", "")

    category, code = (None, None)
    if request.constrain_output:
        category, code = extract_constrained_prediction(raw_response, request.label_mode)
    if category is None:
        # Either constrain_output was off, or (defensively) the constrained
        # parse failed for some reason -- fall back to the original
        # marker-stripping parser, which also handles unconstrained free text.
        category, code = extract_prediction(raw_response, request.label_mode)
    if category is None:
        invalid_value = code if request.label_mode == "code" else raw_response.strip()
        detail_prefix = (
            "Ollama returned an unknown category name"
            if request.label_mode == "category"
            else "Ollama returned an unknown category code"
        )
        raise HTTPException(
            status_code=422,
            detail=(
                f"{detail_prefix} {invalid_value!r} "
                f"from response {raw_response!r}"
            ),
        )

    return CategorizeQuestionResponse(
        model_name=request.model_name,
        question=request.question,
        code=code,
        category=category,
        backend="ollama",
        ollama_total_duration_ms=nanos_to_ms(ollama_response.get("total_duration")),
        ollama_load_duration_ms=nanos_to_ms(ollama_response.get("load_duration")),
        ollama_prompt_eval_duration_ms=nanos_to_ms(ollama_response.get("prompt_eval_duration")),
        ollama_eval_duration_ms=nanos_to_ms(ollama_response.get("eval_duration")),
    )


async def categorize_with_mlx(
    request: CategorizeQuestionRequest,
    prompt: str,
) -> CategorizeQuestionResponse:
    """backend='mlx' path: in-process generation via api/mlx_runtime.py.

    Note `prompt` here is the same raw, non-chat-templated string used for
    the ollama path -- this is intentional, see mlx_runtime.py's module
    docstring for why a chat template must NOT be applied.
    """
    mlx_start = perf_counter()
    effective_num_predict = request.num_predict
    if request.constrain_output:
        effective_num_predict = max(effective_num_predict, 16)

    try:
        result = await run_in_threadpool(
            mlx_runtime.generate_sync,
            request.model_name,
            prompt,
            effective_num_predict,
            request.constrain_output,
            request.label_mode,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"MLX generation failed: {exc}") from exc
    mlx_total_duration_ms = round((perf_counter() - mlx_start) * 1000, 2)

    category, code = (None, None)
    if request.constrain_output:
        val = result.text.strip()
        if request.label_mode == "category":
            if val in VALID_CATEGORIES:
                category, code = val, CATEGORY_OUTPUT_CODES[val]
        else:
            category = OUTPUT_CODE_TO_CATEGORY.get(val)
            if category is not None:
                code = val

    if category is None:
        category, code = extract_prediction(result.text, request.label_mode)
    if category is None:
        invalid_value = code if request.label_mode == "code" else result.text.strip()
        detail_prefix = (
            "MLX returned an unknown category name"
            if request.label_mode == "category"
            else "MLX returned an unknown category code"
        )
        raise HTTPException(
            status_code=422,
            detail=(
                f"{detail_prefix} {invalid_value!r} "
                f"from response {result.text!r}"
            ),
        )

    return CategorizeQuestionResponse(
        model_name=request.model_name,
        question=request.question,
        code=code,
        category=category,
        backend="mlx",
        mlx_prompt_tokens=result.prompt_tokens,
        mlx_prompt_tok_per_s=round(result.prompt_tok_per_s, 2),
        mlx_generation_tokens=result.generation_tokens,
        mlx_generation_tok_per_s=round(result.generation_tok_per_s, 2),
        mlx_peak_memory_gb=round(result.peak_memory_gb, 4),
        mlx_total_duration_ms=mlx_total_duration_ms,
    )


@app.post("/classify", response_model=ClassifyQuestionResponse)
async def classify_question(
    request: ClassifyQuestionRequest,
) -> ClassifyQuestionResponse:
    classify_start = perf_counter()

    artifacts_start = perf_counter()
    artifacts = load_classifier_artifacts()
    artifacts_load_duration_ms = round((perf_counter() - artifacts_start) * 1000, 2)
    classifier = artifacts["classifier"]
    metadata = artifacts["metadata"]
    embedding_model = str(metadata.get("embedding_model", ""))
    if not embedding_model:
        raise HTTPException(
            status_code=500,
            detail="Saved logistic regression classifier metadata is missing the embedding model.",
        )

    embedding_start = perf_counter()
    embeddings = encode_questions_with_embedder([request.question], embedding_model)
    embedding_duration_ms = round((perf_counter() - embedding_start) * 1000, 2)

    classifier_predict_start = perf_counter()
    prediction = classifier.predict(embeddings)[0]
    classifier_predict_duration_ms = round(
        (perf_counter() - classifier_predict_start) * 1000, 2
    )

    classifier_predict_proba_start = perf_counter()
    probabilities = classifier.predict_proba(embeddings)[0]
    classifier_predict_proba_duration_ms = round(
        (perf_counter() - classifier_predict_proba_start) * 1000, 2
    )
    class_names = list(classifier.classes_)
    category_probabilities = {
        str(category_name): round(float(probability), 4)
        for category_name, probability in zip(class_names, probabilities)
    }
    max_index = max(range(len(probabilities)), key=lambda index: probabilities[index])
    category = str(prediction)
    code = CATEGORY_OUTPUT_CODES.get(category)
    if code is None:
        raise HTTPException(
            status_code=500,
            detail=f"Predicted category {category!r} is not a known category.",
        )

    return ClassifyQuestionResponse(
        question=request.question,
        category=category,
        code=code,
        confidence=round(float(probabilities[max_index]), 4),
        category_probabilities=category_probabilities,
        embedding_model=embedding_model,
        total_classify_duration_ms=round((perf_counter() - classify_start) * 1000, 2),
        artifacts_load_duration_ms=artifacts_load_duration_ms,
        embedding_duration_ms=embedding_duration_ms,
        classifier_predict_duration_ms=classifier_predict_duration_ms,
        classifier_predict_proba_duration_ms=classifier_predict_proba_duration_ms,
    )
