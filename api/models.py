from typing import Literal

from pydantic import BaseModel, Field


class CategorizeQuestionRequest(BaseModel):
    model_name: str = Field(..., min_length=1, description="Ollama model name to query")
    question: str = Field(..., min_length=1, description="Homeowner question to categorize")
    label_mode: Literal["code", "category"] = Field(
        default="code",
        description="Whether the target model was trained to emit opaque codes or full category names",
    )
    num_predict: int = Field(
        default=4,
        ge=1,
        description="Maximum number of tokens to generate for the category response",
    )
    think: bool = Field(
        default=False,
        description="Whether to allow the model to use thinking mode during generation",
    )
    backend: Literal["ollama", "mlx"] = Field(
        default="ollama",
        description=(
            "Inference backend to use. 'ollama' proxies to a running Ollama server (default, "
            "unchanged behavior). 'mlx' runs the model in-process via mlx-lm (Apple Silicon "
            "only, requires api/requirements-mlx.txt to be installed)."
        ),
    )
    constrain_output: bool = Field(
        default=True,
        description=(
            "When backend='ollama' or backend='mlx', constrain decoding to the valid "
            "category codes/names. For Ollama, this uses a JSON-schema enum compiled "
            "internally into a grammar. For MLX, this uses an in-process trie-based "
            "logits processor. The model literally cannot emit a category outside the "
            "known list."
        ),
    )


class CategorizeQuestionResponse(BaseModel):
    model_name: str
    question: str
    code: str
    category: str
    backend: Literal["ollama", "mlx"] = "ollama"
    ollama_total_duration_ms: float | None = None
    ollama_load_duration_ms: float | None = None
    ollama_prompt_eval_duration_ms: float | None = None
    ollama_eval_duration_ms: float | None = None
    mlx_prompt_tokens: int | None = None
    mlx_prompt_tok_per_s: float | None = None
    mlx_generation_tokens: int | None = None
    mlx_generation_tok_per_s: float | None = None
    mlx_peak_memory_gb: float | None = None
    mlx_total_duration_ms: float | None = None


class ClassifyQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Homeowner question to classify")


class ClassifyQuestionResponse(BaseModel):
    question: str
    category: str
    code: str
    confidence: float
    category_probabilities: dict[str, float]
    embedding_model: str
    total_classify_duration_ms: float | None = None
    artifacts_load_duration_ms: float | None = None
    embedding_duration_ms: float | None = None
    classifier_predict_duration_ms: float | None = None
    classifier_predict_proba_duration_ms: float | None = None


class AvailableModel(BaseModel):
    name: str
    size: int | None = None
    modified_at: str | None = None


class AvailableModelsResponse(BaseModel):
    models: list[AvailableModel]
