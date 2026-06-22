# fine-tuned-classifier

This repo contains a self-contained workflow for fine-tuning a small classifier model with Unsloth, exporting merged weights, converting to GGUF, quantizing, and creating an Ollama model.

## Repo layout

- `data/category_train.json`: shared static training dataset
- `fine-tuning/train_categories.py`: QLoRA training script
- `fine-tuning/export_merged.py`: merges the LoRA adapter into the base model
- `fine-tuning/Dockerfile`: training image with Unsloth and llama.cpp
- `docker-compose.yml`: local `unsloth`, `ollama`, and API services
- `fine-tuning/run-finetune-pipeline.ps1`: end-to-end training wrapper
- `api/main.py`: FastAPI service for Ollama-backed categorization

## Prerequisites

- Docker Desktop with NVIDIA GPU support enabled
- PowerShell

For Apple Silicon Macs (no NVIDIA GPU), see the "MLX Backend (Apple Silicon)"
section below for an MLX-native training/export path that doesn't require
Docker or CUDA.

## Build the training image

From the repo root:

```powershell
docker compose -f docker-compose.yml build unsloth
```

## Run the full pipeline

From the repo root:

```powershell
.\fine-tuning\run-finetune-pipeline.ps1 -ModelName our-house-qwen3-0.6b -BaseModel "Qwen/Qwen3-0.6B"
```

Train a parallel model that emits full category names instead of opaque codes:

```powershell
.\fine-tuning\run-finetune-pipeline-category-names.ps1 -ModelName our-house-qwen3-0.6b-category-names -BaseModel "Qwen/Qwen3-0.6B"
```

This wrapper will:

1. start the local `unsloth` and `ollama` containers
2. train the classifier
3. export merged weights
4. convert the merged model to `f16` GGUF
5. quantize the GGUF, default `Q4_K_M`
6. write `fine-tuning/outputs/<model-name>/Modelfile`
7. create the Ollama model

The default pipeline trains the model to emit opaque two-letter labels. The category-name pipeline keeps the same dataset and export flow, but trains the model to emit full category names such as `hvac` or `water heater`, and should use a distinct model name.

## Useful options

Use a different quantization:

```powershell
.\fine-tuning\run-finetune-pipeline.ps1 -ModelName our-house-qwen3-0.6b -BaseModel "Qwen/Qwen3-0.6B" -Quantization "Q5_K_M"
```

Use the main pipeline directly with explicit label mode selection:

```powershell
.\fine-tuning\run-finetune-pipeline.ps1 -ModelName our-house-qwen3-0.6b-category-names -BaseModel "Qwen/Qwen3-0.6B" -LabelMode category
```

## Outputs

The pipeline writes artifacts under:

- `fine-tuning/outputs/<model-name>/lora`
- `fine-tuning/outputs/<model-name>/merged`
- `fine-tuning/outputs/<model-name>/gguf`
- `fine-tuning/outputs/<model-name>/reports`

The final Ollama model is created with the same name you pass via `-ModelName`.

## Feedback Workflow

Stage user-reported misclassifications in:

- `data/user_feedback_candidates.json`

Each candidate can include:

- the reported question
- predicted category
- correct category
- a failure-pattern tag
- a proposed `group_id`
- a small paraphrase family for curated training additions

Trusted feedback candidates are merged automatically in memory when `fine-tuning/train_categories.py` runs.
Their `curated_training_examples` are injected into `train_records` after the grouped split, and their `suggested_eval_holdout_examples` are injected into `test_records` after the split.

If you want to persist the trusted feedback examples into the static training dataset ahead of time:

```powershell
python merge_feedback_candidates.py
```

## API

Install the API dependencies:

```powershell
pip install -r api/requirements.txt
```

Run the API from the repo root:

```powershell
uvicorn api.main:app --reload
```

The API expects Ollama to be reachable at `http://localhost:11434` by default. Override that with `OLLAMA_BASE_URL` if needed.

Run the API in Docker with Ollama:

```powershell
docker compose -f docker-compose.yml up -d --build ollama api
```

The `unsloth` training container is under the `training` profile, so a plain `docker compose up` starts the API-facing services without trying to launch the GPU training container.

Example request:

```json
{
  "model_name": "our-house-qwen3-0.6b",
  "question": "When did we replace the downstairs AC unit?"
}
```

Example response:

```json
{
  "model_name": "our-house-qwen3-0.6b",
  "question": "When did we replace the downstairs AC unit?",
  "code": "hv",
  "category": "hvac"
}
```

## Evaluation

Install the API dependencies, which now include `pytest`:

```powershell
pip install -r api/requirements.txt
```

With `ollama` and `api` running locally, execute the comparison suite:

```powershell
python -m pytest eval
```

The suite will:

1. enumerate every question in `eval/categorization_test_cases.json`
2. run each case against these scenarios:
   - fine-tuned with opaque short codes
   - logistic regression classifier
3. assert the predicted category matches the expected category
4. generate comparison reports with accuracy and timing at:
   - `eval/reports/categorization_comparison_report.json`
   - `eval/reports/categorization_comparison_report.md`

Useful options:

```powershell
python -m pytest eval --api-base-url http://localhost:8090 --think
python -m pytest eval --num-predict 8
```

## Logistic Regression

The `logistic_regression` experiment uses the same training data and trusted feedback flow as the fine-tuning pipeline, but trains a scikit-learn logistic regression classifier on local `sentence-transformers` embeddings.

To avoid Windows dependency issues, the training path runs inside Docker:

```powershell
.\logistic_regression\run-training.ps1
```

This builds the `logistic_regression` image and runs the trainer in a container. Artifacts are written to:

- `logistic_regression/outputs/classifier.joblib`
- `logistic_regression/outputs/classifier_metadata.json`
- `logistic_regression/outputs/reports`

The API `/classify` endpoint loads that saved classifier and uses the same sentence-transformer embedding model locally inside the API container.

## MLX Backend (Apple Silicon)

On Apple Silicon (M-series Macs), you can run both the fine-tuning pipeline and API inference natively using MLX (no Docker, no CUDA — Docker Desktop on Mac can't pass through Metal anyway).

### Native Training Pipeline
To run the native MLX training, fusing, and export pipeline on macOS:
```bash
./run_mlx_pipeline.sh our-house-qwen3-0.6b-mlx "Qwen/Qwen3-0.6B" code mlx
```
Args are positional, in order: model name, base model, label mode, serve-via (`ollama` or `mlx`) — all optional, defaulting to `our-house-qwen3-0.6b-mlx` / `Qwen/Qwen3-0.6B` / `code` / `ollama`. This wrapper sets up `.venv-mlx`, installs dependencies, then runs the actual pipeline.

To skip the setup and call the pipeline directly with named flags instead, use `fine-tuning/run-finetune-pipeline-mlx.sh --model-name <name> --base-model <hf-repo> --label-mode code|category --serve-via ollama|mlx --quantization Q4_K_M`.

### In-Process serving
Install the MLX-serving dependencies:
```bash
pip install -r api/requirements-mlx.txt
```

When submitting a request to the `/categorize` endpoint, set `"backend": "mlx"`. The API loads the MLX model once into memory and runs inference directly inside the FastAPI process rather than proxying to Ollama.

- **Performance**: In-process MLX serving is **~2.5x faster** than Ollama (post-warmup latency of ~80ms vs ~198ms) with extremely low latency variance.
- **Constrained Decoding**: When `"constrain_output": true` (default), the MLX path uses an in-process, trie-based logits processor to restrict next-token selection to only valid category codes or names and forces EOS immediately upon completion.

