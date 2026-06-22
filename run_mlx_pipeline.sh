#!/usr/bin/env bash
# run_mlx_pipeline.sh
#
# One-shot runner: sets up the MLX venv, installs dependencies, sanity
# checks that training data is present, then runs the full MLX fine-tuning
# pipeline (train -> fuse -> GGUF export -> quantize -> ollama create).
#
# Run this on the Mac (M5 Max) from the repo root:
#   chmod +x run_mlx_pipeline.sh
#   ./run_mlx_pipeline.sh
#
# Everything is appended to mlx_pipeline_log.txt in this folder so Claude
# can read the results back in the next session. This actually trains a
# model against your real data/category_train.json — it is not a dry run.

set -uo pipefail

MODEL_NAME="${1:-our-house-qwen3-0.6b-mlx}"
BASE_MODEL="${2:-Qwen/Qwen3-0.6B}"
LABEL_MODE="${3:-code}"
SERVE_VIA="${4:-ollama}"

LOG_FILE="mlx_pipeline_log.txt"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

section() {
  echo "" | tee -a "$LOG_FILE"
  echo "=== $1 ===" | tee -a "$LOG_FILE"
}

echo "MLX pipeline run: $(date)" > "$LOG_FILE"
echo "Model name: $MODEL_NAME | Base model: $BASE_MODEL | Label mode: $LABEL_MODE | Serve via: $SERVE_VIA" | tee -a "$LOG_FILE"

section "Check training data is present"
if [[ ! -f "data/category_train.json" ]]; then
  echo "ERROR: data/category_train.json not found at $REPO_ROOT/data/category_train.json" | tee -a "$LOG_FILE"
  echo "This file is gitignored and must already exist locally before training can run." | tee -a "$LOG_FILE"
  echo "Aborting." | tee -a "$LOG_FILE"
  exit 1
fi
echo "Found data/category_train.json" | tee -a "$LOG_FILE"

section "Set up venv (.venv-mlx)"
if [[ ! -d ".venv-mlx" ]]; then
  python3 -m venv .venv-mlx 2>&1 | tee -a "$LOG_FILE"
fi
# shellcheck disable=SC1091
source .venv-mlx/bin/activate

section "Install MLX dependencies"
pip install --upgrade pip 2>&1 | tail -5 | tee -a "$LOG_FILE"
pip install -r fine-tuning/requirements-mlx.txt 2>&1 | tee -a "$LOG_FILE"

section "Confirm mlx / mlx-lm import successfully on this machine"
python3 -c "import mlx.core as mx; import mlx_lm; print('mlx OK, device:', mx.default_device())" 2>&1 | tee -a "$LOG_FILE"
MLX_IMPORT_STATUS=${PIPESTATUS[0]:-$?}
if [[ "$MLX_IMPORT_STATUS" -ne 0 ]]; then
  echo "mlx/mlx-lm failed to import. Stopping before training." | tee -a "$LOG_FILE"
  exit 1
fi

section "Check llama-quantize availability (only needed if --serve-via ollama)"
if command -v llama-quantize >/dev/null 2>&1; then
  echo "llama-quantize found: $(command -v llama-quantize)" | tee -a "$LOG_FILE"
else
  echo "llama-quantize NOT found on PATH." | tee -a "$LOG_FILE"
  if [[ "$SERVE_VIA" == "ollama" ]]; then
    echo "Install it before running with --serve-via ollama, e.g.: brew install llama.cpp" | tee -a "$LOG_FILE"
  fi
fi

section "Run the MLX fine-tuning pipeline"
chmod +x fine-tuning/run-finetune-pipeline-mlx.sh
./fine-tuning/run-finetune-pipeline-mlx.sh \
  --model-name "$MODEL_NAME" \
  --base-model "$BASE_MODEL" \
  --label-mode "$LABEL_MODE" \
  --serve-via "$SERVE_VIA" 2>&1 | tee -a "$LOG_FILE"
PIPELINE_STATUS=${PIPESTATUS[0]:-$?}

section "Metrics (if training completed)"
METRICS_FILE="fine-tuning/outputs/$MODEL_NAME/reports/metrics.json"
if [[ -f "$METRICS_FILE" ]]; then
  cat "$METRICS_FILE" | tee -a "$LOG_FILE"
else
  echo "No metrics.json found at $METRICS_FILE" | tee -a "$LOG_FILE"
fi

section "Done"
if [[ "$PIPELINE_STATUS" -eq 0 ]]; then
  echo "Pipeline completed successfully." | tee -a "$LOG_FILE"
else
  echo "Pipeline exited with status $PIPELINE_STATUS. See log above for the failing step." | tee -a "$LOG_FILE"
fi
echo "Full results written to: $REPO_ROOT/$LOG_FILE" | tee -a "$LOG_FILE"
echo "Share this file with Claude (or just say 'done') to continue." | tee -a "$LOG_FILE"
