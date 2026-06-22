#!/usr/bin/env bash
# run-finetune-pipeline-mlx.sh
#
# Bare-metal Mac equivalent of run-finetune-pipeline.ps1, for Apple Silicon
# (M1/M2/M3/M4/M5) using MLX instead of Unsloth/bitsandbytes/CUDA. No
# Docker, no GPU passthrough — everything runs directly in a Python venv on
# the host, since Docker Desktop on Mac cannot pass through Metal anyway.
#
# Usage:
#   chmod +x fine-tuning/run-finetune-pipeline-mlx.sh
#   ./fine-tuning/run-finetune-pipeline-mlx.sh \
#       --model-name our-house-qwen3-0.6b-mlx \
#       --base-model "Qwen/Qwen3-0.6B" \
#       --label-mode code \
#       --serve-via ollama \
#       --quantization Q4_K_M
#
# Prerequisites (one-time):
#   python3 -m venv .venv-mlx
#   source .venv-mlx/bin/activate
#   pip install -r fine-tuning/requirements-mlx.txt
#
# If --serve-via ollama, you also need `llama-quantize` on PATH (build
# llama.cpp locally, e.g. `brew install llama.cpp` or build from source) and
# the Ollama server running locally (already confirmed working on this Mac
# per ollama_verification_log.txt — see MLX_ENABLEMENT.md).

set -euo pipefail

MODEL_NAME=""
BASE_MODEL="Qwen/Qwen3-0.6B"
LABEL_MODE="code"
SERVE_VIA="ollama"   # "ollama" or "mlx"
QUANTIZATION="Q4_K_M"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    --base-model) BASE_MODEL="$2"; shift 2 ;;
    --label-mode) LABEL_MODE="$2"; shift 2 ;;
    --serve-via) SERVE_VIA="$2"; shift 2 ;;
    --quantization) QUANTIZATION="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$MODEL_NAME" ]]; then
  echo "Usage: $0 --model-name <name> [--base-model <hf-repo>] [--label-mode code|category] [--serve-via ollama|mlx] [--quantization Q4_K_M]" >&2
  exit 1
fi

if [[ "$SERVE_VIA" != "ollama" && "$SERVE_VIA" != "mlx" ]]; then
  echo "--serve-via must be 'ollama' or 'mlx', got: $SERVE_VIA" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUTPUT_DIR="$SCRIPT_DIR/outputs/$MODEL_NAME"

echo "Running MLX fine-tuning pipeline for $MODEL_NAME"
echo "Base model: $BASE_MODEL"
echo "Label mode: $LABEL_MODE"
echo "Serve via:  $SERVE_VIA"
echo "Output dir: $OUTPUT_DIR"

cd "$REPO_ROOT"

echo ""
echo "Step 1: train LoRA adapter with mlx_lm.lora"
python3 "$SCRIPT_DIR/train_categories_mlx.py" \
  --base-model "$BASE_MODEL" \
  --data-path "$REPO_ROOT/data/category_train.json" \
  --output-dir "$OUTPUT_DIR" \
  --label-mode "$LABEL_MODE"

echo ""
if [[ "$SERVE_VIA" == "ollama" ]]; then
  echo "Step 2: fuse adapter, then export GGUF via llama.cpp's convert_hf_to_gguf.py"
  python3 "$SCRIPT_DIR/export_merged_mlx.py" \
    --output-dir "$OUTPUT_DIR" \
    --export-gguf \
    --gguf-filename "$MODEL_NAME-f16.gguf"

  GGUF_DIR="$OUTPUT_DIR/gguf"
  F16_GGUF="$GGUF_DIR/$MODEL_NAME-f16.gguf"
  QUANT_SUFFIX="$(echo "$QUANTIZATION" | tr '[:upper:]' '[:lower:]')"
  QUANTIZED_GGUF="$GGUF_DIR/$MODEL_NAME-$QUANT_SUFFIX.gguf"

  echo ""
  echo "Step 3: quantize GGUF ($QUANTIZATION)"
  if ! command -v llama-quantize >/dev/null 2>&1; then
    echo "llama-quantize not found on PATH. Install llama.cpp (e.g. 'brew install llama.cpp')" >&2
    echo "or build it from source, then re-run quantization manually:" >&2
    echo "  llama-quantize $F16_GGUF $QUANTIZED_GGUF $QUANTIZATION" >&2
    exit 1
  fi
  llama-quantize "$F16_GGUF" "$QUANTIZED_GGUF" "$QUANTIZATION"

  echo ""
  echo "Step 4: write Modelfile and register with Ollama"
  MODELFILE_PATH="$OUTPUT_DIR/Modelfile"
  cat > "$MODELFILE_PATH" <<EOF_MODELFILE
FROM ./gguf/$MODEL_NAME-$QUANT_SUFFIX.gguf

PARAMETER temperature 0
EOF_MODELFILE

  (cd "$OUTPUT_DIR" && ollama create "$MODEL_NAME" -f "$MODELFILE_PATH")

  echo ""
  echo "Done. Model '$MODEL_NAME' is registered with Ollama."
  echo "Test it via the API the same way as the CUDA-trained models:"
  echo "  curl -s http://localhost:8000/categorize -X POST -H 'Content-Type: application/json' \\"
  echo "    -d '{\"model_name\": \"$MODEL_NAME\", \"question\": \"When did we replace the downstairs AC unit?\"}'"
else
  echo "Step 2: fuse adapter into a standalone MLX model directory"
  python3 "$SCRIPT_DIR/export_merged_mlx.py" --output-dir "$OUTPUT_DIR"

  echo ""
  echo "Done. Fused MLX model is at: $OUTPUT_DIR/merged_mlx"
  echo "This is not yet wired into api/main.py (which currently only proxies to Ollama)."
  echo "See MLX_ENABLEMENT.md punch list item 7 for adding a direct mlx_lm serving path."
fi

echo ""
echo "Reports (metrics, predictions, splits) are at: $OUTPUT_DIR/reports"
