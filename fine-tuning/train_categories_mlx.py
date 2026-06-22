"""MLX-native training path for the category classifier.

This is the Apple Silicon (M-series, including M5 Max) equivalent of
train_categories.py. It intentionally does NOT import unsloth, bitsandbytes,
trl, or torch — none of those have a working Metal/Apple Silicon backend.
Training is delegated to mlx-lm's own LoRA trainer (mlx_lm.lora), which has
its own model loading, LoRA implementation, and quantization, all native to
MLX.

Data preparation (split, feedback merge, prompt formatting) is pure Python
and is intentionally duplicated from train_categories.py rather than
imported from it, so that this script can run in a venv that never installs
the CUDA-only training stack.

Pipeline implemented by this script:
  1. Load + split data exactly like the CUDA path (same handlers, same seed
     behavior), merge trusted feedback candidates.
  2. Write {train,valid}.jsonl in mlx-lm's "text" dataset format into
     <output-dir>/mlx_data/.
  3. Convert the Hugging Face base model to MLX format (via `mlx_lm.convert`)
     if an MLX copy doesn't already exist at <output-dir>/base_mlx.
  4. Run `mlx_lm.lora` (as a subprocess, via `python -m mlx_lm.lora`) to
     train a LoRA adapter, saved to <output-dir>/lora.
  5. Load the base MLX model + adapter (no fuse needed for eval) and
     evaluate on the validation/test splits using the same accuracy/
     per-category metrics the CUDA path reports, so reports are comparable.

Run on the Mac itself (mlx requires Apple Silicon):
  pip install -r fine-tuning/requirements-mlx.txt
  python fine-tuning/train_categories_mlx.py \
      --base-model Qwen/Qwen3-0.6B \
      --output-dir fine-tuning/outputs/our-house-qwen3-0.6b-mlx

Note: mlx-lm's CLI flags are checked against mlx-lm==0.31.3. If a newer
mlx-lm version has renamed flags, run `python -m mlx_lm.lora --help` and
adjust LORA_TRAIN_ARGS below.
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domain.categories import CATEGORY_OUTPUT_CODES
from handlers.data_split_handler import DataSplitHandler
from handlers.prompt_handler import PromptHandler
from merge_feedback_candidates import (
    DEFAULT_FEEDBACK_PATH,
    append_unique_records,
    build_feedback_records,
    load_json,
)


BASE_MODEL = "Qwen/Qwen3-0.6B"
DATA_PATH = REPO_ROOT / "data" / "category_train.json"
MAX_SEQ_LENGTH = 512
OUTPUT_CODE_TO_CATEGORY = {code: category for category, code in CATEGORY_OUTPUT_CODES.items()}
VALID_CODES = set(OUTPUT_CODE_TO_CATEGORY)
VALID_CATEGORIES = set(CATEGORY_OUTPUT_CODES)


# ---------------------------------------------------------------------------
# Pure helper functions, duplicated (not imported) from train_categories.py
# so this script has zero dependency on torch/unsloth/trl.
# ---------------------------------------------------------------------------

def get_target_label(category, label_mode):
    if label_mode == "category":
        return category
    return CATEGORY_OUTPUT_CODES[category]


def format_example_text(question, category, eos_token, label_mode):
    prompt = PromptHandler.create_categorize_query_prompt(
        question, CATEGORY_OUTPUT_CODES, label_mode=label_mode
    )
    target = get_target_label(category, label_mode)
    return prompt + target + eos_token


def normalize_prediction(text):
    cleaned = text.strip()
    if not cleaned:
        return cleaned
    return cleaned.split()[0].rstrip(":").strip().upper()


def normalize_category_prediction(text):
    cleaned = text.strip()
    if not cleaned:
        return cleaned
    return cleaned.splitlines()[0].strip().rstrip(":").lower()


def parse_raw_prediction(text, label_mode):
    marker = "Category:" if label_mode == "category" else "Code:"
    raw_prediction = text.split(marker)[-1].strip()
    if label_mode == "category":
        return normalize_category_prediction(raw_prediction)
    return normalize_prediction(raw_prediction)


def is_invalid_prediction(predicted_label, label_mode):
    if label_mode == "category":
        return predicted_label not in VALID_CATEGORIES
    return predicted_label not in VALID_CODES


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(payload, file, ensure_ascii=True, indent=2)
        file.write("\n")


def write_jsonl(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for line in lines:
            file.write(json.dumps(line, ensure_ascii=True))
            file.write("\n")


def print_metrics_summary(report):
    validation_metrics = report["validation_metrics"]
    test_metrics = report["test_metrics"]

    print("Metrics summary:")
    print(
        "  Validation: "
        f"{validation_metrics['correct']}/{validation_metrics['examples']} "
        f"correct ({validation_metrics['accuracy']:.3f}), "
        f"invalid={validation_metrics['invalid_predictions']}"
    )
    print(
        "  Test: "
        f"{test_metrics['correct']}/{test_metrics['examples']} "
        f"correct ({test_metrics['accuracy']:.3f}), "
        f"invalid={test_metrics['invalid_predictions']}"
    )
    print(
        "  Feedback injections: "
        f"train={report['injected_feedback_training_examples']}, "
        f"test={report['injected_feedback_test_examples']}"
    )


# ---------------------------------------------------------------------------
# MLX-specific steps
# ---------------------------------------------------------------------------

def run_subprocess(command, step_name):
    print(f"--- {step_name} ---")
    print(" ".join(str(part) for part in command))
    result = subprocess.run(command)
    if result.returncode != 0:
        raise RuntimeError(f"{step_name} failed with exit code {result.returncode}")


def ensure_mlx_base_model(base_model, mlx_base_dir):
    """Convert the HF base model to MLX format once, cache under output-dir."""
    if mlx_base_dir.exists() and any(mlx_base_dir.iterdir()):
        print(f"Reusing existing MLX base model at {mlx_base_dir}")
        return

    run_subprocess(
        [
            sys.executable,
            "-m",
            "mlx_lm.convert",
            "--hf-path",
            base_model,
            "--mlx-path",
            str(mlx_base_dir),
        ],
        "Convert base model to MLX format",
    )


def write_lora_config(config_path, rank, dropout, scale):
    """mlx_lm.lora only exposes lora rank/dropout/scale via --config YAML."""
    import yaml

    config = {
        "lora_parameters": {
            "rank": rank,
            "dropout": dropout,
            "scale": scale,
        }
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file)


def run_mlx_lora_training(args, mlx_base_dir, mlx_data_dir, lora_dir, lora_config_path):
    command = [
        sys.executable,
        "-m",
        "mlx_lm.lora",
        "--model",
        str(mlx_base_dir),
        "--train",
        "--data",
        str(mlx_data_dir),
        "--adapter-path",
        str(lora_dir),
        "--config",
        str(lora_config_path),
        "--batch-size",
        str(args.batch_size),
        "--iters",
        str(args.iters),
        "--learning-rate",
        str(args.learning_rate),
        "--num-layers",
        str(args.num_layers),
        "--max-seq-length",
        str(MAX_SEQ_LENGTH),
        "--steps-per-eval",
        str(args.steps_per_eval),
        "--save-every",
        str(args.save_every),
        "--seed",
        str(args.seed),
    ]
    run_subprocess(command, "Train LoRA adapter with mlx_lm.lora")


def predict_category_mlx(model, tokenizer, question, label_mode):
    from mlx_lm import generate

    prompt = PromptHandler.create_categorize_query_prompt(
        question, CATEGORY_OUTPUT_CODES, label_mode=label_mode
    )
    text = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=8,
        verbose=False,
    )
    return parse_raw_prediction(text, label_mode)


def evaluate_split(model, tokenizer, records, label_mode):
    predictions = []
    correct = 0
    invalid = 0
    per_category = Counter()
    per_category_correct = Counter()

    for record in records:
        predicted_label = predict_category_mlx(model, tokenizer, record["question"], label_mode)
        expected = record["category"]
        expected_label = get_target_label(expected, label_mode)
        predicted_category = (
            predicted_label if label_mode == "category" else OUTPUT_CODE_TO_CATEGORY.get(predicted_label)
        )
        predicted_code = (
            CATEGORY_OUTPUT_CODES.get(predicted_label) if label_mode == "category" else predicted_label
        )
        is_correct = predicted_label == expected_label

        predictions.append(
            {
                "question": record["question"],
                "expected_category": expected,
                "expected_code": CATEGORY_OUTPUT_CODES[expected],
                "expected_label": expected_label,
                "predicted_label": predicted_label,
                "predicted_code": predicted_code,
                "predicted_category": predicted_category,
                "correct": is_correct,
            }
        )

        per_category[expected] += 1
        if is_correct:
            correct += 1
            per_category_correct[expected] += 1
        if is_invalid_prediction(predicted_label, label_mode):
            invalid += 1

    accuracy = correct / len(records) if records else 0.0
    per_category_accuracy = {
        category: (
            per_category_correct[category] / per_category[category]
            if per_category[category]
            else 0.0
        )
        for category in sorted(per_category)
    }

    metrics = {
        "examples": len(records),
        "correct": correct,
        "misclassified_predictions": len(records) - correct,
        "accuracy": accuracy,
        "invalid_predictions": invalid,
        "invalid_code_predictions": invalid,
        "per_category_accuracy": per_category_accuracy,
    }

    return metrics, predictions


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune the category model with mlx-lm (Apple Silicon)."
    )
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/house-qwen3-0.6b-mlx"))
    parser.add_argument(
        "--label-mode",
        choices=("code", "category"),
        default="code",
        help="Train the model to emit opaque two-letter codes or full category names.",
    )
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--lora-rank", type=int, default=16, help="Mirrors r=16 in the CUDA path.")
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--lora-scale", type=float, default=20.0, help="mlx-lm's analogue of lora_alpha.")
    parser.add_argument("--num-layers", type=int, default=8, help="Number of layers to attach LoRA to (-1 for all).")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--iters", type=int, default=300, help="Training steps; tune against dataset size/epochs.")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--steps-per-eval", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip the mlx_lm.lora training step and only run evaluation against an existing adapter.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = args.output_dir
    lora_dir = output_dir / "lora"
    reports_dir = output_dir / "reports"
    mlx_data_dir = output_dir / "mlx_data"
    mlx_base_dir = output_dir / "base_mlx"
    lora_config_path = output_dir / "lora_config.yaml"

    for directory in (output_dir, lora_dir, reports_dir, mlx_data_dir):
        directory.mkdir(parents=True, exist_ok=True)

    full_records = load_json(args.data_path)
    feedback_path = args.data_path.parent / DEFAULT_FEEDBACK_PATH.name
    feedback_training_records = []
    feedback_holdout_records = []
    if feedback_path.exists():
        feedback_rows = load_json(feedback_path)
        feedback_training_records, feedback_holdout_records = build_feedback_records(feedback_rows)

    split_result = DataSplitHandler.split_records_result(full_records, args.seed)
    raw_train_records = split_result.raw_train_records
    raw_validation_records = split_result.raw_validation_records
    raw_test_records = split_result.raw_test_records

    train_records, injected_training_examples = append_unique_records(
        raw_train_records, feedback_training_records
    )
    test_records, injected_test_examples = append_unique_records(
        raw_test_records, feedback_holdout_records
    )

    write_json(reports_dir / "train_split_raw.json", raw_train_records)
    write_json(reports_dir / "validation_split_raw.json", raw_validation_records)
    write_json(reports_dir / "test_split_raw.json", raw_test_records)
    write_json(reports_dir / "train_split.json", train_records)
    write_json(reports_dir / "validation_split.json", raw_validation_records)
    write_json(reports_dir / "test_split.json", test_records)

    # No explicit eos marker is appended here: mlx-lm's TextDataset.process
    # (mlx_lm/tuner/datasets.py) automatically appends the tokenizer's
    # eos_token_id to every example if it isn't already the last token, so
    # this matches the CUDA path's behavior of training the model to emit
    # an eos token right after the label.
    train_lines = [
        {"text": format_example_text(record["question"], record["category"], "", args.label_mode)}
        for record in train_records
    ]
    valid_lines = [
        {"text": format_example_text(record["question"], record["category"], "", args.label_mode)}
        for record in raw_validation_records
    ]
    write_jsonl(mlx_data_dir / "train.jsonl", train_lines)
    write_jsonl(mlx_data_dir / "valid.jsonl", valid_lines)

    ensure_mlx_base_model(args.base_model, mlx_base_dir)

    if not args.skip_training:
        write_lora_config(lora_config_path, args.lora_rank, args.lora_dropout, args.lora_scale)
        run_mlx_lora_training(args, mlx_base_dir, mlx_data_dir, lora_dir, lora_config_path)
    else:
        print("--skip-training set: reusing existing adapter at", lora_dir)

    from mlx_lm import load as mlx_load

    model, tokenizer = mlx_load(str(mlx_base_dir), adapter_path=str(lora_dir))

    validation_metrics, validation_predictions = evaluate_split(
        model, tokenizer, raw_validation_records, args.label_mode
    )
    test_metrics, test_predictions = evaluate_split(model, tokenizer, test_records, args.label_mode)

    report = {
        "backend": "mlx",
        "base_model": args.base_model,
        "data_path": str(args.data_path),
        "label_mode": args.label_mode,
        "seed": args.seed,
        "lora_rank": args.lora_rank,
        "lora_dropout": args.lora_dropout,
        "lora_scale": args.lora_scale,
        "num_layers": args.num_layers,
        "iters": args.iters,
        "feedback_candidates_path": str(feedback_path),
        "injected_feedback_training_examples": injected_training_examples,
        "injected_feedback_test_examples": injected_test_examples,
        "split_sizes": {
            "train": len(train_records),
            "validation": len(raw_validation_records),
            "test": len(test_records),
        },
        "raw_split_sizes": {
            "train": len(raw_train_records),
            "validation": len(raw_validation_records),
            "test": len(raw_test_records),
        },
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "test_evaluated": True,
    }

    write_json(reports_dir / "metrics.json", report)
    write_json(reports_dir / "validation_predictions.json", validation_predictions)
    write_json(reports_dir / "test_predictions.json", test_predictions)

    print("Training complete (MLX)")
    print(f"MLX base model: {mlx_base_dir}")
    print(f"LoRA adapter saved to: {lora_dir}")
    print(f"Validation accuracy: {validation_metrics['accuracy']:.3f}")
    print(f"Test accuracy: {test_metrics['accuracy']:.3f}")
    print_metrics_summary(report)
    print(f"Reports saved to: {reports_dir}")


if __name__ == "__main__":
    main()
