"""MLX-native equivalent of export_merged.py.

The CUDA path merges a LoRA adapter into the base model with
transformers + peft.merge_and_unload(). On MLX, the equivalent operation is
`mlx_lm.fuse`, which writes an HF-compatible model directory (config.json +
safetensors + tokenizer files — `mlx_lm.utils.save()` keeps HF parameter
naming so the result loads with plain `transformers` / llama.cpp too).

`mlx_lm.fuse` also has a built-in `--export-gguf` flag, but as of
mlx-lm==0.31.3 that path only supports `model_type in {"llama", "mixtral",
"mistral"}` (see `mlx_lm/fuse.py`) — it raises
`ValueError: Model type qwen3 not supported for GGUF conversion.` for this
project's Qwen3 base model. Note the fuse/save step itself still succeeds
*before* that check runs, so `merged_mlx/` is written even though the
subprocess exits non-zero.

So for GGUF export this script does NOT use `mlx_lm.fuse --export-gguf`.
Instead, exactly like the original CUDA pipeline's Dockerfile, it shells out
to llama.cpp's own `convert_hf_to_gguf.py` against the fused HF-compatible
directory (cloning a local copy of the llama.cpp repo on first use if one
isn't already present, since that conversion script isn't part of the
`mlx`/`mlx-lm` pip packages or the llama.cpp Homebrew binaries).

Usage (run on the Mac, after train_categories_mlx.py):
  python fine-tuning/export_merged_mlx.py \
      --output-dir fine-tuning/outputs/our-house-qwen3-0.6b-mlx \
      --export-gguf
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_OUTPUT_DIR = Path("outputs/house-qwen3-0.6b-mlx")
DEFAULT_LLAMA_CPP_DIR = Path(".llama-cpp")
LLAMA_CPP_REPO_URL = "https://github.com/ggml-org/llama.cpp"


def parse_args():
    parser = argparse.ArgumentParser(description="Fuse an MLX LoRA adapter into the base model.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--export-gguf",
        action="store_true",
        help="Also export a GGUF file (via llama.cpp's convert_hf_to_gguf.py), so the result can be quantized and served via Ollama.",
    )
    parser.add_argument(
        "--gguf-filename",
        default="model-f16.gguf",
        help="Filename for the exported GGUF file (only used with --export-gguf).",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=DEFAULT_LLAMA_CPP_DIR,
        help="Local checkout of the llama.cpp repo (cloned automatically if missing). "
        "Only its Python convert script is used here; no C++ build is required for this step.",
    )
    return parser.parse_args()


def ensure_llama_cpp_checkout(llama_cpp_dir: Path) -> Path:
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    if convert_script.exists():
        return convert_script

    print(f"convert_hf_to_gguf.py not found at {llama_cpp_dir}; cloning llama.cpp (shallow)...")
    llama_cpp_dir.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["git", "clone", "--depth", "1", LLAMA_CPP_REPO_URL, str(llama_cpp_dir)]
    )
    if result.returncode != 0:
        raise SystemExit(
            f"Failed to clone {LLAMA_CPP_REPO_URL} into {llama_cpp_dir}. "
            "Clone it manually and re-run, or pass --llama-cpp-dir to point at an existing checkout."
        )
    if not convert_script.exists():
        raise SystemExit(
            f"Cloned llama.cpp into {llama_cpp_dir} but convert_hf_to_gguf.py is still missing — "
            "the script may have moved; check the llama.cpp repo for its current location."
        )

    requirements_file = llama_cpp_dir / "requirements" / "requirements-convert_hf_to_gguf.txt"
    if requirements_file.exists():
        print(f"Installing convert script dependencies from {requirements_file}...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(requirements_file)])

    return convert_script


def sanitize_tokenizer_config(fused_dir: Path) -> None:
    """Work around a transformers cross-version bug hit during GGUF conversion.

    `mlx_lm.fuse`'s save step uses whatever `transformers` is installed in
    the mlx venv (>=5.0, per mlx-lm's own requirement) to write the fused
    model's `tokenizer_config.json`. That version's `save_pretrained` writes
    an `extra_special_tokens` key as a *list* (it duplicates
    `additional_special_tokens`, which is already present and correct).
    Older `transformers` — e.g. 4.57.6, which llama.cpp's
    `requirements-convert_hf_to_gguf.txt` pins — expects
    `extra_special_tokens` to be a dict and crashes with
    `AttributeError: 'list' object has no attribute 'keys'` when it isn't.
    Dropping the key is safe: the actual special tokens are still present
    via `additional_special_tokens` / `added_tokens_decoder`, which is what
    the GPT-2-style vocab loader in convert_hf_to_gguf.py actually reads.
    """
    config_path = fused_dir / "tokenizer_config.json"
    if not config_path.exists():
        return
    config = json.loads(config_path.read_text())
    extra = config.get("extra_special_tokens")
    if isinstance(extra, list):
        # Don't just delete the field — this particular save also dropped
        # the separate `additional_special_tokens` list entirely (the
        # tokens only live here), so deleting it outright would silently
        # make the model forget about <|im_start|>/<|im_end|>/etc. Move the
        # token strings into `additional_special_tokens` (the field
        # transformers actually expects for this purpose) and clear
        # `extra_special_tokens` to {} (its documented default), which both
        # old and new transformers handle.
        print(
            f"Reshaping list-typed 'extra_special_tokens' in {config_path} into "
            "'additional_special_tokens' (transformers version mismatch workaround)."
        )
        existing = config.get("additional_special_tokens") or []
        merged = list(dict.fromkeys([*existing, *extra]))
        config["additional_special_tokens"] = merged
        config["extra_special_tokens"] = {}
        config_path.write_text(json.dumps(config, indent=2))


def main():
    args = parse_args()
    output_dir = args.output_dir
    mlx_base_dir = output_dir / "base_mlx"
    lora_dir = output_dir / "lora"
    fused_dir = output_dir / "merged_mlx"
    gguf_dir = output_dir / "gguf"

    if not mlx_base_dir.exists():
        raise SystemExit(
            f"MLX base model not found at {mlx_base_dir}. Run train_categories_mlx.py first."
        )
    if not lora_dir.exists():
        raise SystemExit(f"LoRA adapter not found at {lora_dir}. Run train_categories_mlx.py first.")

    fused_dir.mkdir(parents=True, exist_ok=True)

    # Plain fuse only — no --export-gguf here. mlx_lm.fuse's built-in GGUF
    # export only supports llama/mixtral/mistral as of mlx-lm 0.31.3 and
    # raises for qwen3, so GGUF export (if requested) is handled separately
    # below via llama.cpp's own converter against this fused, HF-compatible
    # directory.
    command = [
        sys.executable,
        "-m",
        "mlx_lm.fuse",
        "--model",
        str(mlx_base_dir),
        "--adapter-path",
        str(lora_dir),
        "--save-path",
        str(fused_dir),
    ]

    print(" ".join(command))
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(f"mlx_lm.fuse failed with exit code {result.returncode}")

    print(f"Fused MLX model saved to: {fused_dir}")

    if args.export_gguf:
        sanitize_tokenizer_config(fused_dir)
        convert_script = ensure_llama_cpp_checkout(args.llama_cpp_dir)
        gguf_dir.mkdir(parents=True, exist_ok=True)
        gguf_path = gguf_dir / args.gguf_filename

        convert_command = [
            sys.executable,
            str(convert_script),
            str(fused_dir),
            "--outfile",
            str(gguf_path),
            "--outtype",
            "f16",
        ]
        print(" ".join(convert_command))
        convert_result = subprocess.run(convert_command)
        if convert_result.returncode != 0:
            raise SystemExit(
                f"convert_hf_to_gguf.py failed with exit code {convert_result.returncode}. "
                "It may need extra Python deps — try: "
                f"pip install -r {args.llama_cpp_dir / 'requirements' / 'requirements-convert_hf_to_gguf.txt'}"
            )

        print(f"GGUF export saved to: {gguf_path}")
        print("Quantize it the same way as the CUDA path, e.g.:")
        print(f"  llama-quantize {gguf_path} {gguf_dir}/model-Q4_K_M.gguf Q4_K_M")


if __name__ == "__main__":
    main()
