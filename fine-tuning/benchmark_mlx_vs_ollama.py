"""Benchmark Ollama (quantized GGUF, llama.cpp Metal backend) vs MLX-direct
(mlx_lm.generate, Apple-native Metal backend) inference on this Mac.

This answers a specific question: for this fine-tuned Qwen3-0.6B classifier,
is it faster/lighter to serve via Ollama (the current production path,
api/main.py -> /api/generate) or to skip Ollama entirely and call mlx_lm
directly?

Two things are measured, because they answer different questions:

1. "Production-shaped" calls: the actual categorization prompt, with
   num-predict capped at a few tokens (matches what api/main.py sends today,
   default num_predict=4). This is end-to-end latency for the real workload
   — dominated by prompt eval + model load, not generation throughput.
2. "Throughput" calls: a longer generation (default 128 tokens) on the same
   prompts, to get a meaningful tokens/sec number for the generation phase
   itself. 4-token completions are too short for tok/s to mean anything
   (timer/sampling overhead dominates).

For a fair comparison, point --mlx-model-dir at an MLX directory quantized to
roughly the same precision as the Ollama GGUF (default pipeline uses
Q4_K_M). The fp16 `merged_mlx/` directory the pipeline produces by default is
NOT an apples-to-apples comparison against a 4-bit GGUF — it will use ~4x the
memory and likely run slower per-token. To get a fair MLX-side quantized
model:

    source .venv-mlx/bin/activate
    python -m mlx_lm.convert \\
        --hf-path fine-tuning/outputs/our-house-qwen3-0.6b-mlx/merged_mlx \\
        --mlx-path fine-tuning/outputs/our-house-qwen3-0.6b-mlx/merged_mlx_q4 \\
        -q

Then run this script twice: once with --mlx-model-dir pointed at merged_mlx
(fp16, "best quality MLX" data point) and once at merged_mlx_q4 (quantized,
"apples-to-apples" data point).

Usage:
    source .venv-mlx/bin/activate
    python fine-tuning/benchmark_mlx_vs_ollama.py \\
        --ollama-model our-house-qwen3-0.6b-mlx \\
        --mlx-model-dir fine-tuning/outputs/our-house-qwen3-0.6b-mlx/merged_mlx_q4 \\
        --gguf-path fine-tuning/outputs/our-house-qwen3-0.6b-mlx/gguf/our-house-qwen3-0.6b-mlx-q4_k_m.gguf \\
        --trials 3

Requires Ollama running locally (`ollama serve`, or the app) with the target
model already registered (`ollama create ...`, already done by
run-finetune-pipeline-mlx.sh), and the mlx-lm venv active for the MLX side.
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
FINE_TUNING_ROOT = REPO_ROOT / "fine-tuning"
if str(FINE_TUNING_ROOT) not in sys.path:
    sys.path.insert(0, str(FINE_TUNING_ROOT))

from domain.categories import CATEGORY_OUTPUT_CODES  # noqa: E402
from handlers.prompt_handler import PromptHandler  # noqa: E402

SAMPLE_QUESTIONS = [
    "When did we replace the downstairs AC unit?",
    "Who serviced the pool pump last spring?",
    "What brand of mulch did we use in the front beds?",
    "When was the gutter guard installed on the back of the house?",
    "Did we ever get a quote for repainting the garage door?",
    "Which company installed the irrigation timer?",
    "When was the last termite inspection?",
    "Who fixed the doorbell camera last year?",
]


def build_prompts(label_mode: str) -> list[str]:
    return [
        PromptHandler.create_categorize_query_prompt(q, CATEGORY_OUTPUT_CODES, label_mode=label_mode)
        for q in SAMPLE_QUESTIONS
    ]


def run_ollama_generate(base_url: str, model: str, prompt: str, num_predict: int) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": num_predict},
    }
    start = time.perf_counter()
    with httpx.Client(timeout=120.0) as client:
        response = client.post(f"{base_url}/api/generate", json=payload)
        response.raise_for_status()
    wall_s = time.perf_counter() - start
    data = response.json()

    eval_count = data.get("eval_count") or 0
    eval_duration_ns = data.get("eval_duration") or 0
    prompt_eval_count = data.get("prompt_eval_count") or 0
    prompt_eval_duration_ns = data.get("prompt_eval_duration") or 0
    load_duration_ns = data.get("load_duration") or 0

    return {
        "wall_s": wall_s,
        "load_ms": load_duration_ns / 1e6,
        "prompt_tokens": prompt_eval_count,
        "prompt_tok_per_s": (prompt_eval_count / (prompt_eval_duration_ns / 1e9))
        if prompt_eval_duration_ns
        else None,
        "gen_tokens": eval_count,
        "gen_tok_per_s": (eval_count / (eval_duration_ns / 1e9)) if eval_duration_ns else None,
    }


MLX_STATS_RE = re.compile(
    r"Prompt:\s*([\d.]+)\s*tokens,\s*([\d.]+)\s*tokens-per-sec.*?"
    r"Generation:\s*([\d.]+)\s*tokens,\s*([\d.]+)\s*tokens-per-sec.*?"
    r"Peak memory:\s*([\d.]+)\s*GB",
    re.DOTALL,
)


def run_mlx_generate(model_dir: Path, prompt: str, max_tokens: int) -> dict:
    command = [
        sys.executable,
        "-m",
        "mlx_lm.generate",
        "--model",
        str(model_dir),
        "--prompt",
        prompt,
        "--max-tokens",
        str(max_tokens),
        "--temp",
        "0",
    ]
    start = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True)
    wall_s = time.perf_counter() - start
    if result.returncode != 0:
        raise RuntimeError(f"mlx_lm.generate failed: {result.stderr.strip()[-2000:]}")

    output = result.stdout + "\n" + result.stderr
    match = MLX_STATS_RE.search(output)
    if not match:
        return {
            "wall_s": wall_s,
            "prompt_tokens": None,
            "prompt_tok_per_s": None,
            "gen_tokens": None,
            "gen_tok_per_s": None,
            "peak_mem_gb": None,
            "raw_output": output[-1000:],
        }

    prompt_tokens, prompt_tps, gen_tokens, gen_tps, peak_mem_gb = match.groups()
    return {
        "wall_s": wall_s,
        "prompt_tokens": float(prompt_tokens),
        "prompt_tok_per_s": float(prompt_tps),
        "gen_tokens": float(gen_tokens),
        "gen_tok_per_s": float(gen_tps),
        "peak_mem_gb": float(peak_mem_gb),
    }


def summarize(values: list[float | None]) -> dict:
    clean = [v for v in values if v is not None]
    if not clean:
        return {"mean": None, "stdev": None, "n": 0}
    return {
        "mean": round(statistics.mean(clean), 3),
        "stdev": round(statistics.stdev(clean), 3) if len(clean) > 1 else 0.0,
        "n": len(clean),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ollama-model", required=True, help="Ollama model name, e.g. our-house-qwen3-0.6b-mlx")
    parser.add_argument("--mlx-model-dir", required=True, type=Path, help="MLX model directory to benchmark directly")
    parser.add_argument("--ollama-base-url", default="http://localhost:11434")
    parser.add_argument("--gguf-path", type=Path, default=None, help="Optional: GGUF file path, for a size comparison")
    parser.add_argument("--label-mode", default="code", choices=["code", "category"])
    parser.add_argument("--num-predict-short", type=int, default=4, help="Matches api/main.py's production default")
    parser.add_argument("--num-predict-long", type=int, default=128, help="For a meaningful tokens/sec reading")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if not args.mlx_model_dir.exists():
        raise SystemExit(f"MLX model dir not found: {args.mlx_model_dir}")

    prompts = build_prompts(args.label_mode)

    print(f"Ollama model:  {args.ollama_model}")
    print(f"MLX model dir: {args.mlx_model_dir}")
    print(f"Prompts:       {len(prompts)}  (x{args.trials} trials each)")
    print()

    results = {"ollama_short": [], "ollama_long": [], "mlx_short": [], "mlx_long": []}

    for trial in range(args.trials):
        for prompt in prompts:
            print(f"[trial {trial + 1}/{args.trials}] ollama short...", end=" ", flush=True)
            r = run_ollama_generate(args.ollama_base_url, args.ollama_model, prompt, args.num_predict_short)
            results["ollama_short"].append(r)
            print(f"{r['wall_s']:.3f}s")

            print(f"[trial {trial + 1}/{args.trials}] ollama long...", end=" ", flush=True)
            r = run_ollama_generate(args.ollama_base_url, args.ollama_model, prompt, args.num_predict_long)
            results["ollama_long"].append(r)
            print(f"{r['wall_s']:.3f}s")

            print(f"[trial {trial + 1}/{args.trials}] mlx short...", end=" ", flush=True)
            r = run_mlx_generate(args.mlx_model_dir, prompt, args.num_predict_short)
            results["mlx_short"].append(r)
            print(f"{r['wall_s']:.3f}s")

            print(f"[trial {trial + 1}/{args.trials}] mlx long...", end=" ", flush=True)
            r = run_mlx_generate(args.mlx_model_dir, prompt, args.num_predict_long)
            results["mlx_long"].append(r)
            print(f"{r['wall_s']:.3f}s")

    print()
    print("=" * 72)
    print("RESULTS")
    print("=" * 72)

    def report(name: str, runs: list[dict]):
        wall = summarize([r["wall_s"] for r in runs])
        gen_tps = summarize([r.get("gen_tok_per_s") for r in runs])
        prompt_tps = summarize([r.get("prompt_tok_per_s") for r in runs])
        print(f"\n{name}")
        print(f"  wall-clock per call (s):     mean={wall['mean']}  stdev={wall['stdev']}  n={wall['n']}")
        print(f"  generation tokens/sec:       mean={gen_tps['mean']}  stdev={gen_tps['stdev']}  n={gen_tps['n']}")
        print(f"  prompt-eval tokens/sec:      mean={prompt_tps['mean']}  stdev={prompt_tps['stdev']}  n={prompt_tps['n']}")
        if any(r.get("peak_mem_gb") is not None for r in runs):
            mem = summarize([r.get("peak_mem_gb") for r in runs])
            print(f"  MLX peak Metal memory (GB): mean={mem['mean']}  stdev={mem['stdev']}")
        if any(r.get("load_ms") is not None for r in runs):
            load = summarize([r.get("load_ms") for r in runs])
            print(f"  Ollama model load (ms):      mean={load['mean']}  stdev={load['stdev']}")

    report(f"Ollama -- production-shaped (num_predict={args.num_predict_short})", results["ollama_short"])
    report(f"MLX    -- production-shaped (max_tokens={args.num_predict_short})", results["mlx_short"])
    report(f"Ollama -- throughput (num_predict={args.num_predict_long})", results["ollama_long"])
    report(f"MLX    -- throughput (max_tokens={args.num_predict_long})", results["mlx_long"])

    print("\n" + "-" * 72)
    print("On-disk size comparison")
    mlx_size_bytes = sum(f.stat().st_size for f in args.mlx_model_dir.rglob("*") if f.is_file())
    print(f"  MLX model dir ({args.mlx_model_dir.name}): {mlx_size_bytes / 1e9:.3f} GB")
    if args.gguf_path and args.gguf_path.exists():
        gguf_size_bytes = args.gguf_path.stat().st_size
        print(f"  GGUF file ({args.gguf_path.name}): {gguf_size_bytes / 1e9:.3f} GB")
    elif args.gguf_path:
        print(f"  GGUF file not found at {args.gguf_path}, skipping.")

    if args.output_json:
        args.output_json.write_text(json.dumps(results, indent=2))
        print(f"\nRaw per-call results written to: {args.output_json}")

    print("\nDone.")


if __name__ == "__main__":
    main()
