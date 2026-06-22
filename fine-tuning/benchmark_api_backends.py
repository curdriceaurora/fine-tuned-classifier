"""Live-API performance pass: backend='ollama' vs backend='mlx' on a real,
running `uvicorn api.main:app` process.

This is deliberately different from `benchmark_mlx_vs_ollama.py`, which
times the MLX *CLI* (a fresh `python -m mlx_lm.generate` subprocess per
call) against Ollama. That comparison found MLX-direct ~17-20x slower
wall-clock, almost entirely due to ~2.4s of subprocess-start + model-load
overhead paid on every single call.

`api/mlx_runtime.py` was built specifically to eliminate that: it keeps the
MLX model resident in the API process and only pays the load cost once,
on the first request for a given model. This script measures whether that
actually closes the gap, by hitting the real `/categorize` endpoint
(not a CLI subprocess) for both backends, treating the first call to each
backend as a discarded warmup, and timing the rest.

Usage (with `uvicorn api.main:app --reload` already running separately):
    source .venv-mlx/bin/activate   # needs httpx; mlx/mlx-lm run server-side
    python fine-tuning/benchmark_api_backends.py \\
        --model-name our-house-qwen3-0.6b-mlx \\
        --base-url http://localhost:8000 \\
        --calls 20

Notes:
- This measures wall-clock HTTP round-trip time for the actual production
  code path (FastAPI + httpx/Ollama, or FastAPI + run_in_threadpool/mlx),
  including any threadpool dispatch and JSON (de)serialization overhead —
  this is what callers of `/categorize` actually experience, not a
  best-case generation-only number.
- For backend='mlx' to work, the server process needs `mlx`/`mlx-lm`
  installed (api/requirements-mlx.txt) and
  `fine-tuning/outputs/<model_name>/{merged_mlx_q4,merged_mlx}` to exist.
- Run with --calls high enough (>=10) that the warmup call's cost doesn't
  meaningfully skew the mean.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
FINE_TUNING_ROOT = REPO_ROOT / "fine-tuning"
if str(FINE_TUNING_ROOT) not in sys.path:
    sys.path.insert(0, str(FINE_TUNING_ROOT))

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


def call_categorize(
    base_url: str,
    model_name: str,
    backend: str,
    question: str,
    num_predict: int,
    label_mode: str,
    timeout_s: float,
) -> dict:
    payload = {
        "model_name": model_name,
        "question": question,
        "label_mode": label_mode,
        "num_predict": num_predict,
        "backend": backend,
    }
    start = time.perf_counter()
    with httpx.Client(timeout=timeout_s) as client:
        response = client.post(f"{base_url}/categorize", json=payload)
    wall_s = time.perf_counter() - start

    if response.status_code != 200:
        return {
            "wall_s": wall_s,
            "ok": False,
            "status_code": response.status_code,
            "detail": response.text[:500],
        }

    body = response.json()
    return {
        "wall_s": wall_s,
        "ok": True,
        "code": body.get("code"),
        "category": body.get("category"),
        "server_total_duration_ms": (
            body.get("mlx_total_duration_ms")
            if backend == "mlx"
            else body.get("ollama_total_duration_ms")
        ),
    }


def summarize(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "stdev": None, "min": None, "max": None, "n": 0}
    return {
        "mean": round(statistics.mean(values), 4),
        "stdev": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "n": len(values),
    }


def run_backend(
    base_url: str,
    model_name: str,
    backend: str,
    num_predict: int,
    label_mode: str,
    calls: int,
    timeout_s: float,
) -> dict:
    print(f"\n--- backend={backend} ---")
    print(f"[warmup] ...", end=" ", flush=True)
    warmup = call_categorize(base_url, model_name, backend, SAMPLE_QUESTIONS[0], num_predict, label_mode, timeout_s)
    if not warmup["ok"]:
        print(f"FAILED: {warmup['status_code']} {warmup['detail']}")
        return {"error": warmup, "calls": []}
    print(f"{warmup['wall_s']:.3f}s (discarded)")

    calls_results = []
    for i in range(calls):
        question = SAMPLE_QUESTIONS[i % len(SAMPLE_QUESTIONS)]
        print(f"[call {i + 1}/{calls}] ...", end=" ", flush=True)
        result = call_categorize(base_url, model_name, backend, question, num_predict, label_mode, timeout_s)
        calls_results.append(result)
        if result["ok"]:
            print(f"{result['wall_s']:.3f}s  ({result['code']})")
        else:
            print(f"FAILED: {result['status_code']} {result['detail']}")

    ok_results = [r for r in calls_results if r["ok"]]
    wall_summary = summarize([r["wall_s"] for r in ok_results])
    server_durations = [r["server_total_duration_ms"] for r in ok_results if r.get("server_total_duration_ms") is not None]
    server_summary = summarize([d / 1000 for d in server_durations]) if server_durations else None

    return {
        "warmup_wall_s": warmup["wall_s"],
        "wall_clock": wall_summary,
        "server_reported": server_summary,
        "failures": len(calls_results) - len(ok_results),
        "calls": calls_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-name", required=True, help="Model name as registered with Ollama AND as the outputs/<model_name> dir for MLX")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--label-mode", default="code", choices=["code", "category"])
    parser.add_argument("--num-predict", type=int, default=4, help="Matches api/main.py's production default")
    parser.add_argument("--calls", type=int, default=20, help="Timed calls per backend, after 1 discarded warmup call")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--backends", nargs="+", default=["ollama", "mlx"], choices=["ollama", "mlx"])
    args = parser.parse_args()

    print(f"Model:    {args.model_name}")
    print(f"Base URL: {args.base_url}")
    print(f"Calls:    {args.calls} timed + 1 warmup, per backend")

    all_results = {}
    for backend in args.backends:
        all_results[backend] = run_backend(
            args.base_url,
            args.model_name,
            backend,
            args.num_predict,
            args.label_mode,
            args.calls,
            args.timeout_s,
        )

    print("\n" + "=" * 72)
    print("RESULTS (post-warmup, live /categorize endpoint)")
    print("=" * 72)
    for backend, result in all_results.items():
        if "error" in result:
            print(f"\n{backend}: warmup call failed, no data. {result['error']}")
            continue
        print(f"\n{backend}")
        print(f"  warmup call (discarded):     {result['warmup_wall_s']:.3f}s")
        wc = result["wall_clock"]
        print(f"  wall-clock per call (s):     mean={wc['mean']}  stdev={wc['stdev']}  min={wc['min']}  max={wc['max']}  n={wc['n']}")
        if result["server_reported"]:
            sr = result["server_reported"]
            print(f"  server-reported total (s):  mean={sr['mean']}  stdev={sr['stdev']}  n={sr['n']}")
        if result["failures"]:
            print(f"  failures: {result['failures']}")

    if "ollama" in all_results and "mlx" in all_results:
        o = all_results["ollama"].get("wall_clock", {})
        m = all_results["mlx"].get("wall_clock", {})
        if o.get("mean") and m.get("mean"):
            ratio = m["mean"] / o["mean"]
            faster = "Ollama" if ratio > 1 else "MLX (in-process)"
            print(f"\nPost-warmup, {faster} is faster by {max(ratio, 1/ratio):.2f}x on mean wall-clock.")

    print("\nDone.")


if __name__ == "__main__":
    main()
