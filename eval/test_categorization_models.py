from __future__ import annotations

import json
from time import perf_counter

import httpx


def get_inference_duration_ms(response_json: dict[str, object]) -> float | None:
    prompt_eval_duration_ms = response_json.get("ollama_prompt_eval_duration_ms")
    eval_duration_ms = response_json.get("ollama_eval_duration_ms")

    if isinstance(prompt_eval_duration_ms, (int, float)) and isinstance(
        eval_duration_ms, (int, float)
    ):
        return round(float(prompt_eval_duration_ms) + float(eval_duration_ms), 2)

    if isinstance(eval_duration_ms, (int, float)):
        return round(float(eval_duration_ms), 2)

    return None


def test_categorize_question(
    case: dict[str, object],
    model_target: dict[str, str],
    api_base_url: str,
    num_predict: int,
    think: bool,
    request,
) -> None:
    scenario = model_target["scenario"]
    model_name = model_target["name"]
    model_kind = model_target["kind"]
    label_mode = model_target["label_mode"]
    endpoint = "/classify" if scenario == "logistic-regression" else "/categorize"
    if scenario == "logistic-regression":
        payload = {
            "question": case["question"],
        }
    else:
        payload = {
            "model_name": model_name,
            "question": case["question"],
            "label_mode": label_mode,
            "num_predict": num_predict,
            "think": think,
        }

    start = perf_counter()
    status_code = None
    predicted_category = None
    predicted_code = None
    inference_duration_ms = None
    ollama_eval_duration_ms = None
    ollama_prompt_eval_duration_ms = None
    logistic_total_classify_duration_ms = None
    logistic_embedding_duration_ms = None
    logistic_classifier_predict_duration_ms = None
    logistic_classifier_predict_proba_duration_ms = None
    logistic_artifacts_load_duration_ms = None
    logistic_category_probabilities = None
    error = None

    try:
        with httpx.Client(timeout=120.0) as client:
            response = client.post(f"{api_base_url}{endpoint}", json=payload)
        status_code = response.status_code
        response_json = response.json()
        duration_ms = round((perf_counter() - start) * 1000, 2)

        if response.is_success:
            predicted_category = response_json.get("category")
            predicted_code = response_json.get("code")
            if scenario == "logistic-regression":
                logistic_total_classify_duration_ms = response_json.get(
                    "total_classify_duration_ms"
                )
                logistic_embedding_duration_ms = response_json.get(
                    "embedding_duration_ms"
                )
                logistic_classifier_predict_duration_ms = response_json.get(
                    "classifier_predict_duration_ms"
                )
                logistic_classifier_predict_proba_duration_ms = response_json.get(
                    "classifier_predict_proba_duration_ms"
                )
                logistic_artifacts_load_duration_ms = response_json.get(
                    "artifacts_load_duration_ms"
                )
                logistic_category_probabilities = response_json.get(
                    "category_probabilities"
                )
                inference_duration_ms = logistic_total_classify_duration_ms or duration_ms
            else:
                ollama_prompt_eval_duration_ms = response_json.get("ollama_prompt_eval_duration_ms")
                ollama_eval_duration_ms = response_json.get("ollama_eval_duration_ms")
                inference_duration_ms = get_inference_duration_ms(response_json)
        else:
            detail = response_json.get("detail", response.text)
            error = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False)
    except httpx.HTTPError as exc:
        duration_ms = round((perf_counter() - start) * 1000, 2)
        error = str(exc)
    except ValueError as exc:
        duration_ms = round((perf_counter() - start) * 1000, 2)
        error = f"Unable to decode JSON response: {exc}"

    correct = predicted_category == case["expected_category"]

    request.config._categorization_eval_results.append(
        {
            "case_id": case["id"],
            "question": case["question"],
            "expected_category": case["expected_category"],
            "scenario": scenario,
            "model_kind": model_kind,
            "model_name": model_name,
            "label_mode": label_mode,
            "predicted_category": predicted_category,
            "predicted_code": predicted_code,
            "correct": correct,
            "duration_ms": inference_duration_ms,
            "inference_duration_ms": inference_duration_ms,
            "ollama_prompt_eval_duration_ms": ollama_prompt_eval_duration_ms,
            "ollama_eval_duration_ms": ollama_eval_duration_ms,
            "logistic_total_classify_duration_ms": logistic_total_classify_duration_ms,
            "logistic_embedding_duration_ms": logistic_embedding_duration_ms,
            "logistic_classifier_predict_duration_ms": (
                logistic_classifier_predict_duration_ms
            ),
            "logistic_classifier_predict_proba_duration_ms": (
                logistic_classifier_predict_proba_duration_ms
            ),
            "logistic_artifacts_load_duration_ms": logistic_artifacts_load_duration_ms,
            "logistic_category_probabilities": logistic_category_probabilities,
            "status_code": status_code,
            "error": error,
        }
    )

    assert error is None, error
    assert predicted_category == case["expected_category"], (
        f"Expected {case['expected_category']!r} but got {predicted_category!r} "
        f"for question {case['question']!r} using model {model_name!r} "
        f"({scenario}, {model_kind}, {label_mode})"
    )
