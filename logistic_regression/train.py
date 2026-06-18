import json
from collections import Counter
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sentence_transformers import SentenceTransformer

from merge_feedback_candidates import (
    DEFAULT_FEEDBACK_PATH,
    build_feedback_records,
    load_json,
)
from .handlers.data_split_handler import DataSplitHandler

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "category_train.json"
OUTPUT_DIR = REPO_ROOT / "logistic_regression" / "outputs"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SEED = 3407
DEFAULT_MAX_ITER = 2000


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2)
        handle.write("\n")


def load_feedback_records(data_path: Path) -> tuple[list[dict], list[dict], Path]:
    feedback_path = data_path.parent / DEFAULT_FEEDBACK_PATH.name
    if not feedback_path.exists():
        return [], [], feedback_path

    feedback_rows = load_json(feedback_path)
    training_records, holdout_records = build_feedback_records(feedback_rows)
    return training_records, holdout_records, feedback_path


def encode_questions(
    embedder: SentenceTransformer,
    questions: list[str],
) -> list[list[float]]:
    if not questions:
        return []

    embeddings = embedder.encode(
        questions,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=False,
        normalize_embeddings=True,
    )
    return [list(vector) for vector in embeddings]

def evaluate_records(
    classifier: LogisticRegression,
    embedder: SentenceTransformer,
    records: list[dict],
) -> tuple[dict, list[dict]]:
    questions = [record["question"] for record in records]
    expected = [record["category"] for record in records]
    question_embeddings = encode_questions(embedder, questions)
    predicted = classifier.predict(question_embeddings).tolist()

    correct = sum(1 for actual, guess in zip(expected, predicted) if actual == guess)
    metrics = {
        "examples": len(records),
        "correct": correct,
        "misclassified_predictions": len(records) - correct,
        "accuracy": accuracy_score(expected, predicted) if records else 0.0,
        "per_category_accuracy": {},
        "classification_report": classification_report(
            expected,
            predicted,
            output_dict=True,
            zero_division=0,
        ),
    }

    per_category_total = Counter(expected)
    per_category_correct = Counter(
        actual for actual, guess in zip(expected, predicted) if actual == guess
    )
    metrics["per_category_accuracy"] = {
        category: round(per_category_correct[category] / per_category_total[category], 4)
        for category in sorted(per_category_total)
    }

    predictions = []
    probabilities = classifier.predict_proba(question_embeddings)
    class_names = list(classifier.classes_)
    for record, guess, probs in zip(records, predicted, probabilities):
        max_index = max(range(len(probs)), key=lambda index: probs[index])
        predictions.append(
            {
                "question": record["question"],
                "expected_category": record["category"],
                "predicted_category": guess,
                "correct": guess == record["category"],
                "confidence": round(float(probs[max_index]), 4),
                "top_label": class_names[max_index],
            }
        )

    return metrics, predictions


def print_metrics_summary(report: dict) -> None:
    validation_metrics = report["validation_metrics"]
    test_metrics = report["test_metrics"]
    print("Metrics summary:")
    print(
        "  Validation: "
        f"{validation_metrics['correct']}/{validation_metrics['examples']} "
        f"correct ({validation_metrics['accuracy']:.3f})"
    )
    print(
        "  Test: "
        f"{test_metrics['correct']}/{test_metrics['examples']} "
        f"correct ({test_metrics['accuracy']:.3f})"
    )
    print(
        "  Feedback injections: "
        f"train={report['injected_feedback_training_examples']}, "
        f"test={report['injected_feedback_test_examples']}"
    )


def main() -> None:
    data_path = DATA_PATH
    output_dir = OUTPUT_DIR
    seed = DEFAULT_SEED
    max_iter = DEFAULT_MAX_ITER
    embedding_model = DEFAULT_EMBEDDING_MODEL
    reports_dir = output_dir / "reports"
    model_path = output_dir / "classifier.joblib"
    metadata_path = output_dir / "classifier_metadata.json"
    reports_dir.mkdir(parents=True, exist_ok=True)

    all_records = load_json(data_path)
    feedback_training_records, feedback_holdout_records, feedback_path = (
        load_feedback_records(data_path)
    )
    split_result = DataSplitHandler.split_records_result(
        all_records,
        seed,
        feedback_training_records=feedback_training_records,
        feedback_holdout_records=feedback_holdout_records,
    )
    raw_train_records = split_result.raw_train_records
    raw_validation_records = split_result.raw_validation_records
    raw_test_records = split_result.raw_test_records
    train_records = split_result.train_records
    test_records = split_result.test_records

    embedder = SentenceTransformer(embedding_model)
    classifier = LogisticRegression(
        max_iter=max_iter,
        random_state=seed,
        solver="lbfgs",
    )
    
    train_embeddings = encode_questions(
        embedder,
        [record["question"] for record in train_records],
    )

    classifier.fit(
        train_embeddings,
        [record["category"] for record in train_records],
    )

    validation_metrics, validation_predictions = evaluate_records(
        classifier,
        embedder,
        raw_validation_records,
    )

    test_metrics, test_predictions = evaluate_records(
        classifier,
        embedder,
        test_records,
    )

    report = {
        "model_type": "logistic_regression",
        "data_path": str(data_path),
        "feedback_candidates_path": str(feedback_path),
        "seed": seed,
        "max_iter": max_iter,
        "embedding_model": embedding_model,
        "embedding_dimension": len(train_embeddings[0]) if train_embeddings else 0,
        "classifier_artifact_path": str(model_path),
        "classifier_metadata_path": str(metadata_path),
        "injected_feedback_training_examples": split_result.injected_feedback_training_examples,
        "injected_feedback_test_examples": split_result.injected_feedback_test_examples,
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

    classifier_payload = {
        "classifier": classifier,
    }
    classifier_metadata = {
        "model_type": "logistic_regression",
        "embedding_model": embedding_model,
        "embedding_dimension": len(train_embeddings[0]) if train_embeddings else 0,
        "classes": list(classifier.classes_),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier_payload, model_path)
    write_json(metadata_path, classifier_metadata)
    write_json(reports_dir / "metrics.json", report)
    write_json(reports_dir / "train_split_raw.json", raw_train_records)
    write_json(reports_dir / "validation_split_raw.json", raw_validation_records)
    write_json(reports_dir / "test_split_raw.json", raw_test_records)
    write_json(reports_dir / "train_split.json", train_records)
    write_json(reports_dir / "validation_split.json", raw_validation_records)
    write_json(reports_dir / "test_split.json", test_records)
    write_json(reports_dir / "validation_predictions.json", validation_predictions)
    write_json(reports_dir / "test_predictions.json", test_predictions)

    print("Training complete")
    print(f"Classifier saved to: {model_path}")
    print(f"Reports saved to: {reports_dir}")
    print(f"Validation accuracy: {validation_metrics['accuracy']:.3f}")
    print(f"Test accuracy: {test_metrics['accuracy']:.3f}")
    print_metrics_summary(report)


if __name__ == "__main__":
    main()
