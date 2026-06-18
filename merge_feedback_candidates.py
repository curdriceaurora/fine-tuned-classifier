import argparse
import json
import re
from pathlib import Path


DEFAULT_TRAINING_PATH = Path("data/category_train.json")
DEFAULT_FEEDBACK_PATH = Path("data/user_feedback_candidates.json")


def normalize_question(text: str) -> str:
    lowered = text.lower()
    alnum_only = re.sub(r"[^a-z0-9 ]+", " ", lowered)
    return re.sub(r"\s+", " ", alnum_only).strip()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2)
        handle.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge trusted user feedback training candidates into the static training dataset."
    )
    parser.add_argument("--training-path", type=Path, default=DEFAULT_TRAINING_PATH)
    parser.add_argument("--feedback-path", type=Path, default=DEFAULT_FEEDBACK_PATH)
    return parser.parse_args()


def build_feedback_records(
    feedback_rows: list[dict],
) -> tuple[list[dict], list[dict]]:
    training_records: list[dict] = []
    holdout_records: list[dict] = []

    for candidate in feedback_rows:
        group_id = candidate["proposed_group_id"]
        category = candidate["correct_category"]

        for question in candidate.get("curated_training_examples", []):
            training_records.append(
                {
                    "question": question,
                    "category": category,
                    "group_id": group_id,
                    "feedback_candidate_id": candidate["id"],
                    "feedback_split_target": "train",
                }
            )

        for question in candidate.get("suggested_eval_holdout_examples", []):
            holdout_records.append(
                {
                    "question": question,
                    "category": category,
                    "group_id": f"{group_id}__holdout",
                    "feedback_candidate_id": candidate["id"],
                    "feedback_split_target": "test",
                }
            )

    return training_records, holdout_records


def append_unique_records(
    base_rows: list[dict],
    incoming_rows: list[dict],
) -> tuple[list[dict], int]:
    merged_rows = [dict(row) for row in base_rows]
    existing_questions = {normalize_question(row["question"]) for row in merged_rows}
    appended_count = 0

    for row in incoming_rows:
        normalized = normalize_question(row["question"])
        if normalized in existing_questions:
            continue
        merged_rows.append(dict(row))
        existing_questions.add(normalized)
        appended_count += 1

    return merged_rows, appended_count


def merge_feedback_candidates(
    training_rows: list[dict],
    feedback_rows: list[dict],
) -> tuple[list[dict], int]:
    training_feedback_rows, _ = build_feedback_records(feedback_rows)
    merged_rows, merged_count = append_unique_records(training_rows, training_feedback_rows)
    return merged_rows, merged_count


def main() -> None:
    args = parse_args()

    training_rows = load_json(args.training_path)
    feedback_rows = load_json(args.feedback_path)
    merged_rows, merged_count = merge_feedback_candidates(training_rows, feedback_rows)

    write_json(args.training_path, merged_rows)

    print(f"Merged {merged_count} training examples.")
    if merged_count == 0:
        print("No candidates were merged.")


if __name__ == "__main__":
    main()
