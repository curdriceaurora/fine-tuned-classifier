from collections import Counter
from dataclasses import dataclass

from sklearn.model_selection import train_test_split
from merge_feedback_candidates import append_unique_records


@dataclass
class SplitRecordsResult:
    train_records: list[dict]
    validation_records: list[dict]
    test_records: list[dict]
    raw_train_records_payload: list[dict]
    raw_validation_records_payload: list[dict]
    raw_test_records_payload: list[dict]
    injected_feedback_training_examples: int = 0
    injected_feedback_test_examples: int = 0

    @property
    def raw_train_records(self) -> list[dict]:
        return [dict(record) for record in self.raw_train_records_payload]

    @property
    def raw_validation_records(self) -> list[dict]:
        return [dict(record) for record in self.raw_validation_records_payload]

    @property
    def raw_test_records(self) -> list[dict]:
        return [dict(record) for record in self.raw_test_records_payload]


class DataSplitHandler:
    @staticmethod
    def split_records(records: list[dict], seed: int) -> tuple[list[dict], list[dict], list[dict]]:
        split_result = DataSplitHandler.split_records_result(records, seed)
        return (
            split_result.train_records,
            split_result.validation_records,
            split_result.test_records,
        )

    @staticmethod
    def split_records_result(
        records: list[dict],
        seed: int,
        feedback_training_records: list[dict] | None = None,
        feedback_holdout_records: list[dict] | None = None,
    ) -> SplitRecordsResult:
        if not records:
            return SplitRecordsResult([], [], [], [], [], [])

        labels = [record["category"] for record in records]
        label_counts = Counter(labels)
        smallest_class_size = min(label_counts.values())
        if smallest_class_size < 3:
            raise ValueError(
                "Each category needs at least 3 records for standard train/validation/test stratified splits. "
                f"Smallest category size: {smallest_class_size}"
            )

        train_records, temp_records = train_test_split(
            records,
            test_size=0.30,
            random_state=seed,
            shuffle=True,
            stratify=labels,
        )

        temp_labels = [record["category"] for record in temp_records]
        validation_records, test_records = train_test_split(
            temp_records,
            test_size=0.5,
            random_state=seed,
            shuffle=True,
            stratify=temp_labels,
        )

        raw_train_records = [dict(record) for record in train_records]
        raw_validation_records = [dict(record) for record in validation_records]
        raw_test_records = [dict(record) for record in test_records]

        feedback_training_records = feedback_training_records or []
        feedback_holdout_records = feedback_holdout_records or []
        final_train_records, injected_training_examples = append_unique_records(
            raw_train_records,
            feedback_training_records,
        )
        final_test_records, injected_test_examples = append_unique_records(
            raw_test_records,
            feedback_holdout_records,
        )

        return SplitRecordsResult(
            final_train_records,
            raw_validation_records,
            final_test_records,
            raw_train_records,
            raw_validation_records,
            raw_test_records,
            injected_feedback_training_examples=injected_training_examples,
            injected_feedback_test_examples=injected_test_examples,
        )
