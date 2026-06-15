from collections import Counter
from dataclasses import dataclass

from sklearn.model_selection import train_test_split


@dataclass
class SplitRecordsResult:
    train_records: list[dict]
    validation_records: list[dict]
    test_records: list[dict]

    @property
    def raw_train_records(self) -> list[dict]:
        return [dict(record) for record in self.train_records]

    @property
    def raw_validation_records(self) -> list[dict]:
        return [dict(record) for record in self.validation_records]

    @property
    def raw_test_records(self) -> list[dict]:
        return [dict(record) for record in self.test_records]


class DataSplitHandler:
    @staticmethod
    def split_records(records, seed):
        split_result = DataSplitHandler.split_records_result(records, seed)
        return (
            split_result.train_records,
            split_result.validation_records,
            split_result.test_records,
        )

    @staticmethod
    def split_records_result(records, seed):
        if not records:
            return SplitRecordsResult([], [], [])

        labels = [record["category"] for record in records]
        label_counts = Counter(labels)
        smallest_class_size = min(label_counts.values())
        if smallest_class_size < 3:
            raise ValueError(
                "Each category needs at least 3 records for standard train/validation/test "
                f"stratified splits. Smallest category size: {smallest_class_size}"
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

        return SplitRecordsResult(
            [dict(record) for record in train_records],
            [dict(record) for record in validation_records],
            [dict(record) for record in test_records],
        )
