"""Portable manifest records for remote medical imaging datasets."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class PatientRecord:
    patient_id: str
    dataset_edition: str
    source_reference: str
    modalities: dict[str, str] = field(default_factory=dict)
    label_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    processing_status: str = "discovered"
    split: str | None = None
    quality_status: str = "not_checked"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_manifest(records: Iterable[PatientRecord], path: str | Path) -> None:
    """Write JSONL without storing image data."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")


def read_manifest(path: str | Path) -> list[PatientRecord]:
    records: list[PatientRecord] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    records.append(PatientRecord(**json.loads(line)))
                except (TypeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"Invalid manifest line {line_number}") from exc
    return records


def assign_patient_splits(
    records: list[PatientRecord],
    train: float = 0.7,
    validation: float = 0.15,
    test: float = 0.15,
    seed: int = 42,
) -> list[PatientRecord]:
    """Assign non-overlapping deterministic patient-level splits."""
    if not records or any(value < 0 for value in (train, validation, test)):
        raise ValueError("Records must be non-empty and proportions must be non-negative")
    if abs(train + validation + test - 1.0) > 1e-8:
        raise ValueError("Split proportions must sum to 1")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    train_end = round(n * train)
    validation_end = train_end + round(n * validation)
    if n >= 3:
        train_end = min(max(train_end, 1), n - 2)
        validation_end = min(max(validation_end, train_end + 1), n - 1)
    elif n == 2:
        train_end, validation_end = 1, 1
    else:
        train_end, validation_end = 1, 1
    for index, record in enumerate(shuffled):
        record.split = "train" if index < train_end else "validation" if index < validation_end else "test"
    return shuffled
