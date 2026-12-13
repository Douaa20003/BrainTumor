import numpy as np
import pytest

from brain_tumor_ai.data.dataset_manifest import PatientRecord, assign_patient_splits
from brain_tumor_ai.data.labels import source_to_regions
from brain_tumor_ai.evaluation.metrics import binary_metrics, dice_score
from brain_tumor_ai.preprocessing.normalization import zscore_nonzero
from brain_tumor_ai.preprocessing.pipeline import preprocess_modalities


def test_patient_splits_are_disjoint_and_complete():
    records = [PatientRecord(str(i), "test", "source") for i in range(10)]
    assigned = assign_patient_splits(records)
    assert len({record.patient_id for record in assigned}) == 10
    assert {record.split for record in assigned} == {"train", "validation", "test"}


def test_labels_are_overlapping_regions():
    regions = source_to_regions(np.array([0, 1, 2, 4]))
    assert regions[:, 0].tolist() == [0, 0, 0]
    assert regions[:, 1].tolist() == [1, 1, 0]
    assert regions[:, 2].tolist() == [1, 0, 0]
    assert regions[:, 3].tolist() == [1, 1, 1]


def test_normalization_and_metrics():
    image = np.array([0, 1, 2, 3], dtype=np.float32)
    normalized = zscore_nonzero(image)
    assert normalized[0] == 0
    assert np.isclose(normalized[1:].mean(), 0)
    assert dice_score(np.zeros(3), np.zeros(3)) == 1
    assert binary_metrics(np.array([1, 0]), np.array([1, 1]))["recall"] == 0.5


def test_preprocess_requires_four_modalities():
    with pytest.raises(ValueError):
        preprocess_modalities(np.zeros((2, 4, 4)))
