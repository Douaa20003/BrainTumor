"""BraTS source-label conversion into overlapping evaluation regions."""

from __future__ import annotations

import numpy as np


def validate_source_labels(labels: np.ndarray, allowed: set[int] | None = None) -> None:
    values = set(np.unique(labels).tolist())
    allowed_values = allowed or {0, 1, 2, 4}
    invalid = values - allowed_values
    if invalid:
        raise ValueError(f"Unsupported source labels: {sorted(invalid)}")


def source_to_regions(labels: np.ndarray) -> np.ndarray:
    """Return channels ordered WT, TC, ET; regions intentionally overlap."""
    validate_source_labels(labels)
    return np.stack(
        [
            labels > 0,
            np.logical_or(labels == 1, labels == 4),
            labels == 4,
        ],
        axis=0,
    ).astype(np.uint8)
