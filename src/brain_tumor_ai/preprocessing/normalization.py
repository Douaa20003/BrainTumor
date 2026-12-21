"""Intensity normalization utilities."""

from __future__ import annotations

import numpy as np


def zscore_nonzero(image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    if image.size == 0:
        raise ValueError("Image cannot be empty")
    region = (image != 0) if mask is None else mask.astype(bool)
    values = image[region]
    if values.size == 0:
        return np.zeros_like(image, dtype=np.float32)
    mean, std = values.mean(), values.std()
    output = np.zeros_like(image, dtype=np.float32)
    if std > 0:
        output[region] = (image[region] - mean) / std
    return output
